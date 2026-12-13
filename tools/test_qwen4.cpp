// Qwen4-35B-A3B correctness verifier & 32K/64K/128K benchmark runner for Arcane.
#include "device.h"
#include "gguf_file.h"
#include "qwen4_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template <typename T>
std::vector<T> read_bin(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = (size_t) f.tellg();
    f.seekg(0);
    std::vector<T> out(bytes / sizeof(T));
    f.read(reinterpret_cast<char *>(out.data()), (std::streamsize) bytes);
    return out;
}

int argmax_f32(const std::vector<float> & v) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < (int) v.size(); ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = i;
        }
    }
    return best;
}

struct LogitMetrics {
    int top1_ref = -1;
    int top1_got = -1;
    bool top1_match = false;
    double kl_ref_got = 0.0;
    double cosine = 0.0;
    double max_abs_diff = 0.0;
    double mean_abs_diff = 0.0;
};

LogitMetrics compare_logits(const std::vector<float> & ref, const std::vector<float> & got) {
    LogitMetrics m;
    const size_t n = std::min(ref.size(), got.size());
    m.top1_ref = argmax_f32(ref);
    m.top1_got = argmax_f32(got);
    m.top1_match = (m.top1_ref == m.top1_got);

    double mr = -1e30, mg = -1e30;
    double dot = 0.0, nr = 0.0, ng = 0.0, sad = 0.0, mad = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = ref[i], b = got[i];
        if (a > mr) mr = a;
        if (b > mg) mg = b;
        dot += a * b;
        nr += a * a;
        ng += b * b;
        const double ad = std::fabs(a - b);
        sad += ad;
        if (ad > mad) mad = ad;
    }
    m.cosine = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-30);
    m.max_abs_diff = mad;
    m.mean_abs_diff = sad / (double) n;

    double sr = 0.0, sg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sr += std::exp((double) ref[i] - mr);
        sg += std::exp((double) got[i] - mg);
    }
    const double lsr = mr + std::log(sr);
    const double lsg = mg + std::log(sg);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double lp = (double) ref[i] - lsr;
        const double lq = (double) got[i] - lsg;
        const double p = std::exp(lp);
        if (p > 1e-30) kl += p * (lp - lq);
    }
    m.kl_ref_got = kl;
    return m;
}

void run_short_verify(ink::Qwen4Engine & eng, const std::vector<int32_t> & corpus, const std::string & ref_dir, int n_pre) {
    const std::string pfx = ref_dir + "/short_" + std::to_string(n_pre);
    const auto ref_pre = read_bin<float>(pfx + "_prefill_logits.f32");
    const auto ref_fin = read_bin<float>(pfx + "_final_logits.f32");
    const auto ref_toks = read_bin<int32_t>(pfx + "_tokens.i32");

    std::vector<int> prompt(corpus.begin(), corpus.begin() + n_pre);
    const auto t0 = Clock::now();
    const auto & pre_logits = eng.prefill(prompt, 0);
    const double pre_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const auto m_pre = compare_logits(ref_pre, pre_logits);

    std::vector<int32_t> got_toks;
    int cur = argmax_f32(pre_logits);
    got_toks.push_back(cur);
    const int n_gen = (int) ref_toks.size() - 1;
    const auto td0 = Clock::now();
    for (int i = 0; i < n_gen; ++i) {
        if (i + 1 == n_gen) {
            const auto & fin_logits = eng.step(cur, n_pre + i);
            cur = argmax_f32(fin_logits);
            got_toks.push_back(cur);
            const double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            const auto m_fin = compare_logits(ref_fin, fin_logits);
            int matches = 0;
            for (size_t k = 0; k < ref_toks.size(); ++k)
                if (got_toks[k] == ref_toks[k]) ++matches;

            std::printf("[short_%d] prefill=%.1f ms (%.1f tok/s) | decode=%.1f ms (%.1f tok/s)\n",
                        n_pre, pre_ms, n_pre / (pre_ms / 1000.0), dec_ms, n_gen / (dec_ms / 1000.0));
            std::printf("  prefill logits: top1=%d (ref %d, %s) KL=%.6f cos=%.6f max_diff=%.4f\n",
                        m_pre.top1_got, m_pre.top1_ref, m_pre.top1_match ? "MATCH" : "MISMATCH",
                        m_pre.kl_ref_got, m_pre.cosine, m_pre.max_abs_diff);
            std::printf("  final   logits: top1=%d (ref %d, %s) KL=%.6f cos=%.6f max_diff=%.4f\n",
                        m_fin.top1_got, m_fin.top1_ref, m_fin.top1_match ? "MATCH" : "MISMATCH",
                        m_fin.kl_ref_got, m_fin.cosine, m_fin.max_abs_diff);
            std::printf("  greedy tokens (%d/%zu exact): got=[", matches, ref_toks.size());
            for (size_t k = 0; k < got_toks.size(); ++k) std::printf("%s%d", k ? "," : "", got_toks[k]);
            std::printf("] ref=[");
            for (size_t k = 0; k < ref_toks.size(); ++k) std::printf("%s%d", k ? "," : "", ref_toks[k]);
            std::printf("]\n");
        } else {
            cur = eng.step_argmax(cur, n_pre + i);
            got_toks.push_back(cur);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string tokens_path = "/home/admin/ai/Arcane/bench/qwen4_corpus_tokens.bin";
    std::string ref_dir = "/home/admin/ai/Arcane/bench/ref_qwen4_llama";
    std::string out_json;
    std::vector<int> ctxs;
    bool verify_only = false;
    int kv_bits = 4;
    int chunk = 256;
    int n_append = 1024;
    int n_decode = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--verify") verify_only = true;
        else if (a == "--kv-bits" && i + 1 < argc) kv_bits = std::atoi(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk = std::atoi(argv[++i]);
        else if (a == "--append" && i + 1 < argc) n_append = std::atoi(argv[++i]);
        else if (a == "--decode" && i + 1 < argc) n_decode = std::atoi(argv[++i]);
        else if (a == "--ctxs" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) ctxs.push_back(std::atoi(item.c_str()));
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <gguf> [--verify] [--ctxs 32768,65536,131072] [--out results.json]\n", argv[0]);
        return 1;
    }

    const auto corpus = read_bin<int32_t>(tokens_path);
    auto q = ink::make_queue();
    const auto dinfo = ink::describe(q.get_device());
    std::printf("Device: %s (%s, %u Xe-cores, %.2f/%.2f GiB VRAM free)\n",
                dinfo.name.c_str(), ink::arc_tier_name(dinfo.tier), dinfo.xe_cores,
                (double) dinfo.free_bytes / (1 << 30), (double) dinfo.total_bytes / (1 << 30));

    ink::GgufFile f(model_path);

    if (verify_only) {
        ink::Qwen4Engine eng(q, f, 4096, chunk, kv_bits);
        run_short_verify(eng, corpus, ref_dir, 16);
        run_short_verify(eng, corpus, ref_dir, 256);
        return 0;
    }

    if (ctxs.empty()) ctxs = {32768, 65536, 131072};
    const int max_ctx = *std::max_element(ctxs.begin(), ctxs.end());
    const int n_ctx_alloc = max_ctx;
    const auto tl0 = Clock::now();
    ink::Qwen4Engine eng(q, f, n_ctx_alloc, chunk, kv_bits);
    const double load_s = std::chrono::duration<double>(Clock::now() - tl0).count();
    std::printf("Loaded Qwen4Engine in %.2fs (n_ctx=%d, chunk=%d, kv_bits=%d, gpu_moe=%d/%d)\n",
                load_s, n_ctx_alloc, chunk, kv_bits, eng.model().n_gpu_moe, eng.hp().n_layer);

    // Warmup 1 chunk + 2 decode steps (matches qwen4_llama_ref)
    {
        std::vector<int> warm(corpus.begin(), corpus.begin() + chunk);
        const auto & wl = eng.prefill(warm, 0);
        int wt = argmax_f32(wl);
        wt = eng.step_argmax(wt, chunk);
        wt = eng.step_argmax(wt, chunk + 1);
        (void) wt;
    }

    std::ostringstream js;
    js << "{\n";
    js << "  \"engine\": \"arcane-qwen4\",\n";
    js << "  \"model\": \"" << model_path << "\",\n";
    js << "  \"kv_bits\": " << kv_bits << ",\n";
    js << "  \"chunk\": " << chunk << ",\n";
    js << "  \"gpu_moe_layers\": " << eng.model().n_gpu_moe << ",\n";
    js << "  \"load_s\": " << load_s << ",\n";
    js << "  \"contexts\": {\n";

    for (size_t ci = 0; ci < ctxs.size(); ++ci) {
        const int ctx = ctxs[ci];
        const int prompt_len = ctx - 1024;
        const int pre_len = prompt_len - n_append;
        std::vector<int> pre_toks(corpus.begin(), corpus.begin() + pre_len);
        std::vector<int> app_toks(corpus.begin() + pre_len, corpus.begin() + prompt_len);

        const auto tp0 = Clock::now();
        const std::vector<float> prefix_logits = eng.prefill(pre_toks, 0);
        const double pre_s = std::chrono::duration<double>(Clock::now() - tp0).count();

        const auto ta0 = Clock::now();
        const std::vector<float> append_logits = eng.prefill(app_toks, pre_len);
        const double app_s = std::chrono::duration<double>(Clock::now() - ta0).count();

        const double total_pre_s = pre_s + app_s;
        const double pre_tps = (double) prompt_len / total_pre_s;
        const double app_tps = (double) n_append / app_s;

        // Decode n_decode tokens (step_argmax for first n_decode-1, step() for last to get final logits)
        std::vector<int32_t> gen_toks;
        int cur = argmax_f32(append_logits);
        gen_toks.push_back(cur);
        std::vector<float> fin_logits;
        const auto td0 = Clock::now();
        for (int i = 0; i < n_decode; ++i) {
            if (i + 1 == n_decode) {
                fin_logits = eng.step(cur, prompt_len + i);
                cur = argmax_f32(fin_logits);
            } else {
                cur = eng.step_argmax(cur, prompt_len + i);
            }
            gen_toks.push_back(cur);
        }
        const double dec_s = std::chrono::duration<double>(Clock::now() - td0).count();
        const double dec_tps = (double) n_decode / dec_s;

        // Compare against reference if present
        const std::string cdir = ref_dir + "/ctx_" + std::to_string(ctx);
        LogitMetrics mpre, mapp, mfin;
        int exact_toks = -1, ref_ntok = 0;
        try {
            const auto ref_pr = read_bin<float>(cdir + "/prefix_logits.f32");
            const auto ref_ap = read_bin<float>(cdir + "/append_logits.f32");
            const auto ref_fl = read_bin<float>(cdir + "/final_logits.f32");
            const auto ref_gt = read_bin<int32_t>(cdir + "/gen_tokens.i32");
            mpre = compare_logits(ref_pr, prefix_logits);
            mapp = compare_logits(ref_ap, append_logits);
            mfin = compare_logits(ref_fl, fin_logits);
            exact_toks = 0;
            ref_ntok = (int) std::min(ref_gt.size(), gen_toks.size());
            for (int k = 0; k < ref_ntok; ++k)
                if (gen_toks[k] == ref_gt[k]) ++exact_toks;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "warn: ref compare failed for %s: %s\n", cdir.c_str(), e.what());
        }

        std::printf("[ctx=%d] prefill=%.2f tok/s (%.2fs) | append=%.2f tok/s (%.2fs) | decode=%.2f tok/s (%.2f ms/tok) | pfx_KL=%.5f pfx_top1=%s | app_KL=%.5f app_top1=%s | fin_KL=%.5f tok_match=%d/%d\n",
                    ctx, pre_tps, total_pre_s, app_tps, app_s, dec_tps, 1000.0 / dec_tps,
                    mpre.kl_ref_got, mpre.top1_match ? "MATCH" : "MISS",
                    mapp.kl_ref_got, mapp.top1_match ? "MATCH" : "MISS",
                    mfin.kl_ref_got, exact_toks, ref_ntok);
        std::fflush(stdout);

        js << "    \"" << ctx << "\": {\n";
        js << "      \"prefill_tok_s\": " << pre_tps << ",\n";
        js << "      \"prefill_s\": " << total_pre_s << ",\n";
        js << "      \"append_tok_s\": " << app_tps << ",\n";
        js << "      \"append_s\": " << app_s << ",\n";
        js << "      \"decode_tok_s\": " << dec_tps << ",\n";
        js << "      \"decode_ms_tok\": " << (1000.0 / dec_tps) << ",\n";
        js << "      \"prefix_top1_match\": " << (mpre.top1_match ? "true" : "false") << ",\n";
        js << "      \"prefix_kl\": " << mpre.kl_ref_got << ",\n";
        js << "      \"append_top1_match\": " << (mapp.top1_match ? "true" : "false") << ",\n";
        js << "      \"append_kl\": " << mapp.kl_ref_got << ",\n";
        js << "      \"append_cos\": " << mapp.cosine << ",\n";
        js << "      \"final_top1_match\": " << (mfin.top1_match ? "true" : "false") << ",\n";
        js << "      \"final_kl\": " << mfin.kl_ref_got << ",\n";
        js << "      \"greedy_exact_matches\": " << exact_toks << ",\n";
        js << "      \"greedy_total\": " << ref_ntok << "\n";
        js << "    }" << (ci + 1 < ctxs.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_json.empty()) {
        std::ofstream of(out_json);
        of << js.str();
        std::printf("Wrote benchmark results to %s\n", out_json.c_str());
    }
    return 0;
}

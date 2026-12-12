// bench-spec MODEL.gguf TRACE.i32 N_PROMPT [options]
//
// Replays a recorded generation (prompt + sampled output tokens, e.g. from ARCANGEL_TRACE) through the engine the way the
// server's speculative loop runs it, with the trace's tokens standing in for the samples: a greedy draft d is kept with
// probability p(d), the chance the trace sampled d, so acceptance matches temperature-1 serving. Reports tokens/s over
// the generated part (prompt reading excluded), checks, accepted tokens and drafting time.
//
//   --mode none|copy|dflash2|both   both: copy drafting when the prompt-lookup matcher has a match, else DFlash2
//   --dflash2 DIR                   folder with the DFlash2 config.json + model.safetensors
//   --policy conf|fixed             conf (default): the server's DFlash2 loop (reuse, back-off, check 0/1/3/7 by the
//                                   selector's confidence); fixed: draft and check --dk tokens every step
//   --ck N                          copy draft length (default 3, the server's without DFlash2)
//   --dk N                          --policy fixed: DFlash2 draft length (1, 3 or 7; default 7)
//   --ctx N                         context (default: trace length rounded up + 1024)
//   --log FILE                      --policy fixed: a line per draft, the accepted count then the selector's confidence
//                                   per slot (the calibration data of Dflash2Engine::pick)
#include "device.h"
#include "dflash2.h"
#include "fast.h"
#include "gguf_file.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

namespace {

// the server's PromptLookupDrafter: latest earlier occurrence of the last 16, else 8 tokens (never the live suffix)
struct Lookup {
    std::vector<int> seq;
    std::map<std::pair<int, std::vector<int>>, int> idx;
    void index_at(int end) {
        for (int n : {16, 8})
            if (end >= n) idx[{n, std::vector<int>(seq.begin() + end - n, seq.begin() + end)}] = end;
    }
    void append(int t) {
        seq.push_back(t);
        if (seq.size() > 1) index_at((int) seq.size() - 1);
    }
    std::vector<int> propose(int k) const {
        for (int n : {16, 8}) {
            if ((int) seq.size() < n) continue;
            auto it = idx.find({n, std::vector<int>(seq.end() - n, seq.end())});
            if (it != idx.end()) {
                const int j = it->second;
                return std::vector<int>(seq.begin() + j, seq.begin() + std::min((int) seq.size(), j + k));
            }
        }
        return {};
    }
};

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr, "usage: %s MODEL.gguf TRACE.i32 N_PROMPT [--mode none|copy|dflash2|both] [--dflash2 DIR] [--policy conf|fixed]\n"
                                 "       [--ck N] [--dk N] [--ctx N] [--log FILE]\n", argv[0]);
            return 2;
        }
        std::string mode = "none", ddir, logp, policy = "conf";
        int ck = 3, dk = 7, n_ctx = 0;
        for (int i = 4; i + 1 < argc; i += 2) {
            const std::string a = argv[i];
            if (a == "--mode") mode = argv[i + 1];
            else if (a == "--dflash2") ddir = argv[i + 1];
            else if (a == "--ck") ck = atoi(argv[i + 1]);
            else if (a == "--dk") dk = atoi(argv[i + 1]);
            else if (a == "--ctx") n_ctx = atoi(argv[i + 1]);
            else if (a == "--log") logp = argv[i + 1];
            else if (a == "--policy") policy = argv[i + 1];
            else throw std::runtime_error("unknown option " + a);
        }
        const bool use_copy = mode == "copy" || mode == "both", use_df = mode == "dflash2" || mode == "both";
        if (use_df && ddir.empty()) throw std::runtime_error("--mode " + mode + " needs --dflash2 DIR");

        std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
        const size_t N = (size_t) in.tellg() / 4;
        in.seekg(0);
        std::vector<int> toks(N);
        in.read((char *) toks.data(), N * 4);
        const int n0 = atoi(argv[3]);
        if (!n_ctx) n_ctx = (int) ((N + 1023) / 1024 * 1024 + 1024);

        ink::GgufFile f(argv[1]);
        sycl::queue q = ink::make_queue(false);
        ink::Model model(q, f, true);
        ink::FastEngine eng(q, model, n_ctx, true, 1024, std::getenv("INK_KV") ? std::atoi(std::getenv("INK_KV")) : 4);
        std::unique_ptr<ink::Dflash2Model> dm;
        std::unique_ptr<ink::Dflash2Engine> df;
        if (use_df) {
            const auto t0 = clk::now();
            dm = std::make_unique<ink::Dflash2Model>(q, ddir, model);
            df = std::make_unique<ink::Dflash2Engine>(q, model, *dm);
            std::printf("dflash2: %.0f MiB of weights, loaded in %.1f s\n", dm->weight_bytes / 1048576.0,
                        std::chrono::duration<double>(clk::now() - t0).count());
            eng.enable_taps([d = df.get()](const float * feats, int cap, int n, int pos0, int end) {
                if (pos0 + n + d->hp().window + 64 > end) d->inject(feats, cap, n, pos0);
            });
        }
        FILE * logf = logp.empty() ? nullptr : std::fopen(logp.c_str(), "a");
        Lookup lk;
        if (use_copy)
            for (int i = 0; i < n0; ++i) lk.append(toks[i]);
        auto ms_since = [](clk::time_point t) { return std::chrono::duration<float, std::milli>(clk::now() - t).count(); };

        eng.prefill(std::vector<int>(toks.begin(), toks.begin() + n0), 0);
        q.wait();
        int pos = n0;
        long steps = 0, checks = 0, drafted = 0, accepted = 0, picks[8] = {};
        const auto t0 = clk::now();
        while (pos < (int) N - 1) {
            const int t = toks[pos], room = (int) N - 1 - pos;
            if (use_copy) lk.append(t);
            std::vector<int> d = use_copy ? lk.propose(std::min(ck, room)) : std::vector<int>{};
            bool fixed_df = false;  // a --policy fixed DFlash2 draft (logged with its outcome)
            if (d.empty() && use_df) {
                d.resize(7);
                if (policy == "conf") {  // as the server: reuse or draft, then check what pays
                    const int nrec = std::min(pos, 7);
                    const int avail = df->next_draft(t, pos, toks.data() + pos - nrec, nrec, d.data());
                    const int use = avail > 0 ? df->pick(std::min(avail, room), pos) : 0;
                    if (avail > 0) df->note_pick(use);
                    ++picks[use];
                    d.resize(use);
                } else {
                    const int k = std::min({dk, 7, room});
                    df->draft(t, pos, k, d.data());
                    d.resize(k);
                    fixed_df = true;
                }
            }
            int adv = 1;
            const auto ts = clk::now();
            if (d.empty()) {
                eng.step_argmax(t, pos);
                if (df) df->note_cost(ink::Dflash2Engine::STEP, ms_since(ts), pos);
                if (df) df->inject(eng.tap_feats(), eng.tap_cap(), 1, pos);
            } else {
                std::vector<int> batch{t};
                batch.insert(batch.end(), d.begin(), d.end());
                eng.verify_argmax(batch, pos);
                const int n = (int) batch.size();
                if (df) df->note_cost(n == 2 ? ink::Dflash2Engine::CHECK2 : n <= 4 ? ink::Dflash2Engine::CHECK4 : ink::Dflash2Engine::CHECK8,
                                      ms_since(ts), pos);
                int a = 0;
                while (a < (int) d.size() && d[a] == toks[pos + 1 + a]) ++a;
                eng.commit(a + 1);
                if (df) df->inject(eng.tap_feats(), eng.tap_cap(), a + 1, pos);
                if (logf && fixed_df) {  // calibration data: accepted count, then the selector's confidence per slot
                    std::fprintf(logf, "%d", a);
                    for (int i = 0; i < (int) d.size(); ++i) std::fprintf(logf, " %.4f", df->last_conf()[i]);
                    std::fprintf(logf, "\n");
                }
                ++checks;
                drafted += (long) d.size();
                accepted += a;
                adv = a + 1;
            }
            if (use_copy)
                for (int i = 1; i < adv; ++i) lk.append(toks[pos + i]);
            pos += adv;
            ++steps;
        }
        q.wait();
        if (logf) std::fclose(logf);
        const double s = std::chrono::duration<double>(clk::now() - t0).count();
        const long gen = (long) N - 1 - n0;
        std::printf("%-8s: %ld tokens in %.2f s = %.2f tok/s | %ld steps (%.2f tokens/step), %ld checks, accepted %ld of %ld drafted (%.0f%%)\n",
                    mode.c_str(), gen, s, gen / s, steps, (double) gen / steps, checks, accepted, drafted,
                    drafted ? 100.0 * accepted / drafted : 0.0);
        if (df && policy == "conf")
            std::printf("  DFlash2: %ld drafts on the GPU (%.1f ms), %ld reused, %ld skipped; checks of 0/1/3/7 drafted tokens: %ld/%ld/%ld/%ld\n",
                        df->n_drafted, df->cost(ink::Dflash2Engine::DRAFT, pos), df->n_reused, df->n_skipped, picks[0], picks[1], picks[3], picks[7]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

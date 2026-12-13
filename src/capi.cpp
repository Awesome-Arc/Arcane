// C API for the serving layer (server/inkling_server.py via ctypes): one engine per handle, prompt and
// decode calls returning logits, and prompt-cache snapshots. Errors return a negative value; ink_error()
// says why.
#include "device.h"
#include "dflash2.h"
#include "dspark.h"
#include "engine_base.h"
#include "fast.h"
#include "gguf_file.h"
#include "model.h"
#include "qwen4_engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace ink {

namespace {

class InklingEngineAdapter final : public EngineBase {
public:
    InklingEngineAdapter(sycl::queue & q, const GgufFile & file, int n_ctx, int prompt_chunk, int kv_bits) {
        model_ = std::make_unique<Model>(q, file, true);
        if (prompt_chunk > 0) {
            eng_ = std::make_unique<FastEngine>(q, *model_, n_ctx, true, prompt_chunk, kv_bits);
        } else {
            // auto: the largest prompt chunk whose buffers fit the free VRAM (bigger chunks read the prompt faster)
            for (int c : {1024, 512, 256, 128}) {
                try {
                    eng_ = std::make_unique<FastEngine>(q, *model_, n_ctx, true, c, kv_bits);
                    break;
                } catch (const std::exception &) {
                    if (c == 128) throw;
                }
            }
        }
    }

    const char * arch_name() const override { return "inkling"; }
    int n_vocab() const override { return eng_->hp().n_vocab; }
    int prefill_chunk() const override { return eng_->prefill_chunk(); }
    int n_ctx() const override { return eng_->n_ctx(); }
    int kv_bits() const override { return eng_->kv_bits(); }

    const std::vector<float> & prefill(const std::vector<int> & tokens, int pos0) override {
        return eng_->prefill(tokens, pos0);
    }
    const std::vector<float> & step(int token, int pos) override { return eng_->step(token, pos); }
    int step_argmax(int token, int pos) override { return eng_->step_argmax(token, pos); }
    int step_sample(int token, int pos, float temp, uint64_t seed) override {
        return eng_->step_sample(token, pos, temp, seed);
    }

    const std::vector<float> & verify(const std::vector<int> & tokens, int pos0) override {
        return eng_->verify(tokens, pos0);
    }
    std::vector<int32_t> verify_argmax(const std::vector<int> & tokens, int pos0) override {
        return eng_->verify_argmax(tokens, pos0);
    }
    std::array<int, 2> verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) override {
        return eng_->verify_sample(tokens, pos0, temp, seed);
    }
    const std::vector<float> & draft(int token, int pos, int n_pass) override {
        return eng_->draft(token, pos, n_pass);
    }
    void commit(int keep) override { eng_->commit(keep); }

    int save(int id, int pos) override {
        eng_->save(snaps_[id], pos);
        return 0;
    }
    int restore(int id) override {
        auto it = snaps_.find(id);
        if (it == snaps_.end() || it->second.pos < 0) return -1;
        eng_->restore(it->second);
        return it->second.pos;
    }
    int stash(int src, int dst) override {
        auto it = snaps_.find(src);
        if (it == snaps_.end() || it->second.pos < 0) return -1;
        FastEngine::Snapshot tmp;
        eng_->stash(tmp, it->second);
        snaps_[dst] = std::move(tmp);
        return 0;
    }
    int drop(int id) override {
        snaps_.erase(id);
        return 0;
    }

    Model * inkling_model() override { return model_.get(); }
    FastEngine * inkling_engine() override { return eng_.get(); }
    bool has_zero_snapshot(int id) const override {
        auto it = snaps_.find(id);
        return it != snaps_.end() && it->second.pos == 0;
    }
    std::vector<int> zero_snapshot_ids() const {
        std::vector<int> ids;
        for (const auto & [id, snap] : snaps_)
            if (snap.pos == 0) ids.push_back(id);
        return ids;
    }

private:
    std::unique_ptr<Model> model_;
    std::unique_ptr<FastEngine> eng_;
    std::map<int, FastEngine::Snapshot> snaps_;
};

}  // namespace

std::unique_ptr<EngineBase> open_engine_for_gguf(sycl::queue & q, const GgufFile & file, int n_ctx, int prompt_chunk, int kv_bits) {
    const GgufValue * arch_v = file.find("general.architecture");
    const std::string arch = (arch_v && arch_v->kind == GgufValue::STRING) ? arch_v->s : "";
    if (arch.empty() || arch.rfind("inkling", 0) == 0) {
        return std::make_unique<InklingEngineAdapter>(q, file, n_ctx, prompt_chunk, kv_bits);
    }
    if (arch == "qwen4exp") {
        return std::make_unique<Qwen4Engine>(q, file, n_ctx, prompt_chunk, kv_bits);
    }
    throw std::runtime_error("arcane: unsupported general.architecture='" + arch + "' (supported: inkling*, qwen4exp)");
}

}  // namespace ink

namespace {

struct Handle {
    std::unique_ptr<ink::GgufFile> file;
    sycl::queue q;
    std::unique_ptr<ink::EngineBase> eng;
    std::vector<int> snap_ids;  // tracked for drafter zero-snapshot sync
    std::unique_ptr<ink::GgufFile> dspark_file;
    std::unique_ptr<ink::DsparkModel> dspark_model;
    std::unique_ptr<ink::DsparkEngine> dspark;
    std::map<int, ink::DsparkEngine::Snapshot> dspark_snaps;
    std::unique_ptr<ink::Dflash2Model> dflash2_model;
    std::unique_ptr<ink::Dflash2Engine> dflash2;
    std::map<int, ink::Dflash2Engine::Snapshot> dflash2_snaps;
};

// times a decode call for the DFlash2 check-size policy (what a step or a check of n tokens costs here)
struct CostTimer {
    ink::Dflash2Engine * d;
    int n;    // tokens in the call (1 = a decode step)
    int pos;  // where it runs
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~CostTimer() {
        if (!d) return;
        const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        d->note_cost(n == 1 ? ink::Dflash2Engine::STEP : n == 2 ? ink::Dflash2Engine::CHECK2
                     : n <= 4 ? ink::Dflash2Engine::CHECK4 : ink::Dflash2Engine::CHECK8, ms, pos);
    }
};

thread_local std::string g_error;

template <typename F> int guarded(F && f) {
    try {
        return f();
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}

}  // namespace

extern "C" {

const char * ink_error() { return g_error.c_str(); }

void * ink_open(const char * path, int n_ctx, int prompt_chunk, int kv_bits) {
    try {
        auto h = std::make_unique<Handle>();
        h->file = std::make_unique<ink::GgufFile>(path);
        h->q = ink::make_queue();
        h->eng = ink::open_engine_for_gguf(h->q, *h->file, n_ctx, prompt_chunk, kv_bits);
        return h.release();
    } catch (const std::exception & e) {
        g_error = e.what();
        return nullptr;
    }
}

void ink_close(void * hp) { delete (Handle *) hp; }

int ink_n_vocab(void * hp) { return ((Handle *) hp)->eng->n_vocab(); }
int ink_chunk(void * hp) { return ((Handle *) hp)->eng->prefill_chunk(); }
const char * ink_arch(void * hp) { return ((Handle *) hp)->eng->arch_name(); }

// Speculative decoding: run n tokens (<= 16) from pos0, logits after each of them into logits[n][vocab]; then
// ink_commit(keep) to keep the first `keep` (decoding continues at pos0 + keep).
int ink_verify(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), n, pos0};
        const auto & l = h->eng->verify(std::vector<int>(toks, toks + n), pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_verify_argmax(void * hp, const int32_t * toks, int n, int pos0, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), n, pos0};
        const auto out = h->eng->verify_argmax(std::vector<int>(toks, toks + n), pos0);
        if (out_toks) std::memcpy(out_toks, out.data(), out.size() * sizeof(int32_t));
        return 0;
    });
}

// Early-exit logits (n_pass loop passes) for the token at pos, state left unchanged; then call ink_step.
int ink_draft(void * hp, int32_t token, int pos, int n_pass, float * logits) {
    return guarded([&] {
        const auto & l = ((Handle *) hp)->eng->draft(token, pos, n_pass);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_commit(void * hp, int keep) {
    return guarded([&] {
        ((Handle *) hp)->eng->commit(keep);
        return 0;
    });
}

int ink_dspark_open(void * hp, const char * path) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        auto * m = h->eng->inkling_model();
        auto * fe = h->eng->inkling_engine();
        if (!m || !fe) throw std::runtime_error("DSpark requires an Inkling target model");
        h->dspark_file = std::make_unique<ink::GgufFile>(path);
        h->dspark_model = std::make_unique<ink::DsparkModel>(h->q, *h->dspark_file, *m);
        h->dspark = std::make_unique<ink::DsparkEngine>(h->q, *m, *h->dspark_model, fe->n_ctx(), fe->kv_bits());
        fe->enable_taps([d = h->dspark.get()](const float * feats, int cap, int n, int pos0, int) {
            d->inject(feats, cap, n, pos0);
        });
        for (int id : h->snap_ids)
            if (h->eng->has_zero_snapshot(id)) h->dspark->save(h->dspark_snaps[id], 0);
        return 0;
    });
}

int ink_dspark_inject(void * hp, int n, int pos0) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        auto * fe = h->eng->inkling_engine();
        if (h->dspark && fe) h->dspark->inject(fe->tap_feats(), fe->tap_cap(), n, pos0);
        return 0;
    });
}

int ink_dspark_draft_greedy(void * hp, int32_t last_tok, int pos0, int k, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->dspark->draft_greedy(last_tok, pos0, k, out_toks);
        return 0;
    });
}

int ink_dspark_backbone(void * hp, int32_t last_tok, int pos0, int k) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->dspark->draft_backbone(last_tok, pos0, k);
        return 0;
    });
}

int ink_dspark_markov_step(void * hp, int slot, int32_t prev_tok, float * out_logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->dspark->draft_markov_step(slot, prev_tok, out_logits);
        return 0;
    });
}

int ink_prefill(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const auto & l = h->eng->prefill(std::vector<int>(toks, toks + n), pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_step(void * hp, int32_t tok, int pos, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), 1, pos};
        const auto & l = h->eng->step(tok, pos);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_step_argmax(void * hp, int32_t tok, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->eng->step_argmax(tok, pos);
    });
}

// GPU sampling (temperature only, full vocabulary): a decode step returning a sampled token, and a check of
// toks[1..n) as point-mass drafts returning the accepted count, with the next token in *next.
int ink_step_sample(void * hp, int32_t tok, int pos, float temp, uint64_t seed) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->eng->step_sample(tok, pos, temp, seed);
    });
}

int ink_verify_sample(void * hp, const int32_t * toks, int n, int pos0, float temp, uint64_t seed, int32_t * next) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), n, pos0};
        const auto r = h->eng->verify_sample(std::vector<int>(toks, toks + n), pos0, temp, seed);
        *next = r[1];
        return r[0];
    });
}

// DFlash2 drafter (a folder with config.json + model.safetensors). Mutually exclusive with DSpark (one tap consumer).
int ink_dflash2_open(void * hp, const char * dir) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->dspark) throw std::runtime_error("DFlash2 and DSpark cannot both be open");
        auto * m = h->eng->inkling_model();
        auto * fe = h->eng->inkling_engine();
        if (!m || !fe) throw std::runtime_error("DFlash2 requires an Inkling target model");
        try {
            h->dflash2_model = std::make_unique<ink::Dflash2Model>(h->q, dir, *m);
            h->dflash2 = std::make_unique<ink::Dflash2Engine>(h->q, *m, *h->dflash2_model);
        } catch (...) {  // leave the engine as it was (no drafter), e.g. when it does not fit in VRAM
            h->dflash2.reset();
            h->dflash2_model.reset();
            throw;
        }
        fe->enable_taps([d = h->dflash2.get()](const float * feats, int cap, int n, int pos0, int end) {
            if (pos0 + n + d->hp().window + 64 > end) d->inject(feats, cap, n, pos0);  // older chunks are outside its window
        });
        for (int id : h->snap_ids)
            if (h->eng->has_zero_snapshot(id)) h->dflash2->save(h->dflash2_snaps[id], 0);
        return (int) (h->dflash2_model->weight_bytes >> 20);
    });
}

// the drafter's context: the target taps of the n tokens just committed at pos0.. (after ink_step / ink_commit)
int ink_dflash2_inject(void * hp, int n, int pos0) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        auto * fe = h->eng->inkling_engine();
        if (h->dflash2 && fe) h->dflash2->inject(fe->tap_feats(), fe->tap_cap(), n, pos0);
        return 0;
    });
}

// Draft after last_tok (at pos) and choose how many to check (<= max_k): returns that count (0: decode normally)
// with the tokens in out_toks[0..7). out_conf (optional): the selector's confidence per slot.
// recent: the tokens at pos - n_recent .. pos - 1 (lets the engine reuse the rest of its previous draft).
int ink_dflash2_draft(void * hp, int32_t last_tok, int pos, int max_k, const int32_t * recent, int n_recent, int32_t * out_toks,
                      float * out_conf) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const int avail = h->dflash2->next_draft(last_tok, pos, recent, n_recent, out_toks);
        if (out_conf) std::memcpy(out_conf, h->dflash2->last_conf(), 7 * sizeof(float));
        const int k = avail > 0 ? h->dflash2->pick(std::min(max_k, avail), pos) : 0;
        if (avail > 0) h->dflash2->note_pick(k);
        return k;
    });
}

int ink_save(void * hp, int id, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->eng->save(id, pos);
        if (std::find(h->snap_ids.begin(), h->snap_ids.end(), id) == h->snap_ids.end()) h->snap_ids.push_back(id);
        if (h->dspark) h->dspark->save(h->dspark_snaps[id], pos);
        if (h->dflash2) h->dflash2->save(h->dflash2_snaps[id], pos);
        return 0;
    });
}

// returns the snapshot's position, or -1 when there is none with this id
int ink_restore(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const int pos = h->eng->restore(id);
        if (pos < 0) return -1;
        if (h->dspark) {
            auto dit = h->dspark_snaps.find(id);
            if (dit != h->dspark_snaps.end() && dit->second.pos >= 0) h->dspark->restore(dit->second);
        }
        if (h->dflash2) {
            auto dit = h->dflash2_snaps.find(id);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2->restore(dit->second);
        }
        return pos;
    });
}

// dst = snapshot src plus the full-attention KV up to src's position (the whole conversation at that point)
int ink_stash(void * hp, int src, int dst) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->eng->stash(src, dst) < 0) return -1;
        if (std::find(h->snap_ids.begin(), h->snap_ids.end(), dst) == h->snap_ids.end()) h->snap_ids.push_back(dst);
        if (h->dspark) {
            auto dit = h->dspark_snaps.find(src);
            if (dit != h->dspark_snaps.end() && dit->second.pos >= 0) {
                ink::DsparkEngine::Snapshot dtmp;
                h->dspark->stash(dtmp, dit->second);
                h->dspark_snaps[dst] = std::move(dtmp);
            }
        }
        if (h->dflash2) {
            auto dit = h->dflash2_snaps.find(src);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2_snaps[dst] = dit->second;  // rings only
        }
        return 0;
    });
}

int ink_drop(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->eng->drop(id);
        h->snap_ids.erase(std::remove(h->snap_ids.begin(), h->snap_ids.end(), id), h->snap_ids.end());
        h->dspark_snaps.erase(id);
        h->dflash2_snaps.erase(id);
        return 0;
    });
}

}  // extern "C"

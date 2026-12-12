// Native DFlash2 speculative drafter for Inkling 2 Mini (incoai/Inkling-2-Mini-DFlash2, SGLang's DFlash2DraftModel):
// 5 sliding-window block-diffusion layers over the target taps [5, 23, 41, 48] (fc + hidden_norm context features),
// two-tap dynamic grouped convolutions around attention and the MLP, the target's embedding and LM head, and a
// rank-256 candidate selector that walks one path through the top-16 candidates of the 7 draft slots.
// Weights load straight from the published BF16 model.safetensors and are rounded at load time (Q4 or Q8 blocks of
// 32, the drafter's own DP4A layouts).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model.h"

namespace ink {

struct Dflash2Hparams {
    int n_embd = 0, n_ff = 0, n_layer = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int block = 0, window = 0, conv_taps = 0, conv_group = 0, rank = 0, top_k = 0, mask_token = 0;
    float eps = 1e-6f, rope_theta = 10000.0f, softcap = 30.0f;
    int n_vocab = 0;  // the target's text vocabulary (the codebooks are padded to 201024 rows)
};

// A matrix in a drafter layout: Q4 (low/high nibbles of 32 values in 16 bytes, unsigned + 8 offset; f16 scale per 32)
// or Q8 (int8 values; f16 scale per 32). Rows are the output dimension.
struct DfMat {
    const uint8_t * p = nullptr;   // values [rows][cols / 2] (Q4) or [rows][cols] (Q8)
    const uint8_t * s = nullptr;   // f16 scales [rows][cols / 32]
    int rows = 0, cols = 0;
    bool q4 = true;
};

struct Dflash2Layer {
    const float * in_norm = nullptr, * post_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr;
    const float * attn_base = nullptr, * mlp_base = nullptr;  // conv base kernels [2][taps][D]
    DfMat attn_cf, mlp_cf;                                    // conv kernel projections [2 * taps * groups][D]
    DfMat q, k, v, o, gate, up, down;
};

class Dflash2Model {
public:
    // dir: a folder with config.json and model.safetensors. bits: 4 or 8 (env INK_DFLASH2_BITS overrides).
    Dflash2Model(sycl::queue & q, const std::string & dir, const Model & target, int bits = 4);
    ~Dflash2Model();
    Dflash2Model(const Dflash2Model &) = delete;
    Dflash2Model & operator=(const Dflash2Model &) = delete;

    Dflash2Hparams hp;
    DfMat fc, hproj, pred_cb, succ_cb;  // fc [D][4D]; selector hidden projection [rank][D]; codebooks [vocab][rank]
    const float * hidden_norm = nullptr, * out_norm = nullptr;
    std::vector<Dflash2Layer> layers;
    uint64_t weight_bytes = 0;

private:
    sycl::queue & q_;
    std::vector<void *> allocs_;
};

class Dflash2Engine {
public:
    Dflash2Engine(sycl::queue & q, const Model & target, const Dflash2Model & dm);
    ~Dflash2Engine();
    Dflash2Engine(const Dflash2Engine &) = delete;
    Dflash2Engine & operator=(const Dflash2Engine &) = delete;

    const Dflash2Hparams & hp() const { return hp_; }

    // Context features for n committed tokens at pos0.. from the target taps (device, tap-major [4][tap_cap][D]).
    void inject(const float * tgt_feats_dev, int tap_cap, int n, int pos0);

    // Greedy selector walk over the block [last_tok, mask x 7] at pos0..: writes k <= 7 draft tokens.
    void draft(int last_tok, int pos0, int k, int32_t * out_toks);

    // For the serving loop: the draft after last_tok at pos (recent = the tokens at pos - n_recent .. pos - 1). Reuses
    // the rest of the previous draft when every token since its anchor matched it (no GPU work), else drafts, unless
    // backing off after drafts that were not worth checking. Returns the tokens available (0..7) in out_toks / last_conf().
    int next_draft(int last_tok, int pos, const int32_t * recent, int n_recent, int32_t * out_toks);
    void note_pick(int k);  // what pick() chose for the draft next_draft returned
    void forget() { pend_pos_ = -1; }  // a new sequence (restore)
    long n_reused = 0, n_drafted = 0, n_skipped = 0;

    struct Snapshot {
        int pos = -1;
        std::vector<uint8_t> kv;  // every layer's ring
    };
    void save(Snapshot & s, int pos);
    void restore(const Snapshot & s);

    float last_draft_ms = 0.0f;

    // Check-size policy: how many of the last draft's tokens to check (0 = a plain decode step, else 1, 3 or 7) for the
    // most expected tokens per millisecond, from the selector's confidence (calibrated against measured acceptance) and
    // running averages of what each step costs here (note_cost; B580 defaults until measured).
    // pos: where the step runs (costs are kept per context range: attention makes everything dearer with depth, checks
    // more than steps).
    int pick(int max_k, int pos) const;
    enum Cost { STEP = 0, CHECK2 = 1, CHECK4 = 2, CHECK8 = 3, DRAFT = 4 };
    void note_cost(Cost c, float ms, int pos);
    float cost(Cost c, int pos) const { return cost_[depth_bin(pos)][c]; }
    static int depth_bin(int pos) { return pos < 8192 ? 0 : pos < 32768 ? 1 : pos < 65536 ? 2 : 3; }
    const float * last_conf() const { return conf_; }  // the selector's probability of each drafted token

private:
    static constexpr int M = 8;      // block (1 anchor + 7 masks)
    static constexpr int SCH = 128;  // context chunk of the split attention
    template <typename T> T * dev(size_t n);
    void record_draft(int K);
    void mv(const DfMat & w, const int8_t * xq, const float * xd, const float * xs, float * y, size_t ys, int ntok_max,
            const int32_t * ntokp);
    size_t ring_bytes() const;

    sycl::queue & q_;
    const Model & target_;
    const Dflash2Model & dm_;
    const Dflash2Hparams & hp_;
    int ring_ = 0, nc_ = 0;
    std::vector<void *> allocs_;
    std::vector<int8_t *> kc_, vc_;
    std::vector<sycl::half *> ks_, vs_;
    float * inv_freq_ = nullptr;
    int32_t * d_ids_ = nullptr, * d_pos0_ = nullptr, * d_m_ = nullptr, * d_out_ = nullptr, * d_kk_ = nullptr;
    int32_t * tk_id_ = nullptr;
    float * d_conf_ = nullptr;
    float conf_[7] = {};
    float cost_[4][5] = {};  // per depth_bin: step, check of 2 / 4 / 8, draft (ms)
    int pend_pos_ = -1;  // anchor position of the last GPU draft, its tokens and confidences
    int32_t pend_tok_[7] = {};
    float pend_conf_[7] = {};
    int skip_ = 0, backoff_ = 1;
    bool last_fresh_ = false;
    float * tk_val_ = nullptr;
    float * x_ = nullptr, * res_ = nullptr, * h_ = nullptr, * t_ = nullptr, * cf_ = nullptr, * qkv_ = nullptr;
    float * qf_ = nullptr, * kblk_ = nullptr, * vblk_ = nullptr, * part_ = nullptr, * att_ = nullptr, * act_ = nullptr;
    int8_t * xq_ = nullptr;
    float * xd_ = nullptr, * xs_ = nullptr;
    float * hfin_ = nullptr, * logits_ = nullptr, * hpj_ = nullptr, * cval_ = nullptr, * scores_ = nullptr, * lsum_ = nullptr;
    int32_t * cid_ = nullptr;
    float * inj_f_ = nullptr, * inj_c_ = nullptr, * inj_kv_ = nullptr;
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    std::unique_ptr<ExecGraph> graphs_[3];  // K = 1, 3, 7 draft slots
    bool graph_tried_[3] = {};
};

}  // namespace ink

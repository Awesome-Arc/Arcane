// Qwen4-35B-A3B (general.architecture = "qwen4exp") execution engine for Arcane.
// Implements 4-stream Hyper-Connections, 3:1 GDN (register-resident FP32 recurrence) + QSA (exact
// top-512 k-pool sparse attention over VmmKvPool), lockless NVMe pread() PLE with dilated Conv1D,
// GPU-resident + host-offloaded SwiGLU MoE + shared expert, and GPU argmax / Philox Gumbel-Max sampling.
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bcs_queue.h"
#include "cpu_experts.h"
#include "engine_base.h"
#include "qwen4_model.h"
#include "vmm_kv.h"

namespace ink {

class Qwen4Engine final : public EngineBase {
public:
    Qwen4Engine(sycl::queue & q, const GgufFile & file, int n_ctx, int prompt_chunk, int kv_bits);
    ~Qwen4Engine() override;
    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine & operator=(const Qwen4Engine &) = delete;

    const char * arch_name() const override { return "qwen4exp"; }
    int n_vocab() const override { return hp_.n_vocab; }
    int prefill_chunk() const override { return TB_; }
    int n_ctx() const override { return n_ctx_; }
    int kv_bits() const override { return kv16_ ? 16 : (kv4_ ? 4 : 8); }

    const std::vector<float> & prefill(const std::vector<int> & tokens, int pos0) override;
    const std::vector<float> & step(int token, int pos) override;
    int step_argmax(int token, int pos) override;
    int step_sample(int token, int pos, float temp, uint64_t seed) override;

    // Speculative verification hooks (deferred to MTP/DFlash-2 follow-up; clean fallback via prefill/step)
    const std::vector<float> & verify(const std::vector<int> & tokens, int pos0) override;
    std::vector<int32_t> verify_argmax(const std::vector<int> & tokens, int pos0) override;
    std::array<int, 2> verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) override;
    const std::vector<float> & draft(int token, int pos, int n_pass) override;
    void commit(int keep) override;

    int save(int id, int pos) override;
    int restore(int id) override;
    int stash(int src, int dst) override;
    int drop(int id) override;

    const Qwen4Hparams & hp() const { return hp_; }
    const Qwen4Model & model() const { return *model_; }

private:
    struct Snapshot {
        int pos = -1;
        std::vector<int32_t> tok_hist;
        std::vector<float> gdn_state;     // [n_recr * H_v * S * S]
        std::vector<float> gdn_conv;      // [n_recr * (K-1) * conv_dim]
        std::vector<float> ple_hist;      // [9 * hc_dim]
        std::vector<float> idx_raw_tail;  // [n_attn * kpool * idx_dim]
        // Optional full KV + pooled indexer backup (populated by stash())
        std::vector<uint8_t> kv_full;
        std::vector<uint8_t> idx_pool_full;
    };

    template <typename T> T * dev_alloc(size_t n);
    void reset_state();
    void gather_ple_host(const int * tokens, int ntok, int pos0);
    void run_forward(const int * tokens, int ntok, int pos0, bool compute_logits);
    void run_forward_macro(const int * tokens, int ntok, int pos0, bool compute_logits);
    void run_matvec_or_gemm(const W & w, const float * x, size_t xs, float * y, size_t ys, int ntok);
    void run_hc_pre(const float * res_hc, const W & w_norm, const W & w_down_inj, const W & w_down,
                    const W & w_inj, const W & w_up, int ntok, bool has_inject,
                    float * out_cur = nullptr, float * out_inj = nullptr);
    void run_ple(int il, int ntok, float * res_hc = nullptr);
    void run_gdn(int il, int ntok);
    void run_qsa(int il, int ntok, int pos0);
    void run_moe(int il, int ntok, const float * cur_in = nullptr, float * out_buf = nullptr,
                 float * res_hc = nullptr, const float * inj = nullptr);

    sycl::queue & q_;
    std::unique_ptr<Qwen4Model> model_;
    Qwen4Hparams hp_;
    int n_ctx_ = 0;
    int TB_ = 256;
    int MB_ = 2048;  // macro-prefill batch size (amortizes offloaded MoE PCIe transfers by 8x)
    bool kv4_ = false;
    bool kv16_ = false;
    int n_pool_max_ = 0;
    int stage_slice_e_ = 32;  // experts per staging slice for offloaded prefill MoE

    CpuExperts cpu_experts_;
    std::vector<void *> allocs_;

    // KV cache per QSA layer (head-major: [n_head_kv][n_ctx][row_bytes])
    VmmKvPool kv_vmm_;
    std::vector<int8_t *> k_q_, v_q_;
    std::vector<sycl::half *> k_s_, v_s_;
    size_t kv_q_row_bytes_ = 0;
    size_t kv_s_row_elems_ = 0;

    // QSA indexer cache per QSA layer
    std::vector<sycl::half *> idx_k_pool_;     // [n_pool_max_ * idx_head_dim]
    std::vector<float *> idx_k_raw_tail_;      // [kpool * idx_head_dim]

    // GDN recurrent state & conv history per GDN layer
    std::vector<float *> gdn_state_;  // [H_v * S * S]
    std::vector<float *> gdn_conv_;   // [(K-1) * conv_dim]

    // PLE dilated conv history ([hist * hc_dim], hist = (ple_conv_kernel - 1) * ple_ngram_size = 9)
    float * ple_hist_ = nullptr;
    int ple_hist_len_ = 0;

    // Scratch device buffers sized for TB_ tokens (and macro buffers sized for MB_ tokens)
    int32_t * d_toks_ = nullptr;
    float * d_res_hc_ = nullptr;      // [TB, hc_dim]
    float * d_res_hc_macro_ = nullptr;   // [MB, hc_dim]
    float * d_cur_macro_ = nullptr;      // [MB, D]
    float * d_inj_macro_ = nullptr;      // [MB, hc_mult]
    float * d_block_out_macro_ = nullptr; // [MB, D]
    float * d_hc_xn_ = nullptr;       // [TB, hc_dim]
    float * d_hc_lo_inj_ = nullptr;   // [TB, hc_low_rank + hc_mult]
    float * d_hc_lo_ = nullptr;       // [TB, hc_low_rank]
    float * d_hc_inj_ = nullptr;      // [TB, hc_mult]
    float * d_hc_gate_ = nullptr;     // [TB, hc_dim]
    float * d_cur_ = nullptr;         // [TB, D]
    float * d_block_out_ = nullptr;   // [TB, D]

    // PLE scratch
    float * d_ple_emb_ = nullptr;     // [TB, ple_n_heads * ple_head_dim]
    float * d_ple_key_ = nullptr;     // [TB, hc_dim]
    float * d_ple_val_ = nullptr;     // [TB, D]
    float * d_ple_gated_ = nullptr;   // [TB, hc_dim]
    float * d_ple_normed_ = nullptr;  // [TB, hc_dim]

    // GDN scratch
    float * d_qkvz_ = nullptr;        // [TB, gdn_conv_dim + gdn_val_dim]
    float * d_ba_ = nullptr;          // [TB, 2 * H_v]
    float * d_qkv_conv_ = nullptr;    // [TB, gdn_conv_dim]
    float * d_beta_g_ = nullptr;      // [TB, 2 * H_v]
    float * d_gdn_out_ = nullptr;     // [TB, gdn_val_dim]

    // QSA scratch
    float * d_idx_k_ = nullptr;       // [TB, idx_head_dim]
    float * d_idx_q_ = nullptr;       // [TB, idx_n_head * idx_head_dim]
    float * d_idx_score_ = nullptr;   // [TB, n_pool_max_] (Wait: for TB=256 and 32K pools = 32 MB!)
    int32_t * d_top_pools_ = nullptr; // [TB, idx_top_k / kpool]
    float * d_qg_ = nullptr;          // [TB, n_head * 2 * head_dim]
    float * d_q_ = nullptr;           // [TB, n_head * head_dim]
    float * d_gate_ = nullptr;        // [TB, n_head * head_dim]
    float * d_k_ = nullptr;           // [TB, n_head_kv * head_dim]
    float * d_v_ = nullptr;           // [TB, n_head_kv * head_dim]
    float * d_attn_part_m_ = nullptr; // decode split partial max  [n_head * 16]
    float * d_attn_part_l_ = nullptr; // decode split partial sum  [n_head * 16]
    float * d_attn_part_o_ = nullptr; // decode split partial out  [n_head * 16 * head_dim]

    // MoE + Shared expert scratch
    float * d_router_ = nullptr;      // [TB, n_expert]
    int32_t * d_exp_ids_ = nullptr;   // [TB, n_used]
    float * d_exp_wts_ = nullptr;     // [TB, n_used]
    int32_t * d_pairs_ = nullptr;     // [TB * n_used]
    int32_t * d_tiles_ = nullptr;     // [1 + 3 * max_tiles]
    int32_t * d_tile_off_ = nullptr;  // [n_expert + 1]
    int32_t * d_exp_cnt_ = nullptr;   // [n_expert]
    sycl::half * d_moe_act_h_ = nullptr;  // [TB * n_used, n_ff_exp]
    float * d_moe_act_f_ = nullptr;       // [n_used, n_ff_exp] (decode)
    float * d_shexp_g_ = nullptr;     // [TB, n_ff_shexp]
    float * d_shexp_u_ = nullptr;     // [TB, n_ff_shexp]
    float * d_shexp_out_ = nullptr;   // [TB, D]
    uint8_t * d_moe_stage_[2] = {nullptr, nullptr};  // double-buffered GPU staging for offloaded prefill slices
    uint8_t * h_moe_stage_[2] = {nullptr, nullptr};  // small pinned host bounce buffers (<= 80 MiB total) for peak BCS DMA
    size_t moe_stage_bytes_ = 0;
    std::unique_ptr<BcsQueue> bcs_;

    // Final head & sampling
    float * d_logits_ = nullptr;      // [n_vocab]
    float * d_arg_v_ = nullptr;       // [256]
    int32_t * d_arg_i_ = nullptr;     // [256]
    int32_t * d_tok_out_ = nullptr;   // [1]

    // Host staging buffers (small pinned buffers for zero-copy decode MoE & PLE H2D/D2H)
    std::vector<int32_t> tok_hist_;
    float * h_ple_emb_ = nullptr;
    std::vector<float> logits_;
    float * h_moe_x_ = nullptr;
    float * h_moe_y_ = nullptr;
    int32_t * h_moe_ids_ = nullptr;
    float * h_moe_wts_ = nullptr;

    std::map<int, Snapshot> snaps_;
};

}  // namespace ink

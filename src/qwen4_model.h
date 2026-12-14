// Qwen4-35B-A3B (general.architecture = "qwen4exp") model weights & hyperparameters for Arcane.
// Keeps the 2.54 GiB non-expert trunk + as many full MoE layers as fit in GPU VRAM, offloads remaining
// MoE experts to 64-byte-aligned pageable host RAM (never pins 15+ GiB with malloc_host), and keeps the
// 10.7 GiB PLE table on NVMe (0 B VRAM / 0 B RAM) via lockless pread().
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "gguf_file.h"
#include "model.h"

namespace ink {

struct Qwen4Hparams {
    int n_embd = 0;
    int n_layer = 0;        // trunk layers (block_count - nextn_predict_layers)
    int n_layer_all = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float eps = 1e-6f;
    int hc_mult = 4;
    int hc_low_rank = 256;

    // GDN (Gated DeltaNet)
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_n_group = 16;
    int ssm_dt_rank = 32;
    int ssm_inner_size = 4096;

    // QSA (Query-Sparse Attention)
    int idx_n_head = 4;
    int idx_head_dim = 128;
    int idx_top_k = 2048;
    int kpool = 4;
    std::vector<int> compress_ratios;
    std::vector<bool> is_recr;
    std::vector<int> attn_slot;  // [n_layer] -> 0..n_attn-1, or -1 if recurrent
    std::vector<int> recr_slot;  // [n_layer] -> 0..n_recr-1, or -1 if attention
    int n_attn = 0;
    int n_recr = 0;

    // MoE + Shared Expert
    int n_expert = 0;
    int n_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;

    // PLE (Per-Layer N-gram Embeddings)
    int ple_layer = -1;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_head_dim = 0;
    int ple_conv_kernel = 0;
    int32_t ple_eos_id = 0;
    int32_t ple_img_id = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab;

    int hc_dim() const { return hc_mult * n_embd; }
    int gdn_key_dim() const { return ssm_state_size * ssm_n_group; }
    int gdn_val_dim() const { return ssm_state_size * ssm_dt_rank; }
    int gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_val_dim(); }
};

struct Qwen4PleTable {
    int fd = -1;
    uint64_t file_offset = 0;
    uint32_t type = 0;
    int64_t n_rows = 0;
    int head_dim = 0;
    size_t row_bytes = 0;
    float scale = 1.0f;
    bool ok() const { return fd >= 0 && n_rows > 0; }
};

struct Qwen4LayerW {
    // Hyper-Connections (pre-attn and pre-ffn)
    W hc_attn_norm, hc_attn_down_inject, hc_attn_down, hc_attn_inject, hc_attn_up;
    W hc_ffn_norm, hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject, hc_ffn_up;

    // PLE (present only on layer == hp.ple_layer)
    W ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // GDN linear attention (present when is_recr[il])
    W wqkv_z, wqkv, wqkv_gate;
    W ssm_beta_alpha, ssm_beta, ssm_alpha;
    W ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;

    // QSA full attention (present when !is_recr[il])
    W wq, wk, wv, wo;
    W attn_q_norm, attn_k_norm;
    W idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // MoE + Shared Expert (gate_up is merged [D, 2*n_ff_exp, E] when gate/up share dtype;
    // otherwise gate_exp and up_exp hold separate [D, n_ff_exp, E] tensors with per-tensor dtypes)
    W gate_inp, gate_up, gate_exp, up_exp, down;
    W gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
};

class Qwen4Model {
public:
    Qwen4Model(sycl::queue & q, const GgufFile & f, int n_ctx, int kv_bits);
    ~Qwen4Model();
    Qwen4Model(const Qwen4Model &) = delete;
    Qwen4Model & operator=(const Qwen4Model &) = delete;

    Qwen4Hparams hp;
    W tok_embd, output;
    W hc_head_norm, hc_head_down, hc_head_up;
    Qwen4PleTable ple;
    std::vector<Qwen4LayerW> layers;
    std::vector<bool> offloaded;  // per layer: MoE gate_up & down in pageable host RAM
    uint64_t gpu_weight_bytes = 0;
    uint64_t host_weight_bytes = 0;
    int n_gpu_moe = 0;

private:
    sycl::queue & q_;
    std::vector<void *> dev_allocs_;
    std::vector<void *> host_allocs_;
};

}  // namespace ink

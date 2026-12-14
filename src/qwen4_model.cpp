#include "qwen4_model.h"

#include "device.h"
#include "quant.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace ink {

namespace {

int get_i(const GgufFile & f, const std::string & k, int def = -1, bool req = true) {
    const GgufValue * v = f.find(k);
    if (!v) {
        if (req) throw std::runtime_error("qwen4: missing metadata key " + k);
        return def;
    }
    return (int) v->as_int();
}

float get_f(const GgufFile & f, const std::string & k, float def = 0.0f, bool req = true) {
    const GgufValue * v = f.find(k);
    if (!v) {
        if (req) throw std::runtime_error("qwen4: missing metadata key " + k);
        return def;
    }
    return (float) v->as_float();
}

void * alloc_aligned_host(size_t bytes) {
#ifdef __linux__
    static const bool use_thp = !(std::getenv("ARCANE_THP") && std::atoi(std::getenv("ARCANE_THP")) == 0);
    if (use_thp && bytes >= (2ULL << 20)) {
        const size_t align = (2ULL << 20);
        const size_t sz = (bytes + align - 1) & ~(align - 1);
        void * p = nullptr;
        if (posix_memalign(&p, align, sz) == 0 && p) {
            madvise(p, sz, MADV_HUGEPAGE);
            return p;
        }
    }
#endif
    const size_t sz = (bytes + 63) & ~size_t(63);
    void * p = std::aligned_alloc(64, std::max<size_t>(64, sz));
    if (!p) throw std::runtime_error("qwen4: host aligned_alloc failed (" + std::to_string(bytes) + " bytes)");
    return p;
}

// Repack a single matrix [cols, rows] (contiguous rows) into Q8_0R, Q4_KR, Q5_KR, Q6_KR, or raw format.
// Allocates either on GPU (host_pageable=false) or 64B-aligned pageable host RAM (host_pageable=true).
struct PackedBuf {
    uint32_t ktype = 0;
    size_t vrow = 0, arow = 0, a2row = 0;
    size_t vb = 0, ab = 0, a2b = 0;
    size_t total() const { return vb + ab + a2b; }
};

PackedBuf plan_repack(uint32_t type, int64_t cols, int64_t rows) {
    PackedBuf pb;
    const q::BlockShape bs = q::shape(type);
    const size_t raw_rb = (size_t) (cols / bs.elems) * bs.bytes;
    if (type == q::Q8_0 && cols % 32 == 0) {
        pb.ktype = q::Q8_0R;
        pb.vrow = (size_t) cols;
        pb.arow = (size_t) (cols / 32) * 2;
    } else if (type == q::Q4_K && cols % 256 == 0) {
        pb.ktype = q::Q4_KR;
        pb.vrow = (size_t) (cols / 256) * 128;
        pb.arow = (size_t) (cols / 256) * 16;
        pb.a2row = (size_t) (cols / 256) * 4;
    } else if (type == q::Q5_K && cols % 256 == 0) {
        pb.ktype = q::Q5_KR;
        pb.vrow = (size_t) (cols / 32) * 16;
        pb.arow = (size_t) (cols / 32) * 8;
        pb.a2row = (size_t) (cols / 256) * 4;
    } else if (type == q::Q6_K && cols % 256 == 0) {
        pb.ktype = q::Q6_KR;
        pb.vrow = (size_t) cols;
        pb.arow = (size_t) (cols / 16);
        pb.a2row = (size_t) (cols / 256) * 2;
    } else {
        pb.ktype = type;
        pb.vrow = raw_rb;
    }
    pb.vb = (size_t) rows * pb.vrow;
    pb.ab = (size_t) rows * pb.arow;
    pb.a2b = (size_t) rows * pb.a2row;
    return pb;
}

void repack_row(uint32_t type, int64_t cols, const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
    const int64_t n256 = cols / 256, n32 = cols / 32;
    if (type == q::Q8_0 && cols % 32 == 0) {
        for (int64_t b = 0; b < n32; ++b) {
            std::memcpy(a + b * 2, src + b * 34, 2);
            std::memcpy(v + b * 32, src + b * 34 + 2, 32);
        }
    } else if (type == q::Q4_K && cols % 256 == 0) {
        for (int64_t b = 0; b < n256; ++b) {
            const uint8_t * blk = src + b * 144;
            std::memcpy(a2 + b * 4, blk, 4);
            std::memcpy(v + b * 128, blk + 16, 128);
            for (int j = 0; j < 8; ++j) {
                uint8_t sc, m;
                q::scale_min_k4(j, blk + 4, sc, m);
                a[b * 16 + 2 * j] = sc;
                a[b * 16 + 2 * j + 1] = m;
            }
        }
    } else if (type == q::Q5_K && cols % 256 == 0) {
        for (int64_t b = 0; b < n256; ++b) {
            const uint8_t * blk = src + b * 176;
            std::memcpy(a2 + b * 4, blk, 4);
            const uint8_t * qh_src = blk + 16;
            const uint8_t * qs_src = blk + 48;
            for (int c = 0; c < 8; ++c) {
                const int64_t ib = b * 8 + c;
                const int g = c / 2, hi = c & 1;
                const uint8_t * ql = qs_src + 32 * g;
                uint8_t sc, m;
                q::scale_min_k4(c, blk + 4, sc, m);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t lo = hi ? (ql[j] >> 4) : (ql[j] & 0xF);
                    const uint8_t up = hi ? (ql[16 + j] >> 4) : (ql[16 + j] & 0xF);
                    v[ib * 16 + j] = (uint8_t) (lo | (up << 4));
                }
                uint32_t qh_bits = 0;
                const uint8_t mask = (uint8_t) (1u << c);
                for (int l = 0; l < 32; ++l)
                    if (qh_src[l] & mask) qh_bits |= (1u << l);
                std::memcpy(a + ib * 8, &qh_bits, 4);
                a[ib * 8 + 4] = sc;
                a[ib * 8 + 5] = m;
                a[ib * 8 + 6] = 0;
                a[ib * 8 + 7] = 0;
            }
        }
    } else if (type == q::Q6_K && cols % 256 == 0) {
        int8_t * vals = (int8_t *) v;
        int8_t * scl = (int8_t *) a;
        for (int64_t b = 0; b < n256; ++b) {
            const uint8_t * blk = src + b * 210;
            const uint8_t * ql0 = blk, * qh0 = blk + 128;
            const int8_t * sc0 = (const int8_t *) (blk + 192);
            std::memcpy(a2 + b * 2, blk + 208, 2);
            std::memcpy(scl + b * 16, sc0, 16);
            for (int half = 0; half < 2; ++half) {
                const uint8_t * ql = ql0 + 64 * half;
                const uint8_t * qh = qh0 + 32 * half;
                int8_t * dst = vals + b * 256 + 128 * half;
                for (int l = 0; l < 32; ++l) {
                    dst[l + 0]  = (int8_t) ((int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    dst[l + 32] = (int8_t) ((int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    dst[l + 64] = (int8_t) ((int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    dst[l + 96] = (int8_t) ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
            }
        }
    } else {
        const q::BlockShape bs = q::shape(type);
        std::memcpy(v, src, (size_t) (cols / bs.elems) * bs.bytes);
    }
}

W load_one(sycl::queue & q, const GgufFile & f, const std::string & name, bool required, bool repack,
           bool host_pageable, bool force_f32, std::vector<void *> & dev_allocs, std::vector<void *> & host_allocs,
           uint64_t & gpu_bytes, uint64_t & host_bytes) {
    W w;
    const GgufTensor * t = f.tensor(name);
    if (!t) {
        if (required) throw std::runtime_error("qwen4: missing tensor " + name);
        return w;
    }
    const int64_t cols = t->ne[0], rows = t->n_elements() / cols;
    const q::BlockShape bs = q::shape(t->type);
    const size_t raw_rb = (size_t) (cols / bs.elems) * bs.bytes;

    if (force_f32 && t->type != q::F32) {
        const size_t n = (size_t) t->n_elements();
        std::vector<float> tmp(n);
        if (t->type == q::F16) {
            for (size_t i = 0; i < n; ++i) tmp[i] = q::f16(t->data + 2 * i);
        } else if (t->type == q::BF16) {
            for (size_t i = 0; i < n; ++i) tmp[i] = q::bf16(t->data + 2 * i);
        } else {
            throw std::runtime_error("qwen4: cannot convert tensor " + name + " to F32");
        }
        const size_t bytes = n * sizeof(float);
        uint8_t * dst = sycl::malloc_device<uint8_t>(bytes, q);
        if (!dst) throw std::runtime_error("qwen4: device alloc failed for " + name);
        dev_allocs.push_back(dst);
        gpu_bytes += bytes;
        q.memcpy(dst, tmp.data(), bytes).wait();
        f.release(t->data, t->n_bytes);
        w.type = w.ktype = q::F32;
        for (int i = 0; i < 4; ++i) w.ne[i] = t->ne[i];
        w.p = dst;
        w.row_bytes = (size_t) cols * 4;
        return w;
    }

    PackedBuf pb = repack ? plan_repack(t->type, cols, rows) : PackedBuf{t->type, raw_rb, 0, 0, (size_t) t->n_bytes, 0, 0};
    const size_t total = pb.total();
    uint8_t * dst = nullptr;
    if (host_pageable) {
        dst = (uint8_t *) alloc_aligned_host(total);
        host_allocs.push_back(dst);
        host_bytes += total;
    } else {
        dst = sycl::malloc_device<uint8_t>(total, q);
        if (!dst) throw std::runtime_error("qwen4: device alloc failed for " + name);
        dev_allocs.push_back(dst);
        gpu_bytes += total;
    }

    if (pb.ktype == t->type) {
        if (host_pageable) std::memcpy(dst, t->data, total);
        else q.memcpy(dst, t->data, total).wait();
    } else {
        std::vector<uint8_t> staging;
        uint8_t * out = host_pageable ? dst : (staging.resize(total), staging.data());
        uint8_t * vp = out;
        uint8_t * ap = pb.ab ? out + pb.vb : nullptr;
        uint8_t * a2p = pb.a2b ? out + pb.vb + pb.ab : nullptr;
        for (int64_t r = 0; r < rows; ++r) {
            repack_row(t->type, cols, t->data + (size_t) r * raw_rb,
                       vp + (size_t) r * pb.vrow,
                       ap ? ap + (size_t) r * pb.arow : nullptr,
                       a2p ? a2p + (size_t) r * pb.a2row : nullptr);
        }
        if (!host_pageable) q.memcpy(dst, out, total).wait();
    }
    f.release(t->data, t->n_bytes);

    w.type = t->type;
    w.ktype = pb.ktype;
    for (int i = 0; i < 4; ++i) w.ne[i] = t->ne[i];
    w.p = dst;
    w.row_bytes = pb.vrow;
    w.aux = pb.ab ? dst + pb.vb : nullptr;
    w.aux_row_bytes = pb.arow;
    w.aux2 = pb.a2b ? dst + pb.vb + pb.ab : nullptr;
    w.aux2_row_bytes = pb.a2row;
    return w;
}

// Merge separate blk.L.ffn_gate_exps [D, n_ff, E] and blk.L.ffn_up_exps [D, n_ff, E] into one
// interleaved gate_up [D, 2*n_ff, E] when both share the same ggml type; otherwise load them
// separately into L.gate_exp and L.up_exp so mixed-quant GGUFs (e.g. Q4_K + Q5_K) work natively.
void load_layer_gate_up(sycl::queue & q, const GgufFile & f, int il, bool host_pageable, Qwen4LayerW & L,
                        std::vector<void *> & dev_allocs, std::vector<void *> & host_allocs,
                        uint64_t & gpu_bytes, uint64_t & host_bytes) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const bool keep_raw = host_pageable;
    if (const GgufTensor * tgu = f.tensor(p + "ffn_gate_up_exps.weight")) {
        const bool is_k = (tgu->type == q::Q4_K || tgu->type == q::Q5_K || tgu->type == q::Q6_K);
        L.gate_up = load_one(q, f, p + "ffn_gate_up_exps.weight", true, !(keep_raw && is_k), host_pageable, false,
                             dev_allocs, host_allocs, gpu_bytes, host_bytes);
        return;
    }
    const GgufTensor * tg = f.tensor(p + "ffn_gate_exps.weight");
    const GgufTensor * tu = f.tensor(p + "ffn_up_exps.weight");
    if (!tg || !tu) throw std::runtime_error("qwen4: missing gate/up expert tensors for layer " + std::to_string(il));
    if (tg->ne[0] != tu->ne[0] || tg->ne[1] != tu->ne[1] || tg->ne[2] != tu->ne[2])
        throw std::runtime_error("qwen4: gate/up expert shape mismatch for layer " + std::to_string(il));

    if (tg->type != tu->type) {
        const bool raw_g = keep_raw && (tg->type == q::Q4_K || tg->type == q::Q5_K || tg->type == q::Q6_K);
        const bool raw_u = keep_raw && (tu->type == q::Q4_K || tu->type == q::Q5_K || tu->type == q::Q6_K);
        L.gate_exp = load_one(q, f, p + "ffn_gate_exps.weight", true, !raw_g, host_pageable, false,
                              dev_allocs, host_allocs, gpu_bytes, host_bytes);
        L.up_exp = load_one(q, f, p + "ffn_up_exps.weight", true, !raw_u, host_pageable, false,
                            dev_allocs, host_allocs, gpu_bytes, host_bytes);
        return;
    }

    const int64_t cols = tg->ne[0], nff = tg->ne[1], ne = tg->ne[2];
    const int64_t rows = 2 * nff * ne;
    const q::BlockShape bs = q::shape(tg->type);
    const size_t raw_rb = (size_t) (cols / bs.elems) * bs.bytes;
    const bool raw_k = keep_raw && (tg->type == q::Q4_K || tg->type == q::Q5_K || tg->type == q::Q6_K);
    const PackedBuf pb = raw_k ? PackedBuf{tg->type, raw_rb, 0, 0, (size_t) rows * raw_rb, 0, 0}
                               : plan_repack(tg->type, cols, rows);
    const size_t total = pb.total();

    uint8_t * dst = nullptr;
    if (host_pageable) {
        dst = (uint8_t *) alloc_aligned_host(total);
        host_allocs.push_back(dst);
        host_bytes += total;
    } else {
        dst = sycl::malloc_device<uint8_t>(total, q);
        if (!dst) throw std::runtime_error("qwen4: device alloc failed for merged gate_up layer " + std::to_string(il));
        dev_allocs.push_back(dst);
        gpu_bytes += total;
    }

    if (raw_k) {
        // Zero-repack compact host layout: per expert [gate rows 0..nff-1 ; up rows 0..nff-1] in raw GGUF blocks!
        const size_t exp_half = (size_t) nff * raw_rb;
        for (int64_t e = 0; e < ne; ++e) {
            uint8_t * edst = dst + (size_t) e * 2 * exp_half;
            std::memcpy(edst, tg->data + (size_t) e * exp_half, exp_half);
            std::memcpy(edst + exp_half, tu->data + (size_t) e * exp_half, exp_half);
        }
    } else {
        std::vector<uint8_t> staging;
        uint8_t * out = host_pageable ? dst : (staging.resize(total), staging.data());
        uint8_t * vp = out;
        uint8_t * ap = pb.ab ? out + pb.vb : nullptr;
        uint8_t * a2p = pb.a2b ? out + pb.vb + pb.ab : nullptr;

        for (int64_t e = 0; e < ne; ++e) {
            for (int64_t r = 0; r < nff; ++r) {
                const size_t dst_g = (size_t) e * (2 * nff) + r;
                const size_t src_r = (size_t) e * nff + r;
                repack_row(tg->type, cols, tg->data + src_r * raw_rb,
                           vp + dst_g * pb.vrow,
                           ap ? ap + dst_g * pb.arow : nullptr,
                           a2p ? a2p + dst_g * pb.a2row : nullptr);
                const size_t dst_u = (size_t) e * (2 * nff) + nff + r;
                repack_row(tu->type, cols, tu->data + src_r * raw_rb,
                           vp + dst_u * pb.vrow,
                           ap ? ap + dst_u * pb.arow : nullptr,
                           a2p ? a2p + dst_u * pb.a2row : nullptr);
            }
        }
        if (!host_pageable) q.memcpy(dst, out, total).wait();
    }
    f.release(tg->data, tg->n_bytes);
    f.release(tu->data, tu->n_bytes);

    W w;
    w.type = tg->type;
    w.ktype = pb.ktype;
    w.ne[0] = cols;
    w.ne[1] = 2 * nff;
    w.ne[2] = ne;
    w.ne[3] = 1;
    w.p = dst;
    w.row_bytes = pb.vrow;
    w.aux = pb.ab ? dst + pb.vb : nullptr;
    w.aux_row_bytes = pb.arow;
    w.aux2 = pb.a2b ? dst + pb.vb + pb.ab : nullptr;
    w.aux2_row_bytes = pb.a2row;
    L.gate_up = w;
}

size_t packed_layer_moe_bytes(const GgufFile & f, int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    size_t tot = 0;
    auto add = [&](const GgufTensor * t) {
        if (!t) return;
        const int64_t cols = t->ne[0], rows = t->n_elements() / cols;
        tot += plan_repack(t->type, cols, rows).total();
    };
    if (const auto * tgu = f.tensor(p + "ffn_gate_up_exps.weight")) add(tgu);
    else {
        add(f.tensor(p + "ffn_gate_exps.weight"));
        add(f.tensor(p + "ffn_up_exps.weight"));
    }
    add(f.tensor(p + "ffn_down_exps.weight"));
    return tot;
}

}  // namespace

Qwen4Model::Qwen4Model(sycl::queue & q, const GgufFile & f, int n_ctx, int kv_bits) : q_(q) {
    const std::string P = "qwen4exp.";
    hp.n_layer_all = get_i(f, P + "block_count");
    const int nextn = get_i(f, P + "nextn_predict_layers", 0, false);
    hp.n_layer = hp.n_layer_all - nextn;
    hp.n_embd = get_i(f, P + "embedding_length");
    hp.n_head = get_i(f, P + "attention.head_count");
    hp.n_head_kv = get_i(f, P + "attention.head_count_kv");
    hp.head_dim = get_i(f, P + "attention.key_length", 256, false);
    hp.rope_dim = get_i(f, P + "rope.dimension_count", 64, false);
    hp.rope_freq_base = get_f(f, P + "rope.freq_base", 10000000.0f, false);
    hp.eps = get_f(f, P + "attention.layer_norm_rms_epsilon", 1e-6f, false);
    hp.hc_mult = get_i(f, P + "hyper_connection.count", 4, false);
    hp.hc_low_rank = get_i(f, P + "hyper_connection.low_rank", 256, false);

    hp.ssm_conv_kernel = get_i(f, P + "ssm.conv_kernel", 4, false);
    hp.ssm_state_size = get_i(f, P + "ssm.state_size", 128, false);
    hp.ssm_n_group = get_i(f, P + "ssm.group_count", 16, false);
    hp.ssm_dt_rank = get_i(f, P + "ssm.time_step_rank", 32, false);
    hp.ssm_inner_size = get_i(f, P + "ssm.inner_size", 4096, false);

    hp.idx_n_head = get_i(f, P + "attention.indexer.head_count", 4, false);
    hp.idx_head_dim = get_i(f, P + "attention.indexer.key_length", 128, false);
    hp.idx_top_k = get_i(f, P + "attention.indexer.top_k", 2048, false);

    hp.n_expert = get_i(f, P + "expert_count", 0, false);
    hp.n_used = get_i(f, P + "expert_used_count", 0, false);
    hp.n_ff_exp = get_i(f, P + "expert_feed_forward_length", 0, false);
    hp.n_ff_shexp = get_i(f, P + "expert_shared_feed_forward_length", 0, false);

    // Recurrent vs full-attention pattern
    hp.is_recr.assign((size_t) hp.n_layer, false);
    if (const GgufValue * rl = f.find(P + "attention.recurrent_layers"); rl && rl->kind == GgufValue::ARRAY) {
        for (int i = 0; i < hp.n_layer && i < (int) rl->arr.size(); ++i) hp.is_recr[i] = rl->arr[i].as_int() != 0;
    } else {
        const int interval = get_i(f, P + "full_attention_interval", 4, false);
        for (int i = 0; i < hp.n_layer; ++i) hp.is_recr[i] = ((i + 1) % interval != 0);
    }

    hp.compress_ratios.assign((size_t) hp.n_layer, 0);
    hp.kpool = 0;
    if (const GgufValue * cr = f.find(P + "attention.compress_ratios"); cr && cr->kind == GgufValue::ARRAY) {
        for (int i = 0; i < hp.n_layer && i < (int) cr->arr.size(); ++i) {
            hp.compress_ratios[i] = (int) cr->arr[i].as_int();
            if (hp.compress_ratios[i] > 0) hp.kpool = hp.compress_ratios[i];
        }
    }

    hp.attn_slot.assign((size_t) hp.n_layer, -1);
    hp.recr_slot.assign((size_t) hp.n_layer, -1);
    for (int i = 0; i < hp.n_layer; ++i) {
        if (hp.is_recr[i]) hp.recr_slot[i] = hp.n_recr++;
        else hp.attn_slot[i] = hp.n_attn++;
    }

    // PLE metadata
    if (const GgufValue * pl = f.find(P + "ple.layers"); pl && pl->kind == GgufValue::ARRAY && !pl->arr.empty()) {
        hp.ple_layer = (int) pl->arr[0].as_int();
        hp.ple_ngram_size = get_i(f, P + "ple.ngram_size");
        hp.ple_heads_per_ngram = get_i(f, P + "ple.heads_per_ngram");
        hp.ple_n_heads = (hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram;
        hp.ple_head_dim = get_i(f, P + "embedding_length_per_layer_input");
        hp.ple_conv_kernel = get_i(f, P + "ple.conv_kernel");
        hp.ple_eos_id = (int32_t) get_i(f, P + "ple.eos_token_id");
        hp.ple_img_id = (int32_t) get_i(f, P + "ple.image_token_id", hp.ple_eos_id, false);
        const auto & mult = f.get(P + "ple.layer_multipliers").arr;
        for (const auto & v : mult) hp.ple_multipliers.push_back((uint64_t) v.as_int());
        const auto & offs = f.get(P + "ple.head_offsets").arr;
        for (const auto & v : offs) hp.ple_head_offsets.push_back((uint32_t) v.as_int());
        const auto & vocs = f.get(P + "ple.head_vocab_sizes").arr;
        for (const auto & v : vocs) hp.ple_head_vocab.push_back((uint32_t) v.as_int());
    }

    auto load_gpu = [&](const std::string & name, bool req = true, bool repack = true, bool f32 = false) {
        return load_one(q_, f, name, req, repack, false, f32, dev_allocs_, host_allocs_, gpu_weight_bytes, host_weight_bytes);
    };

    // 1. Always-GPU non-expert trunk (~2.54 GiB for Qwen4-35B-A3B-UD-Q4_K_XL)
    tok_embd = load_gpu("token_embd.weight", true, false, false);
    hp.n_vocab = (int) tok_embd.ne[1];
    output = load_gpu("output.weight", false, true, false);
    if (!output.ok()) output = tok_embd;
    hc_head_norm = load_gpu("output_hc_norm.weight", true, false, true);
    hc_head_down = load_gpu("output_hc_down.weight", true, true, false);
    hc_head_up = load_gpu("output_hc_up.weight", true, true, false);

    // PLE table stays on NVMe (0 B VRAM, 0 B RAM)
    if (hp.ple_layer >= 0) {
        const GgufTensor * tp = f.tensor("per_layer_token_embd.weight");
        if (!tp) throw std::runtime_error("qwen4: missing per_layer_token_embd.weight");
        const q::BlockShape bs = q::shape(tp->type);
        ple.fd = f.shard_fd(tp->shard_idx);
        ple.file_offset = tp->file_offset;
        ple.type = tp->type;
        ple.n_rows = tp->ne[1];
        ple.head_dim = (int) tp->ne[0];
        ple.row_bytes = (size_t) (tp->ne[0] / bs.elems) * bs.bytes;
        if (const GgufTensor * ts = f.tensor("per_layer_token_embd.scale")) {
            std::memcpy(&ple.scale, ts->data, sizeof(float));
        }
        f.release(tp->data, tp->n_bytes);
    }

    layers.resize((size_t) hp.n_layer);
    for (int il = 0; il < hp.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & L = layers[il];
        L.hc_attn_norm = load_gpu(p + "hc_attn_norm.weight", true, false, true);
        L.hc_attn_down_inject = load_gpu(p + "hc_attn_down_inject.weight", false, true, false);
        if (!L.hc_attn_down_inject.ok()) {
            L.hc_attn_down = load_gpu(p + "hc_attn_down.weight", true, true, false);
            L.hc_attn_inject = load_gpu(p + "hc_attn_inject.weight", true, true, false);
        }
        L.hc_attn_up = load_gpu(p + "hc_attn_up.weight", true, true, false);

        L.hc_ffn_norm = load_gpu(p + "hc_ffn_norm.weight", true, false, true);
        L.hc_ffn_down_inject = load_gpu(p + "hc_ffn_down_inject.weight", false, true, false);
        if (!L.hc_ffn_down_inject.ok()) {
            L.hc_ffn_down = load_gpu(p + "hc_ffn_down.weight", true, true, false);
            L.hc_ffn_inject = load_gpu(p + "hc_ffn_inject.weight", true, true, false);
        }
        L.hc_ffn_up = load_gpu(p + "hc_ffn_up.weight", true, true, false);

        if (il == hp.ple_layer) {
            L.ple_key = load_gpu(p + "ple_key.weight", true, true, false);
            L.ple_value = load_gpu(p + "ple_value.weight", true, true, false);
            L.ple_norm_key = load_gpu(p + "ple_norm_key.weight", true, false, true);
            L.ple_norm_query = load_gpu(p + "ple_norm_query.weight", true, false, true);
            L.ple_norm_conv = load_gpu(p + "ple_norm_conv.weight", true, false, true);
            L.ple_conv1d = load_gpu(p + "ple_conv1d.weight", true, false, true);
        }

        if (hp.is_recr[il]) {
            L.wqkv_z = load_gpu(p + "attn_qkv_gate.weight", false, true, false);
            if (!L.wqkv_z.ok()) {
                L.wqkv = load_gpu(p + "attn_qkv.weight", true, true, false);
                L.wqkv_gate = load_gpu(p + "attn_gate.weight", true, true, false);
            }
            L.ssm_beta_alpha = load_gpu(p + "ssm_beta_alpha.weight", false, true, false);
            if (!L.ssm_beta_alpha.ok()) {
                L.ssm_beta = load_gpu(p + "ssm_beta.weight", true, true, false);
                L.ssm_alpha = load_gpu(p + "ssm_alpha.weight", true, true, false);
            }
            L.ssm_conv1d = load_gpu(p + "ssm_conv1d.weight", true, false, true);
            L.ssm_dt = load_gpu(p + "ssm_dt.bias", true, false, true);
            L.ssm_a = load_gpu(p + "ssm_a", true, false, true);
            L.ssm_norm = load_gpu(p + "ssm_norm.weight", true, false, true);
            L.ssm_out = load_gpu(p + "ssm_out.weight", true, true, false);
        } else {
            L.wq = load_gpu(p + "attn_q.weight", true, true, false);
            L.wk = load_gpu(p + "attn_k.weight", true, true, false);
            L.wv = load_gpu(p + "attn_v.weight", true, true, false);
            L.wo = load_gpu(p + "attn_output.weight", true, true, false);
            L.attn_q_norm = load_gpu(p + "attn_q_norm.weight", true, false, true);
            L.attn_k_norm = load_gpu(p + "attn_k_norm.weight", true, false, true);
            L.idx_q_proj = load_gpu(p + "indexer.q_proj.weight", true, true, false);
            L.idx_k_proj = load_gpu(p + "indexer.k_proj.weight", true, true, false);
            L.idx_q_norm = load_gpu(p + "indexer.q_norm.weight", true, false, true);
            L.idx_k_norm = load_gpu(p + "indexer.k_norm.weight", true, false, true);
        }

        L.gate_inp = load_gpu(p + "ffn_gate_inp.weight", true, false, false);
        L.gate_inp_shexp = load_gpu(p + "ffn_gate_inp_shexp.weight", true, false, true);
        L.gate_shexp = load_gpu(p + "ffn_gate_shexp.weight", true, true, false);
        L.up_shexp = load_gpu(p + "ffn_up_shexp.weight", true, true, false);
        L.down_shexp = load_gpu(p + "ffn_down_shexp.weight", true, true, false);
    }

    // 2. Plan GPU-resident vs offloaded MoE layers based on free VRAM after reserving KV + indexer + GDN + staging.
    const DeviceInfo dinfo = describe(q_.get_device());
    const size_t free_now = dinfo.free_bytes ? dinfo.free_bytes
                                             : (dinfo.total_bytes > gpu_weight_bytes ? dinfo.total_bytes - gpu_weight_bytes : 0);
    const size_t kvw = (size_t) hp.n_head_kv * hp.head_dim;
    const size_t kv_elem_bytes = (kv_bits == 16) ? 2 * kvw * sizeof(sycl::half)
                                                 : (kv_bits == 4 ? (kvw + kvw / 8) : (2 * kvw + kvw / 8));
    const size_t kv_reserve = (size_t) hp.n_attn * (size_t) n_ctx * kv_elem_bytes;
    const size_t idx_reserve = (size_t) hp.n_attn * ((size_t) n_ctx / std::max(1, hp.kpool) + 16) *
                               (size_t) hp.idx_head_dim * sizeof(sycl::half);
    const size_t gdn_reserve = (size_t) hp.n_recr * ((size_t) hp.ssm_dt_rank * hp.ssm_state_size * hp.ssm_state_size +
                               (size_t) (hp.ssm_conv_kernel - 1) * hp.gdn_conv_dim()) * sizeof(float);
    const size_t stage_and_scratch = (640ULL << 20);  // 96 MiB stage + 260 MiB macro/scratch + 284 MiB driver headroom
    const size_t total_reserve = kv_reserve + idx_reserve + gdn_reserve + stage_and_scratch;
    size_t moe_vram_budget = free_now > total_reserve ? (free_now - total_reserve) : 0;

    int forced_gpu_moe = -1;
    if (const char * e = std::getenv("ARCANE_QWEN4_GPU_MOE")) forced_gpu_moe = std::atoi(e);

    offloaded.assign((size_t) hp.n_layer, true);
    size_t moe_used = 0;
    for (int il = 0; il < hp.n_layer; ++il) {
        const size_t lbytes = packed_layer_moe_bytes(f, il);
        bool on_gpu = false;
        if (forced_gpu_moe >= 0) {
            on_gpu = (n_gpu_moe < forced_gpu_moe);
        } else {
            on_gpu = (moe_used + lbytes <= moe_vram_budget);
        }
        if (on_gpu) {
            offloaded[il] = false;
            moe_used += lbytes;
            ++n_gpu_moe;
        }
    }

    for (int il = 0; il < hp.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool host_p = offloaded[il];
        load_layer_gate_up(q_, f, il, host_p, layers[il], dev_allocs_, host_allocs_, gpu_weight_bytes, host_weight_bytes);
        const GgufTensor * tdn = f.tensor(p + "ffn_down_exps.weight");
        const bool raw_dn = host_p && tdn && (tdn->type == q::Q4_K || tdn->type == q::Q5_K || tdn->type == q::Q6_K);
        layers[il].down = load_one(q_, f, p + "ffn_down_exps.weight", true, !raw_dn, host_p, false,
                                   dev_allocs_, host_allocs_, gpu_weight_bytes, host_weight_bytes);
    }

    std::fprintf(stderr, "qwen4: loaded %d trunk layers (%d GDN, %d QSA), %d/%d MoE layers on GPU (%.2f GiB VRAM, %.2f GiB host RAM, PLE on NVMe)\n",
                 hp.n_layer, hp.n_recr, hp.n_attn, n_gpu_moe, hp.n_layer,
                 (double) gpu_weight_bytes / (1 << 30), (double) host_weight_bytes / (1 << 30));
}

Qwen4Model::~Qwen4Model() {
    q_.wait();
    for (void * p : dev_allocs_) sycl::free(p, q_);
    for (void * p : host_allocs_) std::free(p);
}

}  // namespace ink

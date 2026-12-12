// Draft-model kernels shared by the DSpark and DFlash2 drafters (moved verbatim from dspark.cpp): RMSNorm,
// residual add, int8 activation quantization, batched Q8_0R DP4A matmuls, the context-KV store, split-K
// context attention + block combine, and the target LM head for a few rows.
#pragma once

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

#include "kernels.h"
#include "quant.h"

namespace ink {
namespace {

inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }

// Elementwise residual add or final output RMSNorm.
template <int M_MAX>
void k_dspark_rmsnorm(sycl::queue & q, const float * x, const float * w, float * y, const int32_t * mp,
                      int x_off_tok, int y_rows, float eps) {
    q.parallel_for(sycl::nd_range<1>((size_t) y_rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int m = (int) it.get_group(0), l = (int) it.get_local_id(0);
        if (m + x_off_tok >= *mp) return;
        const float * sx = x + (size_t) (m + x_off_tok) * D;
        float * sy = y + (size_t) m * D;
        float v[PER];
        float ss = 0.0f;
        for (int k = 0; k < PER; ++k) {
            v[k] = sx[l + k * WG];
            ss += v[k] * v[k];
        }
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = 1.0f / sycl::sqrt(ss / D + eps);
        for (int k = 0; k < PER; ++k) {
            const int i = l + k * WG;
            sy[i] = v[k] * r * w[i];
        }
    });
}

void k_dspark_add(sycl::queue & q, const float * a, float * x, const int32_t * mp, int n_elems_per_tok) {
    q.parallel_for(sycl::range<2>(8, (size_t) n_elems_per_tok), [=](sycl::id<2> id) {
        const int m = (int) id[0], i = (int) id[1];
        if (m >= *mp) return;
        const size_t o = (size_t) m * n_elems_per_tok + i;
        x[o] += a[o];
    });
}

// Symmetric int8 quantization in blocks of 32 for Q8_0R DP4A (supports up to max_tok rows).
void k_dspark_quant_q8(sycl::queue & q, const float * x, size_t x_stride, int cols, int max_tok,
                       const int32_t * ntokp, int8_t * xq, float * xd) {
    const int nblk = cols / 32;
    const size_t nsg = (size_t) max_tok * nblk;
    q.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int tok = (int) (gid / nblk), b = (int) (gid % nblk), lane = (int) sg.get_local_id()[0];
        if (ntokp && tok >= *ntokp) return;
        const float * row = x + (size_t) tok * x_stride + (size_t) b * 32;
        const float v0 = row[2 * lane], v1 = row[2 * lane + 1];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        int8_t * dst = xq + ((size_t) tok * cols + (size_t) b * 32);
        dst[2 * lane] = (int8_t) sycl::rint(v0 * id);
        dst[2 * lane + 1] = (int8_t) sycl::rint(v1 * id);
        if (lane == 0) xd[(size_t) tok * nblk + b] = d;
    });
}

// Quantize hidden[0..K-1][D] for target LM head (also stores xsum for Q4_KR / Q5_KR / Q2_0R).
void k_dspark_quant_lm(sycl::queue & q, const float * x, int max_tok, const int32_t * ntokp,
                       int8_t * xq, float * xd, float * xs) {
    constexpr int nblk = D / 32;
    const size_t nsg = (size_t) max_tok * nblk;
    q.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int tok = (int) (gid / nblk), b = (int) (gid % nblk), lane = (int) sg.get_local_id()[0];
        if (tok >= *ntokp) return;
        const float * row = x + (size_t) tok * D + (size_t) b * 32;
        const float v0 = row[2 * lane], v1 = row[2 * lane + 1];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float sum = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        int8_t * dst = xq + ((size_t) tok * D + (size_t) b * 32);
        dst[2 * lane] = (int8_t) sycl::rint(v0 * id);
        dst[2 * lane + 1] = (int8_t) sycl::rint(v1 * id);
        if (lane == 0) {
            xd[(size_t) tok * nblk + b] = d;
            xs[(size_t) tok * nblk + b] = sum;
        }
    });
}

// Batched unpack-once Q8_0R matmul: y[tok][y_off + row] = W[row] . x[tok], tok in [0, M).
template <int M>
void k_dspark_q8r_mv(sycl::queue & q, WRef w, const int8_t * xq, const float * xd, int cols, int rows,
                     const int32_t * ntokp, float * y, size_t y_stride, int y_off) {
    const int nblk = cols / 32;
    const size_t nsg = (size_t) rows;
    q.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (r >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const int ntok = ntokp ? *ntokp : M;
        const uint8_t * wp_base = w.p + (size_t) r * w.rb;
        const uint8_t * ws_base = w.a + (size_t) r * w.arb;
        float acc[M]{};
        for (int ib = lane; ib < nblk; ib += SG) {
            const sycl::int4 * wp = (const sycl::int4 *) (wp_base + (size_t) ib * 32);
            const sycl::int4 w0 = wp[0], w1 = wp[1];
            const float ws = q::f16(ws_base + (size_t) ib * 2);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < ntok) {
                    const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                    const sycl::int4 x0 = xv[0], x1 = xv[1];
                    int32_t isum = 0;
                    for (int i = 0; i < 4; ++i) isum = dp4a(w0[i], x0[i], isum);
                    for (int i = 0; i < 4; ++i) isum = dp4a(w1[i], x1[i], isum);
                    acc[m] += ws * xd[(size_t) m * nblk + ib] * (float) isum;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < ntok) {
                const float v = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) y[(size_t) m * y_stride + y_off + r] = v;
            }
        }
    });
}

// Fused Q8_0R SwiGLU gate+up: act[tok][row] = silu(W_gate[row].x) * (W_up[row].x).
template <int M>
void k_dspark_ffn_gu(sycl::queue & q, WRef wg, WRef wu, const int8_t * xq, const float * xd, int cols, int nff,
                     const int32_t * ntokp, float * act) {
    const int nblk = cols / 32;
    const size_t nsg = (size_t) nff;
    q.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (r >= nff) return;
        const int lane = (int) sg.get_local_id()[0];
        const int ntok = *ntokp;
        const uint8_t * g_p = wg.p + (size_t) r * wg.rb;
        const uint8_t * g_s = wg.a + (size_t) r * wg.arb;
        const uint8_t * u_p = wu.p + (size_t) r * wu.rb;
        const uint8_t * u_s = wu.a + (size_t) r * wu.arb;
        float ag[M]{}, au[M]{};
        for (int ib = lane; ib < nblk; ib += SG) {
            const sycl::int4 * gp = (const sycl::int4 *) (g_p + (size_t) ib * 32);
            const sycl::int4 * up = (const sycl::int4 *) (u_p + (size_t) ib * 32);
            const sycl::int4 g0 = gp[0], g1 = gp[1];
            const sycl::int4 u0 = up[0], u1 = up[1];
            const float gs = q::f16(g_s + (size_t) ib * 2);
            const float us = q::f16(u_s + (size_t) ib * 2);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < ntok) {
                    const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                    const sycl::int4 x0 = xv[0], x1 = xv[1];
                    int32_t ig = 0, iu = 0;
                    for (int i = 0; i < 4; ++i) {
                        ig = dp4a(g0[i], x0[i], ig);
                        iu = dp4a(u0[i], x0[i], iu);
                    }
                    for (int i = 0; i < 4; ++i) {
                        ig = dp4a(g1[i], x1[i], ig);
                        iu = dp4a(u1[i], x1[i], iu);
                    }
                    const float xd_m = xd[(size_t) m * nblk + ib];
                    ag[m] += gs * xd_m * (float) ig;
                    au[m] += us * xd_m * (float) iu;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < ntok) {
                const float vg = sycl::reduce_over_group(sg, ag[m], sycl::plus<float>());
                const float vu = sycl::reduce_over_group(sg, au[m], sycl::plus<float>());
                if (lane == 0) act[(size_t) m * nff + r] = siluf(vg) * vu;
            }
        }
    });
}

// Mode A KV store: K (RMSNorm + NeoX RoPE) & V (raw) written to layer's KV cache via kv_put.
// Workgroup of HD=128 holds one (tok, kvh, is_v) head.
void k_dspark_kv_put_ctx(sycl::queue & q, const float * kv_in, int tok_off, int n,
                         const float * k_norm_w, const float * inv_freq, const int32_t * pos0p,
                         int8_t * kc, int8_t * vc, sycl::half * ks, sycl::half * vs,
                         int nkv, int ring, int kvlen, float eps, bool kv4) {
    const int kvw = nkv * HD;
    const int groups = 2 * nkv;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sx(HD, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) n * groups * HD, HD), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int gg = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int tok = gg / groups, g = gg % groups;
            const bool is_v = g >= nkv;
            const int kh = g % nkv;
            const float * raw = kv_in + (size_t) tok * (2 * kvw) + (is_v ? kvw : 0) + kh * HD;
            float v = raw[t];
            if (!is_v) {
                const float ss = sycl::reduce_over_group(grp, v * v, sycl::plus<float>());
                const float r = 1.0f / sycl::sqrt(ss / HD + eps);
                sx[t] = v * r * k_norm_w[t];
                sycl::group_barrier(grp);
                const int j = t & 63;
                const float ang = (float) (*pos0p + tok_off + tok) * inv_freq[j];
                const float cs = sycl::cos(ang), sn = sycl::sin(ang);
                const float x0 = sx[j], x1 = sx[j + 64];
                v = (t < 64) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
            }
            const int p = *pos0p + tok_off + tok;
            const int idx = ring ? (p % ring) : p;
            kv_put(grp, it.get_sub_group(), t, v, kv4, is_v ? vc : kc, is_v ? vs : ks,
                   ((size_t) kh * kvlen + idx) * HD + t);
        });
    });
}

// Mode B split-K context attention over injected KV [k_lo, pos0 - 1] (shared across all M query slots).
template <int AWG, int M, int RATIO>
void k_dspark_attn(sycl::queue & q, const float * qf, const int8_t * kc, const int8_t * vc,
                   const sycl::half * ks, const sycl::half * vs, const int32_t * pos0p, const int32_t * mp,
                   float * part, int nh, int nkv, int n_swa, int ring, int kvlen, int ch, int nc,
                   int pstride, bool swa, bool kv4) {
    constexpr int R = M * RATIO;
    constexpr int NSG = AWG / SG;
    constexpr int SPU = NSG / M;
    constexpr int DPL = HD / (SG * SPU);
    static_assert(SPU >= 1 && (SG * SPU * DPL == HD), "k_dspark_attn geometry mismatch");
    static_assert(NSG <= SG, "k_dspark_attn softmax reduction expects NSG <= SG");
    const float scale = 1.0f / std::sqrt((float) HD);

    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> sq8((size_t) R * (HD / 4), cgh);
        sycl::local_accessor<float, 1> sqd((size_t) R * (HD / 32), cgh), sqs((size_t) R * (HD / 32), cgh);
        sycl::local_accessor<sycl::half, 1> sp((size_t) R * ch, cgh);
        sycl::local_accessor<float, 1> sm(R, cgh), sred((size_t) 2 * NSG * R, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) nkv * nc * AWG, AWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int kvh = g / nc, c = g % nc, h0 = kvh * RATIO;
            const int pos0 = *pos0p, ntok = *mp, p_last = pos0 - 1;
            const int lo = swa ? sycl::max(0, pos0 - n_swa + 1) : 0;
            const int k0 = lo + c * ch;
            if (k0 > p_last || p_last < 0) {
                for (int u = 0; u < ntok; ++u)
                    #pragma unroll
                    for (int j = 0; j < RATIO; ++j) {
                        float * out = part + ((size_t) (u * nh + h0 + j) * pstride + c) * (HD + 2);
                        if (t == 0) {
                            out[0] = -INFINITY;
                            out[1] = 0.0f;
                        }
                        if (t < HD) out[2 + t] = 0.0f;
                    }
                return;
            }
            const int R_act = ntok * RATIO;
            {
                const auto sgq = it.get_sub_group();
                const int sgid = (int) sgq.get_group_id()[0], lane = (int) sgq.get_local_id()[0];
                for (int qb = sgid; qb < R_act * (HD / 32); qb += NSG) {
                    const int r = qb / (HD / 32), b = qb % (HD / 32), u = r / RATIO, j = r % RATIO;
                    const float * qrow = qf + ((size_t) u * nh + h0 + j) * HD + b * 32;
                    const float v0 = qrow[2 * lane], v1 = qrow[2 * lane + 1];
                    const float amax = sycl::reduce_over_group(sgq, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                    const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                    const int q0 = (int) sycl::rint(v0 * id), q1 = (int) sycl::rint(v1 * id);
                    const int qs = sycl::reduce_over_group(sgq, q0 + q1, sycl::plus<int>());
                    int8_t * dst = (int8_t *) &sq8[0] + r * HD + b * 32;
                    auto at = [&](int v) { const int w = v / 8, e = v % 8; return kv4 ? (2 * w + (e & 1)) * 4 + e / 2 : v; };
                    dst[at(2 * lane)] = (int8_t) q0;
                    dst[at(2 * lane + 1)] = (int8_t) q1;
                    if (lane == 0) {
                        sqd[qb] = d;
                        sqs[qb] = (float) qs;
                    }
                }
            }
            sycl::group_barrier(grp);
            {
                float sc[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) sc[r] = -INFINITY;
                const int k = k0 + t;
                if (t < ch && k <= p_last) {
                    const int idx = ring ? (k % ring) : k;
                    const size_t kbase = ((size_t) kvh * kvlen + idx) * HD;
                    float dot[R]{};
                    for (int b = 0; b < HD / 32; ++b) {
                        const float ds = (float) ks[kbase / 32 + b];
                        int32_t kw[8];
                        if (kv4) {
                            const sycl::uint4 w4 = *(const sycl::uint4 *) ((const uint8_t *) kc + (kbase + 32 * b) / 2);
                            for (int w = 0; w < 4; ++w) {
                                kw[2 * w] = (int32_t) (w4[w] & 0x0F0F0F0Fu);
                                kw[2 * w + 1] = (int32_t) ((w4[w] >> 4) & 0x0F0F0F0Fu);
                            }
                        } else {
                            const sycl::int4 * p4 = (const sycl::int4 *) (kc + kbase + 32 * b);
                            const sycl::int4 a0 = p4[0], a1 = p4[1];
                            for (int w = 0; w < 4; ++w) {
                                kw[w] = a0[w];
                                kw[4 + w] = a1[w];
                            }
                        }
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int32_t * qw = &sq8[(r * HD + 32 * b) / 4];
                            int32_t is = 0;
                            for (int w = 0; w < 8; ++w) is = dp4a(kw[w], qw[w], is);
                            const float val = kv4 ? (float) is - 8.0f * sqs[r * (HD / 32) + b] : (float) is;
                            dot[r] += ds * sqd[r * (HD / 32) + b] * val;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r)
                        if (r < R_act) sc[r] = dot[r] * scale;
                }
                const auto sgr = it.get_sub_group();
                const int r_sgid = (int) sgr.get_group_id()[0], r_lane = (int) sgr.get_local_id()[0];
                for (int r = 0; r < R_act; ++r) {
                    const float s_mx = sycl::reduce_over_group(sgr, sc[r], sycl::maximum<float>());
                    if (r_lane == 0) sred[r * NSG + r_sgid] = s_mx;
                }
                sycl::group_barrier(grp);
                for (int r = 0; r < R_act; ++r) {
                    const float mx = sycl::reduce_over_group(sgr, r_lane < NSG ? sred[r * NSG + r_lane] : -INFINITY, sycl::maximum<float>());
                    const float pr = (t < ch && sc[r] != -INFINITY && mx != -INFINITY) ? sycl::exp(sc[r] - mx) : 0.0f;
                    if (t < ch) sp[r * ch + t] = (sycl::half) pr;
                    const float s_ls = sycl::reduce_over_group(sgr, pr, sycl::plus<float>());
                    if (r_lane == 0) sred[(R + r) * NSG + r_sgid] = s_ls;
                    if (t == 0) sm[r] = mx;
                }
            }
            sycl::group_barrier(grp);
            {
                const auto sgv = it.get_sub_group();
                const int sgid = (int) sgv.get_group_id()[0], lane = (int) sgv.get_local_id()[0];
                const int u = sgid / SPU, d_sg = sgid % SPU, d_base = (d_sg * SG + lane) * DPL;
                if (u < ntok) {
                    const int nk = sycl::clamp(p_last - k0 + 1, 0, ch);
                    float acc[RATIO][DPL]{};
                    for (int jj = 0; jj < nk; ++jj) {
                        const int kk = k0 + jj;
                        const int idx = ring ? (kk % ring) : kk;
                        const size_t vi = ((size_t) kvh * kvlen + idx) * HD + d_base;
                        float vvals[DPL];
                        if constexpr (DPL == 1) {
                            if (kv4) {
                                const uint8_t by = ((const uint8_t *) vc)[vi / 2];
                                vvals[0] = (float) ((int) ((d_base & 1) ? (by >> 4) : (by & 15)) - 8);
                            } else {
                                vvals[0] = (float) vc[vi];
                            }
                        } else if constexpr (DPL == 2) {
                            if (kv4) {
                                const uint8_t by = ((const uint8_t *) vc)[vi / 2];
                                vvals[0] = (float) ((int) (by & 15) - 8);
                                vvals[1] = (float) ((int) (by >> 4) - 8);
                            } else {
                                const sycl::vec<int8_t, 2> v2 = *(const sycl::vec<int8_t, 2> *) (vc + vi);
                                vvals[0] = (float) v2[0];
                                vvals[1] = (float) v2[1];
                            }
                        } else {
                            kv_get<DPL>(vc, kv4, vi, vvals);
                        }
                        const float vd = (float) vs[vi / 32];
                        #pragma unroll
                        for (int j = 0; j < RATIO; ++j) {
                            const float wj = (float) sp[(u * RATIO + j) * ch + jj] * vd;
                            #pragma unroll
                            for (int e = 0; e < DPL; ++e) acc[j][e] += wj * vvals[e];
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < RATIO; ++j) {
                        const float ls = d_sg == 0
                            ? sycl::reduce_over_group(sgv, lane < NSG ? sred[(R + u * RATIO + j) * NSG + lane] : 0.0f, sycl::plus<float>())
                            : 0.0f;
                        float * out = part + ((size_t) (u * nh + h0 + j) * pstride + c) * (HD + 2);
                        #pragma unroll
                        for (int e = 0; e < DPL; ++e) out[2 + d_base + e] = acc[j][e];
                        if (d_sg == 0 && lane == 0) {
                            out[0] = sm[u * RATIO + j];
                            out[1] = ls;
                        }
                    }
                }
            }
        });
    });
}

// Mode B combine: merges split-K context chunks with the M bidirectional ephemeral block tokens (K_blk, V_blk).
template <int M>
void k_dspark_combine(sycl::queue & q, const float * qf, const float * kblk, const float * vblk,
                      const float * part, float * att, const int32_t * pos0p, const int32_t * mp,
                      int nh, int nkv, int ratio, int n_swa, int ch, int nc, int pstride, bool swa) {
    const float scale = 1.0f / std::sqrt((float) HD);
    constexpr int NSG = HD / SG;  // 8
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sdot((size_t) M * NSG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) M * nh * HD, HD), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int gh = (int) it.get_group(0), d = (int) it.get_local_id(0);
            const int u = gh / nh, h = gh % nh, kvh = h / ratio;
            const int ntok = *mp;
            if (u >= ntok) return;
            const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const float qd = qf[((size_t) u * nh + h) * HD + d];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float kd = (m < ntok) ? kblk[((size_t) m * nkv + kvh) * HD + d] : 0.0f;
                const float ss = sycl::reduce_over_group(sg, qd * kd, sycl::plus<float>());
                if (lane == 0) sdot[m * NSG + sgid] = ss;
            }
            sycl::group_barrier(grp);
            float sc_blk[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float dot = sycl::reduce_over_group(sg, lane < NSG ? sdot[m * NSG + lane] : 0.0f, sycl::plus<float>());
                sc_blk[m] = (m < ntok) ? dot * scale : -INFINITY;
            }
            const int pos0 = *pos0p;
            const int lo = swa ? sycl::max(0, pos0 - n_swa + 1) : 0;
            const int active_nc = (pos0 > lo) ? sycl::min(nc, (pos0 - lo + ch - 1) / ch) : 0;
            const float * base = part + ((size_t) (u * nh + h) * pstride) * (HD + 2);
            float Mmax = -INFINITY;
            for (int c = 0; c < active_nc; ++c) Mmax = sycl::fmax(Mmax, base[(size_t) c * (HD + 2)]);
            #pragma unroll
            for (int m = 0; m < M; ++m) Mmax = sycl::fmax(Mmax, sc_blk[m]);

            float L = 0.0f, acc = 0.0f;
            for (int c = 0; c < active_nc; ++c) {
                const float mc = base[(size_t) c * (HD + 2)];
                if (mc == -INFINITY) continue;
                const float w = sycl::exp(mc - Mmax);
                L += base[(size_t) c * (HD + 2) + 1] * w;
                acc += base[(size_t) c * (HD + 2) + 2 + d] * w;
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < ntok) {
                    const float w = sycl::exp(sc_blk[m] - Mmax);
                    L += w;
                    acc += vblk[((size_t) m * nkv + kvh) * HD + d] * w;
                }
            }
            att[((size_t) u * nh + h) * HD + d] = L > 0.0f ? acc / L : 0.0f;
        });
    });
}

// Target shared LM head for K slots (uncapped, supports DP4A Q8_0R/Q6_KR/Q4_KR + generic decode32f fallback).
template <uint32_t T, int K_MAX, bool STAGE = false>
sycl::event k_dspark_lm_head(sycl::queue & q, WRef w, const int8_t * xq, const float * xd, const float * xsum,
                              const float * xf, int cols, int rows, const int32_t * kp, float * y) {
    constexpr int nblk = D / 32;
    const size_t nsg = (size_t) rows;
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint64_t, 1> gl(STAGE ? grid64<T>() : 1, cgh);
        sycl::local_accessor<uint8_t, 1> ksl(STAGE ? 128 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            q::Tabs tb;
            if constexpr (STAGE) tb = stage<T>(it, &gl[0], &ksl[0]);
            const auto sg = it.get_sub_group();
            const int r = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
            if (r >= rows) return;
            const int lane = (int) sg.get_local_id()[0];
            const int ntok = *kp;
            const RowRef rr = row_of(w, r);
            float acc[K_MAX]{};
            if constexpr (T == q::Q8_0R) {
                for (int ib = lane; ib < nblk; ib += SG) {
                    const sycl::int4 * wp = (const sycl::int4 *) (rr.p + (size_t) ib * 32);
                    const sycl::int4 w0 = wp[0], w1 = wp[1];
                    const float ws = q::f16(rr.a + (size_t) ib * 2);
                    #pragma unroll
                    for (int m = 0; m < K_MAX; ++m) {
                        if (m < ntok) {
                            const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                            const sycl::int4 x0 = xv[0], x1 = xv[1];
                            int32_t isum = 0;
                            for (int i = 0; i < 4; ++i) isum = dp4a(w0[i], x0[i], isum);
                            for (int i = 0; i < 4; ++i) isum = dp4a(w1[i], x1[i], isum);
                            acc[m] += ws * xd[(size_t) m * nblk + ib] * (float) isum;
                        }
                    }
                }
            } else if constexpr (T == q::Q6_KR) {
                for (int ib = lane; ib < nblk; ib += SG) {
                    const sycl::int4 * wp = (const sycl::int4 *) (rr.p + (size_t) ib * 32);
                    const sycl::int4 w0 = wp[0], w1 = wp[1];
                    const float d = q::f16(rr.a2 + (size_t) (ib / 8) * 2);
                    const float s0 = d * (float) (int8_t) rr.a[2 * ib];
                    const float s1 = d * (float) (int8_t) rr.a[2 * ib + 1];
                    #pragma unroll
                    for (int m = 0; m < K_MAX; ++m) {
                        if (m < ntok) {
                            const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                            const sycl::int4 x0 = xv[0], x1 = xv[1];
                            int32_t is0 = 0, is1 = 0;
                            for (int i = 0; i < 4; ++i) is0 = dp4a(w0[i], x0[i], is0);
                            for (int i = 0; i < 4; ++i) is1 = dp4a(w1[i], x1[i], is1);
                            acc[m] += xd[(size_t) m * nblk + ib] * (s0 * (float) is0 + s1 * (float) is1);
                        }
                    }
                }
            } else if constexpr (T == q::Q4_KR) {
                for (int ib = lane; ib < nblk; ib += SG) {
                    const int g = ib / 2, hi = ib & 1;
                    const uint8_t * qp = rr.p + (size_t) g * 32;
                    int32_t w[8];
                    const int sh = hi ? 4 : 0;
                    for (int j = 0; j < 2; ++j) {
                        const sycl::uint4 w4 = *(const sycl::uint4 *) (qp + 16 * j);
                        for (int k = 0; k < 4; ++k) w[4 * j + k] = (int32_t) ((w4[k] >> sh) & 0x0F0F0F0Fu);
                    }
                    const uint16_t dd = q::rd16(rr.a2 + (ib / 8) * 4), dm = q::rd16(rr.a2 + (ib / 8) * 4 + 2);
                    const float s0 = q::f16((const uint8_t *) &dd) * (float) rr.a[2 * ib];
                    const float m0 = -q::f16((const uint8_t *) &dm) * (float) rr.a[2 * ib + 1];
                    #pragma unroll
                    for (int m = 0; m < K_MAX; ++m) {
                        if (m < ntok) {
                            const int blk = m * nblk + ib;
                            const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                            const sycl::int4 x0 = xv[0], x1 = xv[1];
                            int32_t isum = 0;
                            for (int i = 0; i < 4; ++i) isum = dp4a(w[i], x0[i], isum);
                            for (int i = 0; i < 4; ++i) isum = dp4a(w[4 + i], x1[i], isum);
                            acc[m] += s0 * xd[blk] * (float) isum + m0 * xsum[blk];
                        }
                    }
                }
            } else if constexpr (q::shape(T).elems == 1) {
                for (int c = lane * 16; c < cols; c += SG * 16) {
                    float wv[16];
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t * p = rr.p + (size_t) (c + j) * q::shape(T).bytes;
                        if constexpr (T == q::F32) wv[j] = sycl::bit_cast<float>(q::rd32(p));
                        else if constexpr (T == q::F16) wv[j] = q::f16(p);
                        else wv[j] = q::bf16(p);
                    }
                    #pragma unroll
                    for (int m = 0; m < K_MAX; ++m) {
                        if (m < ntok) {
                            const float * xb = xf + (size_t) m * cols + c;
                            for (int j = 0; j < 16; ++j) acc[m] += wv[j] * xb[j];
                        }
                    }
                }
            } else {
                constexpr q::BlockShape bs = q::shape(T);
                for (int c0 = lane * 32; c0 < cols; c0 += SG * 32) {
                    float wv[32];
                    q::decode32f(T, rr.p + (size_t) (c0 / bs.elems) * bs.bytes, (c0 % bs.elems) / 32,
                                 [&](int j, float val) { wv[j] = val; }, tb);
                    #pragma unroll
                    for (int m = 0; m < K_MAX; ++m) {
                        if (m < ntok) {
                            const float * xb = xf + (size_t) m * cols + c0;
                            for (int j = 0; j < 32; ++j) acc[m] += wv[j] * xb[j];
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < K_MAX; ++m) {
                if (m < ntok) {
                    const float yv = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) y[(size_t) m * rows + r] = yv;
                }
            }
        });
    });
}

}  // namespace
}  // namespace ink

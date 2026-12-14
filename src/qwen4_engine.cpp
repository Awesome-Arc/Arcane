// Qwen4-35B-A3B (general.architecture = "qwen4exp") execution engine for Arcane.
#include "qwen4_engine.h"

#include "device.h"
#include "kernels.h"
#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace ink {

namespace {

namespace xmx = sycl::ext::oneapi::experimental::matrix;

// Specialized dispatch for the exact quant formats used in Qwen4-35B-A3B matmuls (keeps AOT build ~35s).
template <class F> void dispatch_q4_mm(uint32_t t, F && f) {
    switch (t) {
        case q::F32:   f(TypeTag<q::F32>{});   return;
        case q::F16:   f(TypeTag<q::F16>{});   return;
        case q::BF16:  f(TypeTag<q::BF16>{});  return;
        case q::Q8_0R: f(TypeTag<q::Q8_0R>{}); return;
        case q::Q4_KR: f(TypeTag<q::Q4_KR>{}); return;
        case q::Q5_KR: f(TypeTag<q::Q5_KR>{}); return;
        case q::Q6_KR: f(TypeTag<q::Q6_KR>{}); return;
        default: throw std::runtime_error("qwen4: unsupported matmul weight ktype " + std::to_string(t));
    }
}

template <class F> void dispatch_q4_moe_prefill(uint32_t t, F && f) {
    switch (t) {
        case q::Q4_KR: f(TypeTag<q::Q4_KR>{}); return;
        case q::Q5_KR: f(TypeTag<q::Q5_KR>{}); return;
        case q::Q6_KR: f(TypeTag<q::Q6_KR>{}); return;
        case q::Q4_K:  f(TypeTag<q::Q4_K>{});  return;
        case q::Q5_K:  f(TypeTag<q::Q5_K>{});  return;
        case q::Q6_K:  f(TypeTag<q::Q6_K>{});  return;
        default: dispatch_q4_mm(t, std::forward<F>(f)); return;
    }
}

template <class F> void dispatch_q4_embed(uint32_t t, F && f) {
    switch (t) {
        case q::F32:    f(TypeTag<q::F32>{});    return;
        case q::F16:    f(TypeTag<q::F16>{});    return;
        case q::BF16:   f(TypeTag<q::BF16>{});   return;
        case q::Q8_0:   f(TypeTag<q::Q8_0>{});   return;
        case q::Q4_K:   f(TypeTag<q::Q4_K>{});   return;
        case q::Q5_K:   f(TypeTag<q::Q5_K>{});   return;
        case q::Q6_K:   f(TypeTag<q::Q6_K>{});   return;
        case q::IQ4_NL: f(TypeTag<q::IQ4_NL>{}); return;
        default: throw std::runtime_error("qwen4: unsupported tok_embd type " + std::to_string(t));
    }
}

inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float softplusf(float x) { return x > 20.0f ? x : sycl::log1p(sycl::exp(x)); }

// ---- Token embedding lookup -> replicate across hc_mult streams into res_hc[ntok, hc, D]
template <uint32_t T>
void k_q4_embed(sycl::queue & q, const WRef w, const int32_t * toks, float * res_hc, int ntok, int D, int hc) {
    const int hc_dim = hc * D;
    q.parallel_for(sycl::nd_range<1>((size_t) ntok * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int t = (int) it.get_group(0);
        const int tid = (int) it.get_local_id(0);
        const int tok = toks[t];
        const uint8_t * row = w.p + (size_t) tok * w.rb;
        float * out = res_hc + (size_t) t * hc_dim;
        constexpr q::BlockShape bs = q::shape(T);
        const q::Tabs tb;
        if constexpr (bs.elems == 1) {
            for (int d = tid; d < D; d += WG) {
                const uint8_t * p = row + (size_t) d * bs.bytes;
                float v = 0.0f;
                if constexpr (T == q::F32) v = sycl::bit_cast<float>(q::rd32(p));
                else if constexpr (T == q::F16) v = q::f16(p);
                else v = q::bf16(p);
                for (int c = 0; c < hc; ++c) out[c * D + d] = v;
            }
        } else {
            // Decode 32-element sub-blocks: each thread handles blocks strided by WG
            for (int c0 = tid * 32; c0 < D; c0 += WG * 32) {
                const uint8_t * blk = row + (size_t) (c0 / bs.elems) * bs.bytes;
                const int sub = (c0 % bs.elems) / 32;
                q::decode32f(T, blk, sub, [&](int k, float v) {
                    for (int c = 0; c < hc; ++c) out[c * D + c0 + k] = v;
                }, tb);
            }
        }
    });
}

// ---- Single-token GEMV: y[r] = W[r] . x (uses 4 SGs/WG for small row counts to saturate all 20 Xe-cores!)
template <uint32_t T>
void k_q4_mv(sycl::queue & q, const WRef w, int cols, int rows, const float * x, float * y) {
    if (rows <= 512) {
        constexpr int R4 = 4, W4 = R4 * SG;
        const size_t groups = ((size_t) rows + R4 - 1) / R4;
        q.parallel_for(sycl::nd_range<1>(groups * W4, W4), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int row = (int) (it.get_group(0) * R4 + sg.get_group_id()[0]);
            if (row >= rows) return;
            const int lane = (int) sg.get_local_id()[0];
            const q::Tabs tb;
            const float acc = lane_dot<T>(row_of(w, (size_t) row), cols, x, x, 1 << 30, lane, tb);
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) y[row] = sum;
        });
        return;
    }
    const size_t groups = ((size_t) rows + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (row >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        const float acc = lane_dot<T>(row_of(w, (size_t) row), cols, x, x, 1 << 30, lane, tb);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[row] = sum;
    });
}

// Fused 2-matrix single-token GEMV sharing same input x and same quant type T
template <uint32_t T>
void k_q4_mv2(sycl::queue & q, const WRef w0, int r0, float * y0, const WRef w1, int r1, float * y1, int cols, const float * x) {
    const int tot = r0 + r1;
    const size_t groups = ((size_t) tot + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int idx = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (idx >= tot) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        const bool is1 = idx >= r0;
        const int row = is1 ? (idx - r0) : idx;
        const float acc = lane_dot<T>(row_of(is1 ? w1 : w0, (size_t) row), cols, x, x, 1 << 30, lane, tb);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) (is1 ? y1 : y0)[row] = sum;
    });
}

// Fused 3-matrix single-token GEMV sharing same input x and same quant type T (QSA Q/K/V)
template <uint32_t T>
void k_q4_mv3(sycl::queue & q, const WRef w0, int r0, float * y0, const WRef w1, int r1, float * y1,
              const WRef w2, int r2, float * y2, int cols, const float * x) {
    const int r01 = r0 + r1;
    const int tot = r01 + r2;
    const size_t groups = ((size_t) tot + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int idx = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (idx >= tot) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        const WRef w = idx < r0 ? w0 : (idx < r01 ? w1 : w2);
        const int row = idx < r0 ? idx : (idx < r01 ? (idx - r0) : (idx - r01));
        float * y = idx < r0 ? y0 : (idx < r01 ? y1 : y2);
        const float acc = lane_dot<T>(row_of(w, (size_t) row), cols, x, x, 1 << 30, lane, tb);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[row] = sum;
    });
}

// Fused shared expert gate + up + SwiGLU for ntok == 1 (1 launch instead of 3, 4 SGs/WG for high occupancy!)
template <uint32_t T>
void k_q4_shexp_gate_up_swiglu(sycl::queue & q, const WRef wg, const WRef wu, int D, int nff, const float * x, float * out) {
    constexpr int R4 = 4, W4 = R4 * SG;
    const size_t groups = ((size_t) nff + R4 - 1) / R4;
    q.parallel_for(sycl::nd_range<1>(groups * W4, W4), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int row = (int) (it.get_group(0) * R4 + sg.get_group_id()[0]);
        if (row >= nff) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        const float ga = lane_dot<T>(row_of(wg, (size_t) row), D, x, x, 1 << 30, lane, tb);
        const float ua = lane_dot<T>(row_of(wu, (size_t) row), D, x, x, 1 << 30, lane, tb);
        const float gv = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
        const float uv = sycl::reduce_over_group(sg, ua, sycl::plus<float>());
        if (lane == 0) out[row] = siluf(gv) * uv;
    });
}

// ---- Batched XMX GEMM: Y[t, r] = W[r] . X[t] (supports arbitrary rows and ntok >= 1)
constexpr int QXT = 32, QXR = 64, QXK = 128, QXMT = QXT / 32;
template <uint32_t T>
void k_q4_xmm(sycl::queue & q, const WRef w, int cols, int rows, const float * x, size_t xs, float * y, size_t ys, int ntok) {
    const int ttiles = (ntok + QXT - 1) / QXT;
    const int rtiles = (rows + QXR - 1) / QXR;
    const bool ragged = (cols % QXK) != 0;
    const bool vec_ok = (xs % 4 == 0) && (cols % 8 == 0);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sA(QXT * QXK, cgh);
        constexpr int SB = QXK * QXR > 2 * RPG * QXMT * 128 ? QXK * QXR : 2 * RPG * QXMT * 128;
        using Half2 = sycl::vec<sycl::half, 2>;
        sycl::local_accessor<Half2, 1> sB(SB / 2, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) rtiles * ttiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_id()[0];
            const int rt = g / ttiles, tt = g % ttiles;
            const int r_base = rt * QXR, tok_base = tt * QXT;
            const int sm = sgid / 4, sn = sgid % 4;
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[QXMT];
            for (int m = 0; m < QXMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            const q::Tabs tb;
            constexpr int V = step_vals<T>();
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto * sb_h = reinterpret_cast<sycl::half *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sb_h);
            for (int k0 = 0; k0 < cols; k0 += QXK) {
                if (vec_ok) {
                    for (int i = t; i < QXT * QXK / 8; i += WG) {
                        const int u = i / (QXK / 8), c = k0 + (i % (QXK / 8)) * 8, tok = tok_base + u;
                        sycl::vec<sycl::half, 8> v8(0.0f);
                        if (tok < ntok && c < cols) {
                            const float * xr = x + (size_t) tok * xs + c;
                            const sycl::float4 a0 = *(const sycl::float4 *) xr, a1 = *(const sycl::float4 *) (xr + 4);
                            for (int e = 0; e < 4; ++e) {
                                v8[e] = (sycl::half) a0[e];
                                v8[4 + e] = (sycl::half) a1[e];
                            }
                        }
                        *(sycl::vec<sycl::half, 8> *) &sA[u * QXK + (i % (QXK / 8)) * 8] = v8;
                    }
                } else {
                    for (int i = t; i < QXT * QXK; i += WG) {
                        const int u = i / QXK, c = k0 + i % QXK, tok = tok_base + u;
                        sA[i] = (tok < ntok && c < cols) ? (sycl::half) x[(size_t) tok * xs + c] : (sycl::half) 0.0f;
                    }
                }
                if (ragged) {
                    for (int i = t; i < QXK * QXR / 2; i += WG) sB[i] = Half2(0.0f);
                    sycl::group_barrier(it.get_group());
                }
                for (int item = t; item < QXR * (QXK / V); item += WG) {
                    const int n = item % QXR, st = item / QXR;
                    const int r = r_base + n;
                    if (r < rows && k0 + st * V < cols) {
                        step_decode_packed<T>(row_of(w, (size_t) r), k0 / V + st,
                                              [&](int c, float v0, float v1) { sB[((c - k0) / 2) * QXR + n] = Half2((sycl::half) v0, (sycl::half) v1); }, tb);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < QXK; kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + kk * QXR + sn * 32, 2 * QXR);
                    for (int m = 0; m < QXMT; ++m) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + (sm * QXMT + m) * 8 * QXK + kk, QXK);
                        xmx::joint_matrix_mad(sg, acc[m], ma, mb, acc[m]);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            float * sCg = reinterpret_cast<float *>(sb_h);
            auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCg);
            for (int m = 0; m < QXMT; ++m) xmx::joint_matrix_store(sg, acc[m], pC + (sgid * QXMT + m) * 128, 16, xmx::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int i = t; i < QXT * QXR; i += WG) {
                const int u = i / QXR, n = i % QXR;
                const int tok = tok_base + u, r = r_base + n;
                const int sgo = (u / (8 * QXMT)) * 4 + n / 16, m = (u / 8) % QXMT;
                if (tok < ntok && r < rows) y[(size_t) tok * ys + r] = sCg[(sgo * QXMT + m) * 128 + (u % 8) * 16 + n % 16];
            }
        });
    });
}

// ---- Grouped XMX GEMM for Qwen4 MoE (SwiGLU gate_up + split gate/up + scatter-add down)
constexpr int QGT = 32, QGR = 128, QGK = 128, QGNS = QGR / 16, QGMT = QGT / 8 / (RPG / QGNS);
enum QGxMode { QGX_SWIGLU, QGX_ADD, QGX_SILU, QGX_MUL };

template <uint32_t T, int MODE, typename XT>
sycl::event k_q4_gxmm(sycl::queue & q, const WRef w, int cols, int rows_e, const XT * x, size_t xs, int pdiv,
                      const int32_t * pairs, const int32_t * tiles, int max_tiles, const float * pw,
                      float * y, size_t ys, sycl::half * act, int nff, int tdiv,
                      const int32_t * tile_off, int e0, int e1) {
    const int rtiles = rows_e / QGR;
    const bool ragged = (cols % QGK) != 0;
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sA(QGT * QGK, cgh);
        constexpr int SB = QGK * QGR > 2 * RPG * QGMT * 128 ? QGK * QGR : 2 * RPG * QGMT * 128;
        using Half2 = sycl::vec<sycl::half, 2>;
        sycl::local_accessor<Half2, 1> sB(SB / 2, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) max_tiles * rtiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_id()[0];
            const int t_lo = tile_off ? tile_off[e0] : 0;
            const int t_hi = tile_off ? tile_off[e1] : tiles[0];
            const int tile = t_lo + (g / rtiles), rt = g % rtiles;
            if (tile >= t_hi) return;
            const int e = tiles[1 + 3 * tile], first = tiles[2 + 3 * tile], nb = tiles[3 + 3 * tile];
            const int e_local = tile_off ? (e - e0) : e;
            auto grow = [&](int n) {
                return MODE == QGX_SWIGLU ? (n < QGR / 2 ? rt * (QGR / 2) + n : nff + rt * (QGR / 2) + n - QGR / 2) : rt * QGR + n;
            };
            const int sm = sgid / QGNS, sn = sgid % QGNS;
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[QGMT];
            for (int m = 0; m < QGMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            const q::Tabs tb;
            constexpr int V = step_vals<T>();
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto * sb_h = reinterpret_cast<sycl::half *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sb_h);
            for (int k0 = 0; k0 < cols; k0 += QGK) {
                for (int i = t; i < QGT * QGK / 8; i += WG) {
                    const int u = i / (QGK / 8), c = k0 + (i % (QGK / 8)) * 8;
                    sycl::vec<sycl::half, 8> v8(0.0f);
                    if (u < nb && c < cols) {
                        const XT * xr = x + (size_t) (pairs[first + u] / pdiv) * xs + c;
                        if constexpr (std::is_same_v<XT, sycl::half>) {
                            v8 = *(const sycl::vec<sycl::half, 8> *) xr;
                        } else {
                            const sycl::float4 a0 = *(const sycl::float4 *) xr, a1 = *(const sycl::float4 *) (xr + 4);
                            for (int ee = 0; ee < 4; ++ee) {
                                v8[ee] = (sycl::half) a0[ee];
                                v8[4 + ee] = (sycl::half) a1[ee];
                            }
                        }
                    }
                    *(sycl::vec<sycl::half, 8> *) &sA[u * QGK + (i % (QGK / 8)) * 8] = v8;
                }
                if (ragged) {
                    for (int i = t; i < QGK * QGR / 2; i += WG) sB[i] = Half2(0.0f);
                    sycl::group_barrier(it.get_group());
                }
                for (int item = t; item < QGR * (QGK / V); item += WG) {
                    const int n = item % QGR, st = item / QGR;
                    if (k0 + st * V < cols) {
                        step_decode_packed<T>(row_of(w, (size_t) e_local * rows_e + grow(n)), k0 / V + st,
                                              [&](int c, float v0, float v1) { sB[((c - k0) / 2) * QGR + n] = Half2((sycl::half) v0, (sycl::half) v1); }, tb);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < QGK; kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + kk * QGR + sn * 32, 2 * QGR);
                    for (int m = 0; m < QGMT; ++m) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + (sm * QGMT + m) * 8 * QGK + kk, QGK);
                        xmx::joint_matrix_mad(sg, acc[m], ma, mb, acc[m]);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            float * sCg = reinterpret_cast<float *>(sb_h);
            auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCg);
            for (int m = 0; m < QGMT; ++m) xmx::joint_matrix_store(sg, acc[m], pC + (sgid * QGMT + m) * 128, 16, xmx::layout::row_major);
            sycl::group_barrier(it.get_group());
            auto cval = [&](int u, int n) {
                const int sgo = (u / (8 * QGMT)) * QGNS + n / 16, m = (u / 8) % QGMT;
                return sCg[(sgo * QGMT + m) * 128 + (u % 8) * 16 + n % 16];
            };
            if constexpr (MODE == QGX_SWIGLU) {
                for (int i = t; i < nb * (QGR / 2); i += WG) {
                    const int u = i / (QGR / 2), n = i % (QGR / 2);
                    const int pair = pairs[first + u];
                    const float gv = cval(u, n);
                    const float uv = cval(u, n + QGR / 2);
                    act[(size_t) pair * nff + rt * (QGR / 2) + n] = (sycl::half) (siluf(gv) * uv);
                }
            } else if constexpr (MODE == QGX_SILU) {
                for (int i = t; i < nb * QGR; i += WG) {
                    const int u = i / QGR, n = i % QGR;
                    const int pair = pairs[first + u];
                    act[(size_t) pair * nff + rt * QGR + n] = (sycl::half) siluf(cval(u, n));
                }
            } else if constexpr (MODE == QGX_MUL) {
                for (int i = t; i < nb * QGR; i += WG) {
                    const int u = i / QGR, n = i % QGR;
                    const int pair = pairs[first + u];
                    const size_t idx = (size_t) pair * nff + rt * QGR + n;
                    act[idx] = (sycl::half) ((float) act[idx] * cval(u, n));
                }
            } else {
                for (int i = t; i < nb * QGR; i += WG) {
                    const int u = i / QGR, n = i % QGR;
                    const int pair = pairs[first + u];
                    const float val = cval(u, n) * (pw ? pw[pair] : 1.0f);
                    sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(y[(size_t) (pair / tdiv) * ys + rt * QGR + n])
                        .fetch_add(val);
                }
            }
        });
    });
}

// ---- Decode GPU-resident MoE kernels (ntok == 1)
template <uint32_t T>
void k_q4_moe_gate_up_swiglu(sycl::queue & q, const WRef w, int D, int nff, const float * x,
                             const int32_t * ids, int n_used, float * act) {
    const size_t nsg = (size_t) n_used * nff;
    const size_t groups = (nsg + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int lane = (int) sg.get_local_id()[0];
        const int k = (int) (gid / nff), r = (int) (gid % nff);
        const int e = ids[k];
        const q::Tabs tb;
        const size_t base = (size_t) e * (2 * nff);
        const float ga = lane_dot<T>(row_of(w, base + r), D, x, x, 1 << 30, lane, tb);
        const float ua = lane_dot<T>(row_of(w, base + nff + r), D, x, x, 1 << 30, lane, tb);
        const float gv = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
        const float uv = sycl::reduce_over_group(sg, ua, sycl::plus<float>());
        if (lane == 0) act[(size_t) k * nff + r] = siluf(gv) * uv;
    });
}

template <uint32_t T>
void k_q4_moe_gate_silu(sycl::queue & q, const WRef w, int D, int nff, const float * x,
                        const int32_t * ids, int n_used, float * act) {
    const size_t nsg = (size_t) n_used * nff;
    const size_t groups = (nsg + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int lane = (int) sg.get_local_id()[0];
        const int k = (int) (gid / nff), r = (int) (gid % nff);
        const int e = ids[k];
        const q::Tabs tb;
        const float ga = lane_dot<T>(row_of(w, (size_t) e * nff + r), D, x, x, 1 << 30, lane, tb);
        const float gv = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
        if (lane == 0) act[(size_t) k * nff + r] = siluf(gv);
    });
}

template <uint32_t T>
void k_q4_moe_up_mul(sycl::queue & q, const WRef w, int D, int nff, const float * x,
                     const int32_t * ids, int n_used, float * act) {
    const size_t nsg = (size_t) n_used * nff;
    const size_t groups = (nsg + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int lane = (int) sg.get_local_id()[0];
        const int k = (int) (gid / nff), r = (int) (gid % nff);
        const int e = ids[k];
        const q::Tabs tb;
        const float ua = lane_dot<T>(row_of(w, (size_t) e * nff + r), D, x, x, 1 << 30, lane, tb);
        const float uv = sycl::reduce_over_group(sg, ua, sycl::plus<float>());
        if (lane == 0) act[(size_t) k * nff + r] *= uv;
    });
}

template <uint32_t T>
void k_q4_moe_down_sum(sycl::queue & q, const WRef w, int nff, int D, const float * act,
                       const int32_t * ids, const float * wts, int n_used, float * y) {
    if (n_used == 8 && (D % 2) == 0) {
        // High-occupancy k_down8: 2 rows x 8 experts per WG -> D/2 = 1024 WGs across 20 Xe-cores!
        q.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> part(RPG, cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t) (D / 2) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const auto sg = it.get_sub_group();
                const int s = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
                const int k = s & 7, row = (int) it.get_group(0) * 2 + (s >> 3);
                const int e = ids[k];
                const q::Tabs tb;
                const float a = lane_dot<T>(row_of(w, (size_t) e * D + row), nff, act + (size_t) k * nff, act, 1 << 30, lane, tb);
                const float v = sycl::reduce_over_group(sg, a, sycl::plus<float>());
                if (lane == 0) part[s] = wts[k] * v;
                sycl::group_barrier(it.get_group());
                if (k == 0 && lane == 0) {
                    float tot = 0.0f;
                    for (int j = 0; j < 8; ++j) tot += part[s + j];
                    y[row] = tot;
                }
            });
        });
        return;
    }
    const size_t groups = ((size_t) D + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (row >= D) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        float tot = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            const int e = ids[k];
            const float a = lane_dot<T>(row_of(w, (size_t) e * D + row), nff, act + (size_t) k * nff, act, 1 << 30, lane, tb);
            tot += wts[k] * sycl::reduce_over_group(sg, a, sycl::plus<float>());
        }
        if (lane == 0) y[row] = tot;
    });
}

// ---- Fused Hyper-Connections 1-token kernels (eliminates 162 launches/tok + d_hc_gate_ round-trip!)
template <uint32_t T>
void k_q4_hc_down_silu_split(sycl::queue & q, const WRef w, int cols, int lr, int hc, bool has_inj,
                             const float * xn, float * lo, float * inj) {
    constexpr int R4 = 4, W4 = R4 * SG;
    const int rows = lr + (has_inj ? hc : 0);
    const float inv_hc = 1.0f / (float) hc;
    const size_t groups = ((size_t) rows + R4 - 1) / R4;
    q.parallel_for(sycl::nd_range<1>(groups * W4, W4), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int row = (int) (it.get_group(0) * R4 + sg.get_group_id()[0]);
        if (row >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        const float acc = lane_dot<T>(row_of(w, (size_t) row), cols, xn, xn, 1 << 30, lane, tb);
        const float v = sycl::reduce_over_group(sg, acc, sycl::plus<float>()) * inv_hc;
        if (lane == 0) {
            if (row < lr) lo[row] = siluf(v);
            else inj[row - lr] = v;
        }
    });
}

template <uint32_t T>
void k_q4_hc_up_mix(sycl::queue & q, const WRef w_up, int lr, int hc, int D,
                    const float * lo, const float * xn, float * cur) {
    const float inv_hc = 1.0f / (float) hc;
    const size_t groups = ((size_t) D + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int d = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (d >= D) return;
        const int lane = (int) sg.get_local_id()[0];
        const q::Tabs tb;
        float out = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float acc = lane_dot<T>(row_of(w_up, (size_t) c * D + d), lr, lo, lo, 1 << 30, lane, tb);
            const float g = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) out += xn[(size_t) c * D + d] * sigmoidf(g);
        }
        if (lane == 0) cur[d] = out * inv_hc;
    });
}

// ---- Hyper-Connections kernels
void k_q4_hc_norm(sycl::queue & q, const float * res_hc, const float * w_norm, float * xn, int ntok, int hc, int D, float eps) {
    const int hc_dim = hc * D;
    q.parallel_for(sycl::nd_range<1>((size_t) ntok * hc * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const int g = (int) it.get_group(0);
        const int t = g / hc, c = g % hc;
        const int tid = (int) it.get_local_id(0);
        const float * x = res_hc + (size_t) t * hc_dim + (size_t) c * D;
        const float * w = w_norm + (size_t) c * D;
        float * o = xn + (size_t) t * hc_dim + (size_t) c * D;
        float ss = 0.0f;
        for (int d = tid; d < D; d += WG) ss += x[d] * x[d];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, ss, sycl::plus<float>()) / (float) D + eps);
        for (int d = tid; d < D; d += WG) o[d] = x[d] * inv * w[d];
    });
}

void k_q4_hc_silu_split(sycl::queue & q, const float * lo_inj, float * lo, float * inj, int ntok, int lr, int hc, bool merged, bool has_inj) {
    const int tot = ntok * (lr + (has_inj ? hc : 0));
    const size_t groups = ((size_t) tot + WG - 1) / WG;
    const float inv_hc = 1.0f / (float) hc;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
        const int idx = (int) it.get_global_linear_id();
        if (idx >= tot) return;
        if (merged && has_inj) {
            const int stride = lr + hc;
            const int t = idx / stride, j = idx % stride;
            const float v = lo_inj[(size_t) t * stride + j] * inv_hc;
            if (j < lr) lo[(size_t) t * lr + j] = siluf(v);
            else inj[(size_t) t * hc + (j - lr)] = v;
        } else {
            const int stride = lr + (has_inj ? hc : 0);
            const int t = idx / stride, j = idx % stride;
            if (j < lr) {
                const float v = lo[(size_t) t * lr + j] * inv_hc;
                lo[(size_t) t * lr + j] = siluf(v);
            } else if (has_inj) {
                inj[(size_t) t * hc + (j - lr)] *= inv_hc;
            }
        }
    });
}

void k_q4_hc_mix(sycl::queue & q, const float * xn, const float * gate, float * cur, int ntok, int hc, int D) {
    const int hc_dim = hc * D;
    const float inv_hc = 1.0f / (float) hc;
    const size_t tot = (size_t) ntok * D;
    const size_t groups = (tot + WG - 1) / WG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_linear_id();
        if (idx >= tot) return;
        const int t = (int) (idx / D), d = (int) (idx % D);
        const float * x = xn + (size_t) t * hc_dim;
        const float * g = gate + (size_t) t * hc_dim;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) acc += x[c * D + d] * sigmoidf(g[c * D + d]);
        cur[(size_t) t * D + d] = acc * inv_hc;
    });
}

void k_q4_hc_combine(sycl::queue & q, float * res_hc, const float * block_out, const float * inj, int ntok, int hc, int D) {
    const int hc_dim = hc * D;
    const size_t tot = (size_t) ntok * hc_dim;
    const size_t groups = (tot + WG - 1) / WG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_linear_id();
        if (idx >= tot) return;
        const int t = (int) (idx / hc_dim);
        const int rem = (int) (idx % hc_dim);
        const int c = rem / D, d = rem % D;
        const float w = 2.0f * sigmoidf(inj[(size_t) t * hc + c]);
        res_hc[idx] += w * block_out[(size_t) t * D + d];
    });
}

// ---- PLE GPU kernels
void k_q4_ple_gate_norm(sycl::queue & q, const float * key, const float * res_hc, const float * val,
                        const float * w_nk, const float * w_nq, const float * w_nc,
                        float * gated, float * normed, int ntok, int hc, int D, float eps) {
    const int hc_dim = hc * D;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) D);
    q.parallel_for(sycl::nd_range<1>((size_t) ntok * hc * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const int g = (int) it.get_group(0);
        const int t = g / hc, c = g % hc;
        const int tid = (int) it.get_local_id(0);
        const float * kp = key + (size_t) t * hc_dim + (size_t) c * D;
        const float * qp = res_hc + (size_t) t * hc_dim + (size_t) c * D;
        const float * vp = val + (size_t) t * D;
        const float * nk = w_nk + (size_t) c * D;
        const float * nq = w_nq + (size_t) c * D;
        const float * nc = w_nc + (size_t) c * D;
        float * gp = gated + (size_t) t * hc_dim + (size_t) c * D;
        float * np = normed + (size_t) t * hc_dim + (size_t) c * D;

        float sk = 0.0f, sq = 0.0f;
        for (int d = tid; d < D; d += WG) {
            sk += kp[d] * kp[d];
            sq += qp[d] * qp[d];
        }
        const float inv_k = sycl::rsqrt(sycl::reduce_over_group(grp, sk, sycl::plus<float>()) / (float) D + eps);
        const float inv_q = sycl::rsqrt(sycl::reduce_over_group(grp, sq, sycl::plus<float>()) / (float) D + eps);

        float dot = 0.0f;
        for (int d = tid; d < D; d += WG) {
            dot += (kp[d] * inv_k * nk[d]) * (qp[d] * inv_q * nq[d]);
        }
        const float s = sycl::reduce_over_group(grp, dot, sycl::plus<float>()) * inv_sqrt_d;
        const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
        const float gate = sigmoidf(sgn * sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f)));

        float sg = 0.0f;
        for (int d = tid; d < D; d += WG) {
            const float gv = vp[d] * gate;
            gp[d] = gv;
            sg += gv * gv;
        }
        const float inv_g = sycl::rsqrt(sycl::reduce_over_group(grp, sg, sycl::plus<float>()) / (float) D + eps);
        for (int d = tid; d < D; d += WG) {
            np[d] = gp[d] * inv_g * nc[d];
        }
    });
}

void k_q4_ple_conv_add(sycl::queue & q, const float * normed, const float * gated, const float * w_conv,
                       float * hist, float * res_hc, int ntok, int hc_dim, int kern, int dil) {
    const int H = (kern - 1) * dil;  // 9
    const size_t groups = ((size_t) hc_dim + WG - 1) / WG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
        const int ch = (int) it.get_global_linear_id();
        if (ch >= hc_dim) return;
        float w[4];
        for (int k = 0; k < kern; ++k) w[k] = w_conv[(size_t) ch * kern + k];
        float hbuf[12];
        for (int i = 0; i < H; ++i) hbuf[i] = hist[(size_t) i * hc_dim + ch];

        for (int t = 0; t < ntok; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int idx = t + k * dil;
                const float xv = idx < H ? hbuf[idx] : normed[(size_t) (idx - H) * hc_dim + ch];
                acc += w[k] * xv;
            }
            const size_t off = (size_t) t * hc_dim + ch;
            res_hc[off] += gated[off] + siluf(acc);
        }
        for (int i = 0; i < H; ++i) {
            const int idx = ntok + i;
            hist[(size_t) i * hc_dim + ch] = idx < H ? hbuf[idx] : normed[(size_t) (idx - H) * hc_dim + ch];
        }
    });
}

// ---- GDN kernels
void k_q4_gdn_conv_silu(sycl::queue & q, const float * qkvz, size_t qkvz_stride, const float * w_conv,
                        float * hist, float * out, int ntok, int conv_dim, int kern) {
    const int H = kern - 1;  // 3
    const size_t groups = ((size_t) conv_dim + WG - 1) / WG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
        const int ch = (int) it.get_global_linear_id();
        if (ch >= conv_dim) return;
        float w[4];
        for (int k = 0; k < kern; ++k) w[k] = w_conv[(size_t) ch * kern + k];
        float hbuf[4];
        for (int i = 0; i < H; ++i) hbuf[i] = hist[(size_t) i * conv_dim + ch];

        for (int t = 0; t < ntok; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int idx = t + k;
                const float xv = idx < H ? hbuf[idx] : qkvz[(size_t) (idx - H) * qkvz_stride + ch];
                acc += w[k] * xv;
            }
            out[(size_t) t * conv_dim + ch] = siluf(acc);
        }
        for (int i = 0; i < H; ++i) {
            const int idx = ntok + i;
            hist[(size_t) i * conv_dim + ch] = idx < H ? hbuf[idx] : qkvz[(size_t) (idx - H) * qkvz_stride + ch];
        }
    });
}

void k_q4_gdn_l2norm_prep(sycl::queue & q, float * qkv_conv, const float * ba, const float * dt_bias, const float * ssm_a,
                          float * beta_g, int ntok, int conv_dim, int H_k, int H_v, int S, float eps) {
    // 1. L2-normalize Q and K heads in-place (each WG = 1 head of 128 floats, WG = 128)
    const int n_qk = 2 * H_k;
    q.parallel_for(sycl::nd_range<1>((size_t) ntok * n_qk * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const int g = (int) it.get_group(0);
        const int t = g / n_qk, h = g % n_qk;
        const int d = (int) it.get_local_id(0);
        float * p = qkv_conv + (size_t) t * conv_dim + (size_t) h * S;
        const float v = p[d];
        const float ss = sycl::reduce_over_group(grp, v * v, sycl::plus<float>());
        p[d] = v * sycl::rsqrt(ss + eps);
    });
    // 2. Compute beta = sigmoid(beta_raw) and g = softplus(alpha_raw + dt_bias) * ssm_a
    const size_t tot = (size_t) ntok * H_v;
    const size_t groups = (tot + 63) / 64;
    q.parallel_for(sycl::nd_range<1>(groups * 64, 64), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_linear_id();
        if (idx >= tot) return;
        const int t = (int) (idx / H_v), hv = (int) (idx % H_v);
        const float b_raw = ba[(size_t) t * (2 * H_v) + hv];
        const float a_raw = ba[(size_t) t * (2 * H_v) + H_v + hv];
        beta_g[(size_t) t * (2 * H_v) + hv] = sigmoidf(b_raw);
        beta_g[(size_t) t * (2 * H_v) + H_v + hv] = softplusf(a_raw + dt_bias[hv]) * ssm_a[hv];
    });
}

// Register-resident FP32 GDN recurrence: 32 WGs x 256 threads (16 sub-groups x 16 lanes).
// Each thread holds 8 rows x 8 cols = 64 floats of M[j][i] = S[i][j] in registers across the entire chunk!
// Zero work-group barriers inside the token loop; cyclic head mapping ik = iq = hv % H_k.
void k_q4_gdn_recur(sycl::queue & q, const float * qkv_conv, const float * beta_g, float * state,
                    float * out, int ntok, int conv_dim, int H_k, int H_v, int S) {
    const int k_off = H_k * S;
    const int v_off = 2 * H_k * S;
    const int val_dim = H_v * S;
    const float q_scale = 1.0f / std::sqrt((float) S);
    q.parallel_for(sycl::nd_range<1>((size_t) H_v * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int hv = (int) it.get_group(0);
        const int hk = hv % H_k;  // CRITICAL: cyclic modulo mapping matching llama.cpp ops.cpp!
        const int sgid = (int) sg.get_group_id()[0];  // 0..15 -> 8 rows j = sgid*8 + r
        const int lane = (int) sg.get_local_id()[0];  // 0..15 -> 8 cols i = lane*8 + c
        const int j0 = sgid * 8;
        const int i0 = lane * 8;

        float * st = state + (size_t) hv * S * S;
        float M[8][8];
        for (int r = 0; r < 8; ++r) {
            const float * sr = st + (size_t) (j0 + r) * S + i0;
            for (int c = 0; c < 8; ++c) M[r][c] = sr[c];
        }

        for (int t = 0; t < ntok; ++t) {
            const float * base = qkv_conv + (size_t) t * conv_dim;
            const float * qp = base + (size_t) hk * S + i0;
            const float * kp = base + k_off + (size_t) hk * S + i0;
            const float * vp = base + v_off + (size_t) hv * S + j0;
            const float beta_t = beta_g[(size_t) t * (2 * H_v) + hv];
            const float exp_g = sycl::exp(beta_g[(size_t) t * (2 * H_v) + H_v + hv]);

            float kv[8], qv[8];
            for (int c = 0; c < 8; ++c) {
                kv[c] = kp[c];
                qv[c] = qp[c];
            }

            float * op = out + (size_t) t * val_dim + (size_t) hv * S + j0;
            for (int r = 0; r < 8; ++r) {
                float dk = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    M[r][c] *= exp_g;
                    dk += M[r][c] * kv[c];
                }
                const float dot_k = sycl::reduce_over_group(sg, dk, sycl::plus<float>());
                const float delta = (vp[r] - dot_k) * beta_t;
                float dq = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    M[r][c] += delta * kv[c];
                    dq += M[r][c] * qv[c];
                }
                const float dot_q = sycl::reduce_over_group(sg, dq, sycl::plus<float>());
                if (lane == 0) op[r] = dot_q * q_scale;
            }
        }

        for (int r = 0; r < 8; ++r) {
            float * sr = st + (size_t) (j0 + r) * S + i0;
            for (int c = 0; c < 8; ++c) sr[c] = M[r][c];
        }
    });
}

// Fused 1-token GDN conv1d + SiLU + Q/K L2-norm (replaces conv_silu + l2norm_prep = saves 2 launches/layer!)
void k_q4_gdn_conv_silu_l2norm_1tok(sycl::queue & q, const float * qkvz, const float * w_conv,
                                    float * hist, float * out, int conv_dim, int kern, int H_k, int S, float eps) {
    const int n_heads = conv_dim / S;  // 64 heads of 128
    const int n_qk = 2 * H_k;
    q.parallel_for(sycl::nd_range<1>((size_t) n_heads * S, S), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const int h = (int) it.get_group(0);
        const int d = (int) it.get_local_id(0);
        const int ch = h * S + d;
        const float * wp = w_conv + (size_t) ch * kern;
        const float h0 = hist[ch];
        const float h1 = hist[(size_t) conv_dim + ch];
        const float h2 = hist[(size_t) 2 * conv_dim + ch];
        const float x0 = qkvz[ch];
        float v = siluf(wp[0] * h0 + wp[1] * h1 + wp[2] * h2 + wp[3] * x0);
        hist[ch] = h1;
        hist[(size_t) conv_dim + ch] = h2;
        hist[(size_t) 2 * conv_dim + ch] = x0;
        if (h < n_qk) {
            const float ss = sycl::reduce_over_group(grp, v * v, sycl::plus<float>());
            v *= sycl::rsqrt(ss + eps);
        }
        out[ch] = v;
    });
}

// Fused 1-token GDN recurrence + beta/g prep + RMSNorm + sigmoid(z) gate with 128-bit float4 state I/O!
void k_q4_gdn_recur_norm_gate_1tok(sycl::queue & q, const float * qkv_conv, const float * qkvz, size_t z_off,
                                   const float * ba, const float * dt_bias, const float * ssm_a, const float * ssm_norm,
                                   float * state, float * out, int H_k, int H_v, int S, float eps) {
    const int k_off = H_k * S;
    const int v_off = 2 * H_k * S;
    const float q_scale = 1.0f / std::sqrt((float) S);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sout(128, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) H_v * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int hv = (int) it.get_group(0);
            const int hk = hv % H_k;
            const int tid = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_id()[0];
            const int lane = (int) sg.get_local_id()[0];
            const int j0 = sgid * 8;
            const int i0 = lane * 8;

            const float beta_t = sigmoidf(ba[hv]);
            const float exp_g = sycl::exp(softplusf(ba[H_v + hv] + dt_bias[hv]) * ssm_a[hv]);
            const float * qp = qkv_conv + (size_t) hk * S + i0;
            const float * kp = qkv_conv + k_off + (size_t) hk * S + i0;
            const float * vp = qkv_conv + v_off + (size_t) hv * S + j0;
            const sycl::float4 k0 = *(const sycl::float4 *) kp, k1 = *(const sycl::float4 *) (kp + 4);
            const sycl::float4 q0 = *(const sycl::float4 *) qp, q1 = *(const sycl::float4 *) (qp + 4);

            float * st = state + (size_t) hv * S * S;
            for (int r = 0; r < 8; ++r) {
                float * sr = st + (size_t) (j0 + r) * S + i0;
                sycl::float4 m0 = *(const sycl::float4 *) sr * exp_g;
                sycl::float4 m1 = *(const sycl::float4 *) (sr + 4) * exp_g;
                const float dk = m0[0] * k0[0] + m0[1] * k0[1] + m0[2] * k0[2] + m0[3] * k0[3] +
                                 m1[0] * k1[0] + m1[1] * k1[1] + m1[2] * k1[2] + m1[3] * k1[3];
                const float dot_k = sycl::reduce_over_group(sg, dk, sycl::plus<float>());
                const float delta = (vp[r] - dot_k) * beta_t;
                m0 += delta * k0;
                m1 += delta * k1;
                *(sycl::float4 *) sr = m0;
                *(sycl::float4 *) (sr + 4) = m1;
                const float dq = m0[0] * q0[0] + m0[1] * q0[1] + m0[2] * q0[2] + m0[3] * q0[3] +
                                 m1[0] * q1[0] + m1[1] * q1[1] + m1[2] * q1[2] + m1[3] * q1[3];
                const float dot_q = sycl::reduce_over_group(sg, dq, sycl::plus<float>());
                if (lane == 0) sout[j0 + r] = dot_q * q_scale;
            }
            sycl::group_barrier(grp);
            const float v = tid < S ? sout[tid] : 0.0f;
            const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, v * v, sycl::plus<float>()) / (float) S + eps);
            if (tid < S) {
                const float zv = qkvz[z_off + (size_t) hv * S + tid];
                out[(size_t) hv * S + tid] = (v * inv * ssm_norm[tid]) * sigmoidf(zv);
            }
        });
    });
}

void k_q4_gdn_norm_gate(sycl::queue & q, float * gdn_out, const float * qkvz, size_t qkvz_stride, size_t z_off,
                        const float * ssm_norm, int ntok, int H_v, int S, float eps) {
    const int val_dim = H_v * S;
    q.parallel_for(sycl::nd_range<1>((size_t) ntok * H_v * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const int g = (int) it.get_group(0);
        const int t = g / H_v, hv = g % H_v;
        const int d = (int) it.get_local_id(0);
        float * op = gdn_out + (size_t) t * val_dim + (size_t) hv * S;
        const float * zp = qkvz + (size_t) t * qkvz_stride + z_off + (size_t) hv * S;
        const float v = op[d];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, v * v, sycl::plus<float>()) / (float) S + eps);
        // Qwen4 GDN output gate uses sigmoid(z), NOT silu(z)!
        op[d] = (v * inv * ssm_norm[d]) * sigmoidf(zp[d]);
    });
}

// ---- NeoX IMRoPE helper (1D text: pairs (i, i + rope_dim/2), dims >= rope_dim unchanged)
inline void apply_neox_rope_in_slm(float * buf, int d, int rope_dim, int pos, float log_base) {
    const int half = rope_dim / 2;
    if (d < half) {
        const float freq = sycl::exp(-2.0f * (float) d / (float) rope_dim * log_base);
        const float ang = (float) pos * freq;
        const float cs = sycl::cos(ang), sn = sycl::sin(ang);
        const float x0 = buf[d], x1 = buf[d + half];
        buf[d] = x0 * cs - x1 * sn;
        buf[d + half] = x0 * sn + x1 * cs;
    }
}

// ---- QSA Indexer Pool + Tail update
void k_q4_idx_pool(sycl::queue & q, const float * k_raw, const float * w_knorm,
                   float * raw_tail, sycl::half * k_pool, int ntok, int pos0,
                   int idx_dim, int kpool, int rope_dim, float rope_base, float eps) {
    const int b_first = pos0 / kpool;
    const int b_end = (pos0 + ntok) / kpool;
    const int n_new = b_end - b_first;
    const float log_base = std::log(rope_base);
    if (n_new > 0) {
        q.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> sm(idx_dim, cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t) n_new * idx_dim, idx_dim), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const auto grp = it.get_group();
                const int b = b_first + (int) it.get_group(0);
                const int d = (int) it.get_local_id(0);
                float sum = 0.0f;
                for (int m = 0; m < kpool; ++m) {
                    const int p = b * kpool + m;
                    sum += (p < pos0) ? raw_tail[(size_t) m * idx_dim + d] : k_raw[(size_t) (p - pos0) * idx_dim + d];
                }
                const float mean_v = sum / (float) kpool;
                const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, mean_v * mean_v, sycl::plus<float>()) / (float) idx_dim + eps);
                sm[d] = mean_v * inv * w_knorm[d];
                sycl::group_barrier(grp);
                apply_neox_rope_in_slm(&sm[0], d, rope_dim, b * kpool, log_base);
                sycl::group_barrier(grp);
                k_pool[(size_t) b * idx_dim + d] = (sycl::half) sm[d];
            });
        });
    }
    const int tail_len = (pos0 + ntok) % kpool;
    if (tail_len > 0) {
        const int tail_start = b_end * kpool;
        q.parallel_for(sycl::nd_range<1>((size_t) tail_len * idx_dim, idx_dim), [=](sycl::nd_item<1> it) {
            const int m = (int) it.get_group(0);
            const int d = (int) it.get_local_id(0);
            const int p = tail_start + m;
            if (p >= pos0) raw_tail[(size_t) m * idx_dim + d] = k_raw[(size_t) (p - pos0) * idx_dim + d];
        });
    }
}

void k_q4_idx_q_norm_rope(sycl::queue & q, float * idx_q, const float * w_qnorm, int ntok, int pos0,
                          int n_idx_h, int idx_dim, int rope_dim, float rope_base, float eps) {
    const float log_base = std::log(rope_base);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sm(idx_dim, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * n_idx_h * idx_dim, idx_dim), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int g = (int) it.get_group(0);
            const int t = g / n_idx_h, h = g % n_idx_h;
            const int d = (int) it.get_local_id(0);
            float * p = idx_q + (size_t) (t * n_idx_h + h) * idx_dim;
            const float v = p[d];
            const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, v * v, sycl::plus<float>()) / (float) idx_dim + eps);
            sm[d] = v * inv * w_qnorm[d];
            sycl::group_barrier(grp);
            apply_neox_rope_in_slm(&sm[0], d, rope_dim, pos0 + t, log_base);
            sycl::group_barrier(grp);
            p[d] = sm[d];
        });
    });
}

// Score all visible pools b < (pos0 + t + 1) / kpool using register-cached q_idx + 128-bit half8 loads (4 pools/SG!)
void k_q4_idx_score(sycl::queue & q, const float * idx_q, const sycl::half * k_pool, float * scores,
                    int ntok, int pos0, int max_pool, int n_idx_h, int idx_dim, int kpool) {
    const float scale = 1.0f / std::sqrt((float) idx_dim);
    constexpr int PPS = 4;
    const int n_vis_max = std::min(max_pool, (pos0 + ntok) / kpool);
    if (n_vis_max <= 0) return;
    const int n_sg_p = (n_vis_max + PPS - 1) / PPS;
    const int n_wg_p = (n_sg_p + RPG - 1) / RPG;
    q.parallel_for(sycl::nd_range<2>({(size_t) ntok, (size_t) n_wg_p * WG}, {1, WG}),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int t = (int) it.get_group(0);
        const int b0 = (int) (it.get_group(1) * RPG + sg.get_group_id()[0]) * PPS;
        const int lane = (int) sg.get_local_id()[0];
        const int n_vis = (pos0 + t + 1) / kpool;
        if (b0 >= n_vis) return;

        const float * qbase = idx_q + (size_t) t * n_idx_h * idx_dim + lane * 8;
        float qreg[4][8];
        for (int h = 0; h < 4; ++h) {
            const sycl::float4 a0 = *(const sycl::float4 *) (qbase + (size_t) h * idx_dim);
            const sycl::float4 a1 = *(const sycl::float4 *) (qbase + (size_t) h * idx_dim + 4);
            for (int e = 0; e < 4; ++e) {
                qreg[h][e] = a0[e];
                qreg[h][4 + e] = a1[e];
            }
        }

        const int nb = sycl::min(PPS, n_vis - b0);
        for (int p = 0; p < nb; ++p) {
            const int b = b0 + p;
            const sycl::vec<sycl::half, 8> kh = *(const sycl::vec<sycl::half, 8> *) (k_pool + (size_t) b * idx_dim + lane * 8);
            float kv[8];
            for (int e = 0; e < 8; ++e) kv[e] = (float) kh[e];
            float tot = 0.0f;
            for (int h = 0; h < 4; ++h) {
                float acc = 0.0f;
                for (int e = 0; e < 8; ++e) acc += qreg[h][e] * kv[e];
                const float dot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (dot > 0.0f) tot += dot;
            }
            if (lane == 0) scores[(size_t) t * max_pool + b] = tot * scale;
        }
    });
}

// Exact O(N) 3-pass 10-bit MSB radix select for Top-K pools (K = 512) per token t where n_vis > K.
// Since every visible score is >= 0.0f, its IEEE-754 uint32 bit pattern (sign bit 31 == 0) has 31 active bits:
// Pass 0: bits 30..20 (11 bits -> 2048 buckets, 8 KB SLM; 4-8x lower SLM atomic contention!)
// Pass 1: bits 19..10 (10 bits -> 1024 buckets)
// Pass 2: bits  9.. 0 (10 bits -> 1024 buckets)
void k_q4_idx_topk(sycl::queue & q, const float * scores, int32_t * top_pools,
                   int ntok, int pos0, int max_pool, int kpool, int top_k_pools) {
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> hist(2048, cgh);
        sycl::local_accessor<uint32_t, 1> shared_u(4, cgh);  // [0]=prefix, [1]=rem, [2]=out_cnt, [3]=eq_left
        cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const int n_vis = (pos0 + t + 1) / kpool;
            if (n_vis <= top_k_pools) return;  // dense path handles this token!

            const float * sc = scores + (size_t) t * max_pool;
            int32_t * dst = top_pools + (size_t) t * top_k_pools;

            if (tid == 0) {
                shared_u[0] = 0u;
                shared_u[1] = (uint32_t) top_k_pools;
                shared_u[2] = 0u;
                shared_u[3] = 0u;
            }
            sycl::group_barrier(grp);

            uint32_t prefix = 0u;
            uint32_t rem = (uint32_t) top_k_pools;
            const int shifts[3] = {20, 10, 0};
            const uint32_t nbk[3] = {2048u, 1024u, 1024u};
            const uint32_t masks[3] = {0u, 0xFFF00000u, 0xFFFFFC00u};
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = shifts[pass];
                const uint32_t nb = nbk[pass];
                const uint32_t mask = masks[pass];
                const uint32_t bmask = nb - 1u;
                for (uint32_t i = (uint32_t) tid; i < nb; i += WG) hist[i] = 0u;
                sycl::group_barrier(grp);

                for (int b = tid; b < n_vis; b += WG) {
                    const float fv = sc[b];
                    const uint32_t u = fv > 0.0f ? sycl::bit_cast<uint32_t>(fv) : 0u;
                    if ((u & mask) == prefix) {
                        const uint32_t bucket = (u >> shift) & bmask;
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(hist[bucket])
                            .fetch_add(1u);
                    }
                }
                sycl::group_barrier(grp);

                if (tid == 0) {
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (int bk = (int) nb - 1; bk >= 0; --bk) {
                        const uint32_t c = hist[bk];
                        if (acc + c >= rem) {
                            chosen = (uint32_t) bk;
                            rem -= acc;
                            break;
                        }
                        acc += c;
                    }
                    prefix |= (chosen << shift);
                    shared_u[0] = prefix;
                    shared_u[1] = rem;
                }
                sycl::group_barrier(grp);
                prefix = shared_u[0];
                rem = shared_u[1];
            }

            // Collect strictly greater than `prefix` first, then `eq_left` entries equal to `prefix`.
            // Step A: count strictly greater
            uint32_t my_gt = 0u;
            for (int b = tid; b < n_vis; b += WG) {
                const float fv = sc[b];
                const uint32_t u = fv > 0.0f ? sycl::bit_cast<uint32_t>(fv) : 0u;
                if (u > prefix) ++my_gt;
            }
            const uint32_t tot_gt = sycl::reduce_over_group(grp, my_gt, sycl::plus<uint32_t>());
            if (tid == 0) {
                shared_u[2] = 0u;
                shared_u[3] = (uint32_t) top_k_pools > tot_gt ? ((uint32_t) top_k_pools - tot_gt) : 0u;
            }
            sycl::group_barrier(grp);

            for (int b = tid; b < n_vis; b += WG) {
                const float fv = sc[b];
                const uint32_t u = fv > 0.0f ? sycl::bit_cast<uint32_t>(fv) : 0u;
                if (u > prefix) {
                    const uint32_t pos_out = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                              sycl::access::address_space::local_space>(shared_u[2])
                                                 .fetch_add(1u);
                    if (pos_out < (uint32_t) top_k_pools) dst[pos_out] = b;
                }
            }
            sycl::group_barrier(grp);
            for (int b = tid; b < n_vis; b += WG) {
                const float fv = sc[b];
                const uint32_t u = fv > 0.0f ? sycl::bit_cast<uint32_t>(fv) : 0u;
                if (u == prefix) {
                    const uint32_t pos_out = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                              sycl::access::address_space::local_space>(shared_u[2])
                                                 .fetch_add(1u);
                    if (pos_out < (uint32_t) top_k_pools) dst[pos_out] = b;
                }
            }
        });
    });
}

// ---- QSA Q/Gate split + Q/K RMSNorm + NeoX IMRoPE + head-major KV cache store (HD = 256!)
template <class G>
inline void kv_put_hd256(const G & grp, const sycl::sub_group & sg, int d, float x, bool kv16, bool kv4,
                         int8_t * q, sycl::half * sc, size_t row_off) {
    if (kv16) {
        ((sycl::half *) q)[row_off + d] = (sycl::half) x;
        return;
    }
    if (!kv4) {
        float amax = 0.0f;
        for (int b = 0; b < 8; ++b) {
            const float mb = sycl::reduce_over_group(grp, (d / 32 == b) ? sycl::fabs(x) : 0.0f, sycl::maximum<float>());
            if (d / 32 == b) amax = mb;
        }
        const sycl::half dh = (sycl::half) (amax / 127.0f);
        const float dq = (float) dh;
        q[row_off + d] = (int8_t) (dq > 0.0f ? sycl::clamp((int) sycl::rint(x / dq), -127, 127) : 0);
        if (d % 32 == 0) sc[(row_off + d) / 32] = dh;
        return;
    }
    float mx = 0.0f, mn = 0.0f;
    for (int b = 0; b < 8; ++b) {
        const bool mine = (d / 32 == b);
        const float hi = sycl::reduce_over_group(grp, mine ? x : -INFINITY, sycl::maximum<float>());
        const float lo = sycl::reduce_over_group(grp, mine ? x : INFINITY, sycl::minimum<float>());
        if (mine) {
            mx = hi;
            mn = lo;
        }
    }
    const float vmax = mx >= -mn ? mx : mn;
    const sycl::half dh = (sycl::half) (vmax / -8.0f);
    const float fd = (float) dh;
    const int qv = fd != 0.0f ? sycl::clamp((int) sycl::rint(x / fd) + 8, 0, 15) : 8;
    const int other = sycl::permute_group_by_xor(sg, qv, 1);
    if ((d & 1) == 0) ((uint8_t *) q)[(row_off + d) / 2] = (uint8_t) (qv | (other << 4));
    if (d % 32 == 0) sc[(row_off + d) / 32] = dh;
}

void k_q4_qsa_prep_kv(sycl::queue & q, const float * qg, const float * k_in, const float * v_in,
                      const float * w_qnorm, const float * w_knorm, float * q_out, float * gate_out,
                      int8_t * k_q, sycl::half * k_s, int8_t * v_q, sycl::half * v_s,
                      int ntok, int pos0, int n_ctx, int n_head, int n_head_kv, int hd,
                      int rope_dim, float rope_base, float eps, bool kv16, bool kv4) {
    const float log_base = std::log(rope_base);
    // 1. De-interleave Q+Gate, RMSNorm Q, NeoX RoPE Q (1 WG = 1 token x 1 Q head, WG = hd = 256)
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sm(hd, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * n_head * hd, hd), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int g = (int) it.get_group(0);
            const int t = g / n_head, h = g % n_head;
            const int d = (int) it.get_local_id(0);
            const float * src = qg + (size_t) t * n_head * 2 * hd + (size_t) h * 2 * hd;
            const float qv = src[d];
            gate_out[(size_t) (t * n_head + h) * hd + d] = src[hd + d];
            const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, qv * qv, sycl::plus<float>()) / (float) hd + eps);
            sm[d] = qv * inv * w_qnorm[d];
            sycl::group_barrier(grp);
            apply_neox_rope_in_slm(&sm[0], d, rope_dim, pos0 + t, log_base);
            sycl::group_barrier(grp);
            q_out[(size_t) (t * n_head + h) * hd + d] = sm[d];
        });
    });
    // 2. RMSNorm K + NeoX RoPE K + store K and V into head-major KV cache [n_head_kv][n_ctx][hd]
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sm(hd, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * n_head_kv * hd, hd), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            const int t = g / n_head_kv, hk = g % n_head_kv;
            const int d = (int) it.get_local_id(0);
            const float kv = k_in[(size_t) (t * n_head_kv + hk) * hd + d];
            const float vv = v_in[(size_t) (t * n_head_kv + hk) * hd + d];
            const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, kv * kv, sycl::plus<float>()) / (float) hd + eps);
            sm[d] = kv * inv * w_knorm[d];
            sycl::group_barrier(grp);
            apply_neox_rope_in_slm(&sm[0], d, rope_dim, pos0 + t, log_base);
            sycl::group_barrier(grp);
            const size_t row_off = ((size_t) hk * n_ctx + (size_t) (pos0 + t)) * hd;
            kv_put_hd256(grp, sg, d, sm[d], kv16, kv4, k_q, k_s, row_off);
            kv_put_hd256(grp, sg, d, vv, kv16, kv4, v_q, v_s, row_off);
        });
    });
}

// Helper: load 16 consecutive KV values starting at (row_off + c0) into fp16 (c0 is multiple of 16)
inline void kv_load16_h(const int8_t * q, const sycl::half * sc, size_t row_off, int c0, bool kv16, bool kv4, sycl::half * dst) {
    if (kv16) {
        const sycl::half * p = (const sycl::half *) q + row_off + c0;
        for (int e = 0; e < 16; ++e) dst[e] = p[e];
    } else if (!kv4) {
        const float d = (float) sc[(row_off + c0) / 32];
        const int8_t * p = q + row_off + c0;
        for (int e = 0; e < 16; ++e) dst[e] = (sycl::half) ((float) p[e] * d);
    } else {
        const float d = (float) sc[(row_off + c0) / 32];
        const uint8_t * p = (const uint8_t *) q + (row_off + c0) / 2;
        for (int e = 0; e < 8; ++e) {
            const uint8_t b = p[e];
            dst[2 * e] = (sycl::half) ((float) ((int) (b & 15) - 8) * d);
            dst[2 * e + 1] = (sycl::half) ((float) ((int) (b >> 4) - 8) * d);
        }
    }
}

// ---- Sparse/Dense GQA Attention + fused * sigmoid(gate)
// Prefill (ntok > 1): 1 WG = (1 token, 1 KV head = 8 Q heads), WG = 128 (8 sub-groups = 8 Q heads).
// Cooperatively loads KT = 16 keys of K & V into 16 KB SLM once per KV head -> 8x DRAM bandwidth reduction!
void k_q4_qsa_attn_prefill(sycl::queue & q, const float * Q, const float * gate,
                           const int8_t * k_q, const sycl::half * k_s, const int8_t * v_q, const sycl::half * v_s,
                           const int32_t * top_pools, float * out,
                           int ntok, int pos0, int n_ctx, int n_head, int n_head_kv, int hd,
                           int kpool, int top_k_pools, bool kv16, bool kv4) {
    const int ratio = n_head / n_head_kv;  // 8
    const float kq_scale = 1.0f / std::sqrt((float) hd);
    constexpr int KT = 16;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sK(KT * 256, cgh);
        sycl::local_accessor<sycl::half, 1> sV(KT * 256, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * n_head_kv * (ratio * SG), ratio * SG),
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            const int t = g / n_head_kv, hk = g % n_head_kv;
            const int h_loc = (int) sg.get_group_id()[0];  // 0..7
            const int lane = (int) sg.get_local_id()[0];   // 0..15 -> 16 dims [lane*16 .. lane*16+15]
            const int tid = (int) it.get_local_id(0);      // 0..127
            const int hq = hk * ratio + h_loc;
            const int p = pos0 + t;
            const int n_vis_pool = (p + 1) / kpool;
            const bool sparse = n_vis_pool > top_k_pools;
            const int n_tail = (p + 1) - n_vis_pool * kpool;
            const int n_keys = sparse ? (top_k_pools * kpool + n_tail) : (p + 1);
            const int32_t * pools = top_pools + (size_t) t * top_k_pools;

            const float * qp = Q + (size_t) (t * n_head + hq) * hd + lane * 16;
            float q_reg[16], o_reg[16];
            for (int e = 0; e < 16; ++e) {
                q_reg[e] = qp[e] * kq_scale;
                o_reg[e] = 0.0f;
            }
            float m = -INFINITY, l = 0.0f;

            for (int k0 = 0; k0 < n_keys; k0 += KT) {
                const int nb = sycl::min(KT, n_keys - k0);
                // 128 threads cooperatively load nb keys x 256 dims (2 chunks of 16 elems per thread across 16 keys)
                for (int item = tid; item < nb * 16; item += ratio * SG) {
                    const int j = item / 16, seg = item % 16;
                    const int idx = k0 + j;
                    int key_pos;
                    if (!sparse) key_pos = idx;
                    else if (idx < top_k_pools * kpool) key_pos = pools[idx / kpool] * kpool + (idx % kpool);
                    else key_pos = n_vis_pool * kpool + (idx - top_k_pools * kpool);
                    const size_t row_off = ((size_t) hk * n_ctx + (size_t) key_pos) * hd;
                    kv_load16_h(k_q, k_s, row_off, seg * 16, kv16, kv4, &sK[j * 256 + seg * 16]);
                    kv_load16_h(v_q, v_s, row_off, seg * 16, kv16, kv4, &sV[j * 256 + seg * 16]);
                }
                sycl::group_barrier(grp);

                for (int j = 0; j < nb; ++j) {
                    const sycl::half * kp = &sK[j * 256 + lane * 16];
                    float dot = 0.0f;
                    for (int e = 0; e < 16; ++e) dot += q_reg[e] * (float) kp[e];
                    const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    const float m_new = sycl::fmax(m, score);
                    const float alpha = m == -INFINITY ? 0.0f : sycl::exp(m - m_new);
                    const float pv = sycl::exp(score - m_new);
                    l = l * alpha + pv;
                    m = m_new;
                    const sycl::half * vp = &sV[j * 256 + lane * 16];
                    for (int e = 0; e < 16; ++e) o_reg[e] = o_reg[e] * alpha + pv * (float) vp[e];
                }
                sycl::group_barrier(grp);
            }

            const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
            const float * gp = gate + (size_t) (t * n_head + hq) * hd + lane * 16;
            float * op = out + (size_t) (t * n_head + hq) * hd + lane * 16;
            for (int e = 0; e < 16; ++e) op[e] = (o_reg[e] * inv_l) * sigmoidf(gp[e]);
        });
    });
}

// Decode (ntok == 1): split-K across 16 splits per KV head -> 32 WGs across 20 Xe-cores, then fuse combine + *sigmoid(gate).
void k_q4_qsa_attn_decode(sycl::queue & q, const float * Q, const float * gate,
                          const int8_t * k_q, const sycl::half * k_s, const int8_t * v_q, const sycl::half * v_s,
                          const int32_t * top_pools, float * pm, float * pl, float * po, float * out,
                          int pos, int n_ctx, int n_head, int n_head_kv, int hd,
                          int kpool, int top_k_pools, bool kv16, bool kv4) {
    const int ratio = n_head / n_head_kv;  // 8
    const float kq_scale = 1.0f / std::sqrt((float) hd);
    const int n_vis_pool = (pos + 1) / kpool;
    const bool sparse = n_vis_pool > top_k_pools;
    const int n_tail = (pos + 1) - n_vis_pool * kpool;
    const int n_keys = sparse ? (top_k_pools * kpool + n_tail) : (pos + 1);
    constexpr int NSPLIT = 16;
    constexpr int KT = 16;

    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sK(KT * 256, cgh);
        sycl::local_accessor<sycl::half, 1> sV(KT * 256, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) n_head_kv * NSPLIT * (ratio * SG), ratio * SG),
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            const int hk = g / NSPLIT, sp = g % NSPLIT;
            const int h_loc = (int) sg.get_group_id()[0];
            const int lane = (int) sg.get_local_id()[0];
            const int tid = (int) it.get_local_id(0);
            const int hq = hk * ratio + h_loc;

            const int chunk = (n_keys + NSPLIT - 1) / NSPLIT;
            const int k_lo = sp * chunk;
            const int k_hi = sycl::min(n_keys, k_lo + chunk);

            const float * qp = Q + (size_t) hq * hd + lane * 16;
            float q_reg[16], o_reg[16];
            for (int e = 0; e < 16; ++e) {
                q_reg[e] = qp[e] * kq_scale;
                o_reg[e] = 0.0f;
            }
            float m = -INFINITY, l = 0.0f;

            for (int k0 = k_lo; k0 < k_hi; k0 += KT) {
                const int nb = sycl::min(KT, k_hi - k0);
                for (int item = tid; item < nb * 16; item += ratio * SG) {
                    const int j = item / 16, seg = item % 16;
                    const int idx = k0 + j;
                    int key_pos;
                    if (!sparse) key_pos = idx;
                    else if (idx < top_k_pools * kpool) key_pos = top_pools[idx / kpool] * kpool + (idx % kpool);
                    else key_pos = n_vis_pool * kpool + (idx - top_k_pools * kpool);
                    const size_t row_off = ((size_t) hk * n_ctx + (size_t) key_pos) * hd;
                    kv_load16_h(k_q, k_s, row_off, seg * 16, kv16, kv4, &sK[j * 256 + seg * 16]);
                    kv_load16_h(v_q, v_s, row_off, seg * 16, kv16, kv4, &sV[j * 256 + seg * 16]);
                }
                sycl::group_barrier(grp);
                for (int j = 0; j < nb; ++j) {
                    const sycl::half * kp = &sK[j * 256 + lane * 16];
                    float dot = 0.0f;
                    for (int e = 0; e < 16; ++e) dot += q_reg[e] * (float) kp[e];
                    const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    const float m_new = sycl::fmax(m, score);
                    const float alpha = m == -INFINITY ? 0.0f : sycl::exp(m - m_new);
                    const float pv = sycl::exp(score - m_new);
                    l = l * alpha + pv;
                    m = m_new;
                    const sycl::half * vp = &sV[j * 256 + lane * 16];
                    for (int e = 0; e < 16; ++e) o_reg[e] = o_reg[e] * alpha + pv * (float) vp[e];
                }
                sycl::group_barrier(grp);
            }
            if (lane == 0) {
                pm[hq * NSPLIT + sp] = m;
                pl[hq * NSPLIT + sp] = l;
            }
            float * op = po + ((size_t) hq * NSPLIT + sp) * hd + lane * 16;
            for (int e = 0; e < 16; ++e) op[e] = o_reg[e];
        });
    });

    // Combine NSPLIT partials + fuse * sigmoid(gate)
    q.parallel_for(sycl::nd_range<1>((size_t) n_head * hd, hd), [=](sycl::nd_item<1> it) {
        const int hq = (int) it.get_group(0);
        const int d = (int) it.get_local_id(0);
        float m_max = -INFINITY;
        for (int sp = 0; sp < NSPLIT; ++sp) m_max = sycl::fmax(m_max, pm[hq * NSPLIT + sp]);
        float l_tot = 0.0f, o_tot = 0.0f;
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const float ms = pm[hq * NSPLIT + sp];
            if (ms == -INFINITY) continue;
            const float w = sycl::exp(ms - m_max);
            l_tot += pl[hq * NSPLIT + sp] * w;
            o_tot += po[((size_t) hq * NSPLIT + sp) * hd + d] * w;
        }
        const float val = l_tot > 0.0f ? (o_tot / l_tot) : 0.0f;
        out[(size_t) hq * hd + d] = val * sigmoidf(gate[(size_t) hq * hd + d]);
    });
}

// ---- MoE Routing (softmax BEFORE top-k, then normalize top-k weights) + Bucketing for k_q4_gxmm
void k_q4_route(sycl::queue & q, const float * router, int32_t * ids, float * wts, int ntok, int n_exp, int n_used) {
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sm(n_exp, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const float * r = router + (size_t) t * n_exp;
            float lv = tid < n_exp ? r[tid] : -INFINITY;
            const float mx = sycl::reduce_over_group(grp, lv, sycl::maximum<float>());
            const float ev = tid < n_exp ? sycl::exp(lv - mx) : 0.0f;
            const float sum = sycl::reduce_over_group(grp, ev, sycl::plus<float>());
            if (tid < n_exp) sm[tid] = ev / sum;
            sycl::group_barrier(grp);

            if (tid == 0) {
                int32_t * oi = ids + (size_t) t * n_used;
                float * ow = wts + (size_t) t * n_used;
                float wsum = 0.0f;
                for (int k = 0; k < n_used; ++k) {
                    float bv = -1.0f;
                    int bi = 0;
                    for (int e = 0; e < n_exp; ++e) {
                        if (sm[e] > bv) {
                            bv = sm[e];
                            bi = e;
                        }
                    }
                    oi[k] = bi;
                    ow[k] = bv;
                    wsum += bv;
                    sm[bi] = -2.0f;
                }
                const float inv = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
                for (int k = 0; k < n_used; ++k) ow[k] *= inv;
            }
        });
    });
}

void k_q4_moe_bucket(sycl::queue & q, const int32_t * ids, int n_pairs, int n_exp,
                     int32_t * cnt, int32_t * pairs, int32_t * tiles, int32_t * tile_off) {
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> off(n_exp, cgh);
        cgh.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int tid = (int) it.get_local_id(0);
            if (tid < n_exp) cnt[tid] = 0;
            sycl::group_barrier(grp);
            for (int i = tid; i < n_pairs; i += WG) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(cnt[ids[i]])
                    .fetch_add(1);
            }
            sycl::group_barrier(grp);
            if (tid == 0) {
                int p_off = 0, t_off = 0;
                for (int e = 0; e < n_exp; ++e) {
                    const int c = cnt[e];
                    off[e] = p_off;
                    tile_off[e] = t_off;
                    for (int j = 0; j < c; j += QGT) {
                        const int nb = sycl::min(QGT, c - j);
                        tiles[1 + 3 * t_off] = e;
                        tiles[2 + 3 * t_off] = p_off + j;
                        tiles[3 + 3 * t_off] = nb;
                        ++t_off;
                    }
                    p_off += c;
                    cnt[e] = 0;
                }
                tile_off[n_exp] = t_off;
                tiles[0] = t_off;
            }
            sycl::group_barrier(grp);
            for (int i = tid; i < n_pairs; i += WG) {
                const int e = ids[i];
                const int slot = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                  sycl::access::address_space::global_space>(cnt[e])
                                     .fetch_add(1);
                pairs[off[e] + slot] = i;
            }
        });
    });
}

void k_q4_swiglu_inplace(sycl::queue & q, float * gate, const float * up, size_t n) {
    const size_t groups = (n + WG - 1) / WG;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_linear_id();
        if (i < n) gate[i] = siluf(gate[i]) * up[i];
    });
}

// Fused shared expert gate_add + hc_combine (eliminates 40 launches/tok + d_block_out_ round-trip!)
void k_q4_shexp_gate_hc_combine(sycl::queue & q, const float * cur, const float * w_gate, const float * shexp,
                                const float * moe_out, const float * inj, float * res_hc, int ntok, int hc, int D) {
    q.parallel_for(sycl::nd_range<1>((size_t) ntok * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const int t = (int) it.get_group(0);
        const int tid = (int) it.get_local_id(0);
        const float * x = cur + (size_t) t * D;
        const float * s = shexp + (size_t) t * D;
        const float * m = moe_out + (size_t) t * D;
        const float * ij = inj + (size_t) t * hc;
        float * r = res_hc + (size_t) t * hc * D;
        float dot = 0.0f;
        for (int d = tid; d < D; d += WG) dot += x[d] * w_gate[d];
        const float g = sigmoidf(sycl::reduce_over_group(grp, dot, sycl::plus<float>()));
        float w[4];
        for (int c = 0; c < hc; ++c) w[c] = 2.0f * sigmoidf(ij[c]);
        for (int d = tid; d < D; d += WG) {
            const float bo = m[d] + g * s[d];
            for (int c = 0; c < hc; ++c) r[(size_t) c * D + d] += w[c] * bo;
        }
    });
}

// ---- GPU argmax & Philox-4x32-10 Gumbel-Max sampling
void k_q4_argmax(sycl::queue & q, const float * logits, int V, float * tmp_v, int32_t * tmp_i, int32_t * out) {
    constexpr int NB = 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NB * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            float bv = -INFINITY;
            int32_t bi = 1 << 30;
            for (int i = g * WG + t; i < V; i += NB * WG) {
                const float v = logits[i];
                if (v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (t == 0) {
                tmp_v[g] = bv;
                tmp_i[g] = bi;
            }
        });
    });
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int t = (int) it.get_local_id(0);
            float bv = t < NB ? tmp_v[t] : -INFINITY;
            int32_t bi = t < NB ? tmp_i[t] : (1 << 30);
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (t == 0) out[0] = bi;
        });
    });
}

inline uint32_t philox_u32(uint64_t seed, uint32_t idx) {
    uint32_t c0 = idx, c1 = 0u, c2 = 0u, c3 = 0u;
    uint32_t k0 = (uint32_t) seed, k1 = (uint32_t) (seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) 0xD2511F53u * c0;
        const uint64_t p1 = (uint64_t) 0xCD9E8D57u * c2;
        c0 = (uint32_t) (p1 >> 32) ^ c1 ^ k0;
        c1 = (uint32_t) p1;
        c2 = (uint32_t) (p0 >> 32) ^ c3 ^ k1;
        c3 = (uint32_t) p0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

inline float det_logf_q4(float x) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    int e = (int) ((bits >> 23) & 0xFFu) - 127;
    uint32_t mbits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = sycl::bit_cast<float>(mbits);
    if (mbits >= 0x3FB504F3u) {
        m *= 0.5f;
        e += 1;
    }
    const float s = (m - 1.0f) / (m + 1.0f), s2 = s * s;
    float poly = 1.0f / 9.0f;
    poly = poly * s2 + (1.0f / 7.0f);
    poly = poly * s2 + (1.0f / 5.0f);
    poly = poly * s2 + (1.0f / 3.0f);
    poly = poly * s2 + 1.0f;
    return (float) e * 0.6931471824645996f + ((float) e * -1.904654299957768e-09f + 2.0f * s * poly);
}

void k_q4_sample(sycl::queue & q, const float * logits, int V, float inv_t, uint64_t seed,
                 float * tmp_v, int32_t * tmp_i, int32_t * out) {
    constexpr int NB = 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NB * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            float bv = -INFINITY;
            int32_t bi = 1 << 30;
            for (int i = g * WG + t; i < V; i += NB * WG) {
                const uint32_t r = philox_u32(seed, (uint32_t) i);
                const float u = (float) (((r >> 9) << 1) | 1u) * (1.0f / 16777216.0f);
                const float e = -det_logf_q4(u);
                const float gumbel = -det_logf_q4(e > 1e-30f ? e : 1e-30f);
                const float v = logits[i] * inv_t + gumbel;
                if (v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (t == 0) {
                tmp_v[g] = bv;
                tmp_i[g] = bi;
            }
        });
    });
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int t = (int) it.get_local_id(0);
            float bv = t < NB ? tmp_v[t] : -INFINITY;
            int32_t bi = t < NB ? tmp_i[t] : (1 << 30);
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (t == 0) out[0] = bi;
        });
    });
}

// CPU decode of a single PLE row (IQ4_NL / Q8_0 / Q4_K / F16 / BF16 / F32)
void decode_ple_row_cpu(uint32_t type, const uint8_t * src, int dim, float scale, float * dst) {
    const q::BlockShape bs = q::shape(type);
    const q::Tabs tb;
    if (bs.elems == 1) {
        for (int i = 0; i < dim; ++i) {
            const uint8_t * p = src + (size_t) i * bs.bytes;
            float v = 0.0f;
            if (type == q::F32) std::memcpy(&v, p, 4);
            else if (type == q::F16) v = q::f16(p);
            else if (type == q::BF16) v = q::bf16(p);
            dst[i] = v * scale;
        }
        return;
    }
    for (int c0 = 0; c0 < dim; c0 += 32) {
        const uint8_t * blk = src + (size_t) (c0 / bs.elems) * bs.bytes;
        const int sub = (c0 % bs.elems) / 32;
        q::decode32f(type, blk, sub, [&](int k, float v) { dst[c0 + k] = v * scale; }, tb);
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Qwen4Engine lifecycle

template <typename T> T * Qwen4Engine::dev_alloc(size_t n) {
    if (n == 0) return nullptr;
    T * p = sycl::malloc_device<T>(n, q_);
    if (!p) throw std::runtime_error("qwen4: device alloc failed (" + std::to_string(n * sizeof(T)) + " bytes)");
    allocs_.push_back(p);
    return p;
}

Qwen4Engine::Qwen4Engine(sycl::queue & q, const GgufFile & file, int n_ctx, int prompt_chunk, int kv_bits)
    : q_(q), n_ctx_(n_ctx), TB_(prompt_chunk > 0 ? prompt_chunk : 256) {
    if (const char * e = std::getenv("INK_KV")) kv_bits = std::atoi(e);
    if (kv_bits != 4 && kv_bits != 8 && kv_bits != 16)
        throw std::runtime_error("qwen4: kv_bits must be 4, 8 or 16");
    kv4_ = (kv_bits == 4);
    kv16_ = (kv_bits == 16);

    model_ = std::make_unique<Qwen4Model>(q_, file, n_ctx_, kv_bits);
    hp_ = model_->hp;
    if (hp_.head_dim != 256) throw std::runtime_error("qwen4: expected head_dim=256, got " + std::to_string(hp_.head_dim));
    if (hp_.ssm_state_size != 128) throw std::runtime_error("qwen4: expected ssm_state_size=128");
    if (hp_.n_head % hp_.n_head_kv != 0 || hp_.n_head / hp_.n_head_kv != 8)
        throw std::runtime_error("qwen4: expected GQA ratio 8");

    n_pool_max_ = (n_ctx_ + std::max(1, hp_.kpool) - 1) / std::max(1, hp_.kpool) + 1;
    ple_hist_len_ = hp_.ple_layer >= 0 ? (hp_.ple_conv_kernel - 1) * hp_.ple_ngram_size : 0;

    // 1. Allocate KV cache for all QSA layers (head-major [n_head_kv][n_ctx][row_bytes])
    kv_q_row_bytes_ = kv16_ ? (size_t) hp_.head_dim * sizeof(sycl::half)
                            : (kv4_ ? (size_t) hp_.head_dim / 2 : (size_t) hp_.head_dim);
    kv_s_row_elems_ = kv16_ ? 0 : (size_t) hp_.head_dim / 32;
    const bool use_vmm = kv_vmm_.init(q_, hp_.n_head_kv, (size_t) n_ctx_, kv_q_row_bytes_);
    k_q_.resize((size_t) hp_.n_attn, nullptr);
    v_q_.resize((size_t) hp_.n_attn, nullptr);
    k_s_.resize((size_t) hp_.n_attn, nullptr);
    v_s_.resize((size_t) hp_.n_attn, nullptr);
    for (int s = 0; s < hp_.n_attn; ++s) {
        if (use_vmm) {
            k_q_[s] = kv_vmm_.reserve_slot_buffer();
            v_q_[s] = kv_vmm_.reserve_slot_buffer();
        } else {
            k_q_[s] = dev_alloc<int8_t>((size_t) hp_.n_head_kv * n_ctx_ * kv_q_row_bytes_);
            v_q_[s] = dev_alloc<int8_t>((size_t) hp_.n_head_kv * n_ctx_ * kv_q_row_bytes_);
            big_fill_zero(q_, k_q_[s], (size_t) hp_.n_head_kv * n_ctx_ * kv_q_row_bytes_);
            big_fill_zero(q_, v_q_[s], (size_t) hp_.n_head_kv * n_ctx_ * kv_q_row_bytes_);
        }
        if (!kv16_) {
            const size_t sc_n = (size_t) hp_.n_head_kv * n_ctx_ * kv_s_row_elems_;
            k_s_[s] = dev_alloc<sycl::half>(sc_n);
            v_s_[s] = dev_alloc<sycl::half>(sc_n);
            big_fill_zero(q_, k_s_[s], sc_n * sizeof(sycl::half));
            big_fill_zero(q_, v_s_[s], sc_n * sizeof(sycl::half));
        }
    }

    // 2. Allocate QSA indexer caches (compact pooled-only FP16 + 4-token FP32 raw tail)
    idx_k_pool_.resize((size_t) hp_.n_attn, nullptr);
    idx_k_raw_tail_.resize((size_t) hp_.n_attn, nullptr);
    for (int s = 0; s < hp_.n_attn; ++s) {
        idx_k_pool_[s] = dev_alloc<sycl::half>((size_t) n_pool_max_ * hp_.idx_head_dim);
        idx_k_raw_tail_[s] = dev_alloc<float>((size_t) std::max(1, hp_.kpool) * hp_.idx_head_dim);
    }

    // 3. Allocate GDN recurrent state & conv histories + PLE conv history
    gdn_state_.resize((size_t) hp_.n_recr, nullptr);
    gdn_conv_.resize((size_t) hp_.n_recr, nullptr);
    for (int s = 0; s < hp_.n_recr; ++s) {
        gdn_state_[s] = dev_alloc<float>((size_t) hp_.ssm_dt_rank * hp_.ssm_state_size * hp_.ssm_state_size);
        gdn_conv_[s] = dev_alloc<float>((size_t) (hp_.ssm_conv_kernel - 1) * hp_.gdn_conv_dim());
    }
    if (ple_hist_len_ > 0) {
        ple_hist_ = dev_alloc<float>((size_t) ple_hist_len_ * hp_.hc_dim());
    }

    // 4. Allocate scratch buffers for TB_ tokens
    const int D = hp_.n_embd;
    const int hc_dim = hp_.hc_dim();
    d_toks_ = dev_alloc<int32_t>((size_t) TB_);
    d_res_hc_ = dev_alloc<float>((size_t) TB_ * hc_dim);
    d_hc_xn_ = dev_alloc<float>((size_t) TB_ * hc_dim);
    d_hc_lo_inj_ = dev_alloc<float>((size_t) TB_ * (hp_.hc_low_rank + hp_.hc_mult));
    d_hc_lo_ = dev_alloc<float>((size_t) TB_ * hp_.hc_low_rank);
    d_hc_inj_ = dev_alloc<float>((size_t) TB_ * hp_.hc_mult);
    d_hc_gate_ = dev_alloc<float>((size_t) TB_ * hc_dim);
    d_cur_ = dev_alloc<float>((size_t) TB_ * D);
    d_block_out_ = dev_alloc<float>((size_t) TB_ * D);

    if (hp_.ple_layer >= 0) {
        d_ple_emb_ = dev_alloc<float>((size_t) TB_ * hp_.ple_n_heads * hp_.ple_head_dim);
        d_ple_key_ = dev_alloc<float>((size_t) TB_ * hc_dim);
        d_ple_val_ = dev_alloc<float>((size_t) TB_ * D);
        d_ple_gated_ = dev_alloc<float>((size_t) TB_ * hc_dim);
        d_ple_normed_ = dev_alloc<float>((size_t) TB_ * hc_dim);
        h_ple_emb_ = sycl::malloc_host<float>((size_t) TB_ * hp_.ple_n_heads * hp_.ple_head_dim, q_);
        if (!h_ple_emb_) throw std::runtime_error("qwen4: pinned ple host alloc failed");
    }

    d_qkvz_ = dev_alloc<float>((size_t) TB_ * (hp_.gdn_conv_dim() + hp_.gdn_val_dim()));
    d_ba_ = dev_alloc<float>((size_t) TB_ * 2 * hp_.ssm_dt_rank);
    d_qkv_conv_ = dev_alloc<float>((size_t) TB_ * hp_.gdn_conv_dim());
    d_beta_g_ = dev_alloc<float>((size_t) TB_ * 2 * hp_.ssm_dt_rank);
    d_gdn_out_ = dev_alloc<float>((size_t) TB_ * hp_.gdn_val_dim());

    d_idx_k_ = dev_alloc<float>((size_t) TB_ * hp_.idx_head_dim);
    d_idx_q_ = dev_alloc<float>((size_t) TB_ * hp_.idx_n_head * hp_.idx_head_dim);
    d_idx_score_ = dev_alloc<float>((size_t) TB_ * n_pool_max_);
    d_top_pools_ = dev_alloc<int32_t>((size_t) TB_ * (hp_.idx_top_k / std::max(1, hp_.kpool)));
    d_qg_ = dev_alloc<float>((size_t) TB_ * hp_.n_head * 2 * hp_.head_dim);
    d_q_ = dev_alloc<float>((size_t) TB_ * hp_.n_head * hp_.head_dim);
    d_gate_ = dev_alloc<float>((size_t) TB_ * hp_.n_head * hp_.head_dim);
    d_k_ = dev_alloc<float>((size_t) TB_ * hp_.n_head_kv * hp_.head_dim);
    d_v_ = dev_alloc<float>((size_t) TB_ * hp_.n_head_kv * hp_.head_dim);
    d_attn_part_m_ = dev_alloc<float>((size_t) hp_.n_head * 16);
    d_attn_part_l_ = dev_alloc<float>((size_t) hp_.n_head * 16);
    d_attn_part_o_ = dev_alloc<float>((size_t) hp_.n_head * 16 * hp_.head_dim);

    if (const char * e = std::getenv("ARCANE_QWEN4_MACRO")) MB_ = std::atoi(e);
    if (MB_ > 0 && MB_ < TB_) MB_ = TB_;
    const int moe_max_tok = std::max(TB_, MB_);

    const int max_pairs = moe_max_tok * hp_.n_used;
    const int max_tiles = max_pairs / QGT + hp_.n_expert + 4;
    d_router_ = dev_alloc<float>((size_t) moe_max_tok * hp_.n_expert);
    d_exp_ids_ = dev_alloc<int32_t>((size_t) max_pairs);
    d_exp_wts_ = dev_alloc<float>((size_t) max_pairs);
    d_pairs_ = dev_alloc<int32_t>((size_t) max_pairs);
    d_tiles_ = dev_alloc<int32_t>((size_t) (1 + 3 * max_tiles));
    d_tile_off_ = dev_alloc<int32_t>((size_t) (hp_.n_expert + 1));
    d_exp_cnt_ = dev_alloc<int32_t>((size_t) hp_.n_expert);
    d_moe_act_h_ = dev_alloc<sycl::half>((size_t) max_pairs * hp_.n_ff_exp);
    d_moe_act_f_ = dev_alloc<float>((size_t) hp_.n_used * hp_.n_ff_exp);
    d_shexp_g_ = dev_alloc<float>((size_t) TB_ * hp_.n_ff_shexp);
    d_shexp_u_ = dev_alloc<float>((size_t) TB_ * hp_.n_ff_shexp);
    d_shexp_out_ = dev_alloc<float>((size_t) TB_ * D);

    if (MB_ > TB_) {
        d_res_hc_macro_ = dev_alloc<float>((size_t) MB_ * hc_dim);
        d_cur_macro_ = dev_alloc<float>((size_t) MB_ * D);
        d_inj_macro_ = dev_alloc<float>((size_t) MB_ * hp_.hc_mult);
        d_block_out_macro_ = dev_alloc<float>((size_t) MB_ * D);
    }

    // Double-buffered staging: 2 x 16 experts = 32 experts total VRAM (~64 MiB raw) + 2 x ~32 MiB pinned host bounce for BCS DMA
    size_t max_exp_pair = 0;
    for (int il = 0; il < hp_.n_layer; ++il) {
        if (!model_->offloaded[il]) continue;
        auto one_e = [](const W & w) {
            const size_t r = (size_t) w.ne[1];
            return r * (w.row_bytes + (w.aux ? w.aux_row_bytes : 0) + (w.aux2 ? w.aux2_row_bytes : 0)) + 1024;
        };
        const auto & L = model_->layers[il];
        const size_t gu_e = L.gate_up.ok() ? one_e(L.gate_up) : (one_e(L.gate_exp) + one_e(L.up_exp));
        max_exp_pair = std::max(max_exp_pair, gu_e + one_e(L.down));
    }
    if (max_exp_pair > 0) {
        stage_slice_e_ = 16;
        moe_stage_bytes_ = (size_t) stage_slice_e_ * max_exp_pair + 4096;
        for (int b = 0; b < 2; ++b) {
            d_moe_stage_[b] = dev_alloc<uint8_t>(moe_stage_bytes_);
            h_moe_stage_[b] = sycl::malloc_host<uint8_t>(moe_stage_bytes_, q_);
            if (!h_moe_stage_[b]) throw std::runtime_error("qwen4: pinned bounce alloc failed");
        }
        bcs_ = std::make_unique<BcsQueue>(q_);
    }

    d_logits_ = dev_alloc<float>((size_t) hp_.n_vocab);
    d_arg_v_ = dev_alloc<float>(256);
    d_arg_i_ = dev_alloc<int32_t>(256);
    d_tok_out_ = dev_alloc<int32_t>(1);

    logits_.resize((size_t) hp_.n_vocab);
    h_moe_x_ = sycl::malloc_host<float>((size_t) D, q_);
    h_moe_y_ = sycl::malloc_host<float>((size_t) D, q_);
    h_moe_ids_ = sycl::malloc_host<int32_t>((size_t) hp_.n_used, q_);
    h_moe_wts_ = sycl::malloc_host<float>((size_t) hp_.n_used, q_);
    if (!h_moe_x_ || !h_moe_y_ || !h_moe_ids_ || !h_moe_wts_)
        throw std::runtime_error("qwen4: pinned decode MoE host alloc failed");

    reset_state();
    q_.wait();
}

Qwen4Engine::~Qwen4Engine() {
    drain_on_teardown(q_);
    bcs_.reset();
    for (int b = 0; b < 2; ++b)
        if (h_moe_stage_[b]) sycl::free(h_moe_stage_[b], q_);
    if (h_ple_emb_) sycl::free(h_ple_emb_, q_);
    if (h_moe_x_) sycl::free(h_moe_x_, q_);
    if (h_moe_y_) sycl::free(h_moe_y_, q_);
    if (h_moe_ids_) sycl::free(h_moe_ids_, q_);
    if (h_moe_wts_) sycl::free(h_moe_wts_, q_);
    kv_vmm_.release();
    for (void * p : allocs_) sycl::free(p, q_);
}

void Qwen4Engine::reset_state() {
    tok_hist_.clear();
    for (int s = 0; s < hp_.n_recr; ++s) {
        big_fill_zero(q_, gdn_state_[s], (size_t) hp_.ssm_dt_rank * hp_.ssm_state_size * hp_.ssm_state_size * sizeof(float));
        big_fill_zero(q_, gdn_conv_[s], (size_t) (hp_.ssm_conv_kernel - 1) * hp_.gdn_conv_dim() * sizeof(float));
    }
    if (ple_hist_) big_fill_zero(q_, ple_hist_, (size_t) ple_hist_len_ * hp_.hc_dim() * sizeof(float));
    for (int s = 0; s < hp_.n_attn; ++s) {
        big_fill_zero(q_, idx_k_raw_tail_[s], (size_t) std::max(1, hp_.kpool) * hp_.idx_head_dim * sizeof(float));
    }
}

// ---------------------------------------------------------------------------------------------------
// Core building blocks

void Qwen4Engine::run_matvec_or_gemm(const W & w, const float * x, size_t xs, float * y, size_t ys, int ntok) {
    const int cols = (int) w.ne[0];
    const int rows = (int) w.ne[1];
    const WRef wr = wref(w);
    if (ntok == 1) {
        dispatch_q4_mm(w.ktype, [&](auto tag) { k_q4_mv<tag.value>(q_, wr, cols, rows, x, y); });
    } else {
        dispatch_q4_mm(w.ktype, [&](auto tag) { k_q4_xmm<tag.value>(q_, wr, cols, rows, x, xs, y, ys, ntok); });
    }
}

void Qwen4Engine::run_hc_pre(const float * res_hc, const W & w_norm, const W & w_down_inj, const W & w_down,
                             const W & w_inj, const W & w_up, int ntok, bool has_inject,
                             float * out_cur, float * out_inj) {
    const int D = hp_.n_embd, hc = hp_.hc_mult, hc_dim = hp_.hc_dim(), lr = hp_.hc_low_rank;
    float * cur_dst = out_cur ? out_cur : d_cur_;
    float * inj_dst = out_inj ? out_inj : d_hc_inj_;
    k_q4_hc_norm(q_, res_hc, (const float *) w_norm.p, d_hc_xn_, ntok, hc, D, hp_.eps);
    if (ntok == 1) {
        if (has_inject && w_down_inj.ok()) {
            dispatch_q4_mm(w_down_inj.ktype, [&](auto tag) {
                k_q4_hc_down_silu_split<tag.value>(q_, wref(w_down_inj), hc_dim, lr, hc, true, d_hc_xn_, d_hc_lo_, inj_dst);
            });
        } else if (!has_inject) {
            dispatch_q4_mm(w_down.ktype, [&](auto tag) {
                k_q4_hc_down_silu_split<tag.value>(q_, wref(w_down), hc_dim, lr, hc, false, d_hc_xn_, d_hc_lo_, nullptr);
            });
        } else {
            run_matvec_or_gemm(w_down, d_hc_xn_, hc_dim, d_hc_lo_, lr, 1);
            if (w_inj.ok()) run_matvec_or_gemm(w_inj, d_hc_xn_, hc_dim, inj_dst, hc, 1);
            k_q4_hc_silu_split(q_, nullptr, d_hc_lo_, inj_dst, 1, lr, hc, false, true);
        }
        dispatch_q4_mm(w_up.ktype, [&](auto tag) {
            k_q4_hc_up_mix<tag.value>(q_, wref(w_up), lr, hc, D, d_hc_lo_, d_hc_xn_, cur_dst);
        });
        return;
    }
    if (has_inject && w_down_inj.ok()) {
        run_matvec_or_gemm(w_down_inj, d_hc_xn_, hc_dim, d_hc_lo_inj_, lr + hc, ntok);
        k_q4_hc_silu_split(q_, d_hc_lo_inj_, d_hc_lo_, inj_dst, ntok, lr, hc, true, true);
    } else {
        run_matvec_or_gemm(w_down, d_hc_xn_, hc_dim, d_hc_lo_, lr, ntok);
        if (has_inject && w_inj.ok()) run_matvec_or_gemm(w_inj, d_hc_xn_, hc_dim, inj_dst, hc, ntok);
        k_q4_hc_silu_split(q_, nullptr, d_hc_lo_, inj_dst, ntok, lr, hc, false, has_inject);
    }
    run_matvec_or_gemm(w_up, d_hc_lo_, lr, d_hc_gate_, hc_dim, ntok);
    k_q4_hc_mix(q_, d_hc_xn_, d_hc_gate_, cur_dst, ntok, hc, D);
}

void Qwen4Engine::gather_ple_host(const int * tokens, int ntok, int pos0) {
    if (hp_.ple_layer < 0 || !model_->ple.ok()) return;
    if ((int) tok_hist_.size() < pos0 + ntok) tok_hist_.resize((size_t) (pos0 + ntok), -1);
    for (int t = 0; t < ntok; ++t) tok_hist_[pos0 + t] = tokens[t];

    const auto & ple = model_->ple;
    const int n_gram = hp_.ple_ngram_size;
    const int n_heads = hp_.ple_n_heads;
    const int per_gram = hp_.ple_heads_per_ngram;
    const int hdim = hp_.ple_head_dim;
    const int32_t eos = hp_.ple_eos_id;
    const size_t row_bytes = ple.row_bytes;

    // Precompute all (ntok * n_heads) row indices on host (~0.5 us for decode)
    std::vector<uint64_t> rows((size_t) ntok * n_heads);
    int64_t ctx[8];
    for (int t = 0; t < ntok; ++t) {
        const int p = pos0 + t;
        ctx[0] = tokens[t];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const int32_t prev = (!cut && p - s >= 0) ? tok_hist_[p - s] : -1;
            cut = cut || prev < 0 || prev == eos;
            ctx[s] = cut ? eos : prev;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp_.ple_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * hp_.ple_multipliers[j];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                rows[(size_t) t * n_heads + h] = mixed % hp_.ple_head_vocab[h] + hp_.ple_head_offsets[h];
            }
        }
    }

    // Parallelize all (ntok * n_heads) NVMe pread() + dequant calls across persistent worker threads (even for ntok == 1!)
    const int total_items = ntok * n_heads;
    cpu_experts_.parallel_run(total_items, [&](int lo, int hi) {
        uint8_t raw[256];
        for (int item = lo; item < hi; ++item) {
            const uint64_t row = rows[(size_t) item];
            const off_t off = (off_t) (ple.file_offset + row * row_bytes);
            const ssize_t got = ::pread(ple.fd, raw, row_bytes, off);
            if (got != (ssize_t) row_bytes)
                throw std::runtime_error("qwen4: PLE pread failed at row " + std::to_string(row));
            decode_ple_row_cpu(ple.type, raw, hdim, ple.scale, h_ple_emb_ + (size_t) item * hdim);
        }
    });
    q_.memcpy(d_ple_emb_, h_ple_emb_, (size_t) total_items * hdim * sizeof(float));
}

void Qwen4Engine::run_ple(int il, int ntok, float * res_hc) {
    const auto & L = model_->layers[il];
    const int emb_dim = hp_.ple_n_heads * hp_.ple_head_dim;
    float * target = res_hc ? res_hc : d_res_hc_;
    if (ntok == 1 && L.ple_key.ktype == L.ple_value.ktype) {
        dispatch_q4_mm(L.ple_key.ktype, [&](auto tag) {
            k_q4_mv2<tag.value>(q_, wref(L.ple_key), hp_.hc_dim(), d_ple_key_,
                                wref(L.ple_value), hp_.n_embd, d_ple_val_, emb_dim, d_ple_emb_);
        });
    } else {
        run_matvec_or_gemm(L.ple_key, d_ple_emb_, emb_dim, d_ple_key_, hp_.hc_dim(), ntok);
        run_matvec_or_gemm(L.ple_value, d_ple_emb_, emb_dim, d_ple_val_, hp_.n_embd, ntok);
    }
    k_q4_ple_gate_norm(q_, d_ple_key_, target, d_ple_val_,
                       (const float *) L.ple_norm_key.p, (const float *) L.ple_norm_query.p,
                       (const float *) L.ple_norm_conv.p, d_ple_gated_, d_ple_normed_,
                       ntok, hp_.hc_mult, hp_.n_embd, hp_.eps);
    k_q4_ple_conv_add(q_, d_ple_normed_, d_ple_gated_, (const float *) L.ple_conv1d.p,
                      ple_hist_, target, ntok, hp_.hc_dim(), hp_.ple_conv_kernel, hp_.ple_ngram_size);
}

void Qwen4Engine::run_gdn(int il, int ntok) {
    const auto & L = model_->layers[il];
    const int slot = hp_.recr_slot[il];
    const int D = hp_.n_embd;
    const int conv_dim = hp_.gdn_conv_dim();
    const int val_dim = hp_.gdn_val_dim();
    const int qkvz_dim = conv_dim + val_dim;

    if (ntok == 1 && L.wqkv_z.ok() && L.ssm_beta_alpha.ok() && L.wqkv_z.ktype == L.ssm_beta_alpha.ktype) {
        dispatch_q4_mm(L.wqkv_z.ktype, [&](auto tag) {
            k_q4_mv2<tag.value>(q_, wref(L.wqkv_z), qkvz_dim, d_qkvz_,
                                wref(L.ssm_beta_alpha), 2 * hp_.ssm_dt_rank, d_ba_, D, d_cur_);
        });
    } else {
        if (L.wqkv_z.ok()) {
            run_matvec_or_gemm(L.wqkv_z, d_cur_, D, d_qkvz_, qkvz_dim, ntok);
        } else {
            run_matvec_or_gemm(L.wqkv, d_cur_, D, d_qkvz_, qkvz_dim, ntok);
            run_matvec_or_gemm(L.wqkv_gate, d_cur_, D, d_qkvz_ + conv_dim, qkvz_dim, ntok);
        }
        if (L.ssm_beta_alpha.ok()) {
            run_matvec_or_gemm(L.ssm_beta_alpha, d_cur_, D, d_ba_, 2 * hp_.ssm_dt_rank, ntok);
        } else {
            run_matvec_or_gemm(L.ssm_beta, d_cur_, D, d_ba_, 2 * hp_.ssm_dt_rank, ntok);
            run_matvec_or_gemm(L.ssm_alpha, d_cur_, D, d_ba_ + hp_.ssm_dt_rank, 2 * hp_.ssm_dt_rank, ntok);
        }
    }

    if (ntok == 1 && hp_.ssm_conv_kernel == 4) {
        k_q4_gdn_conv_silu_l2norm_1tok(q_, d_qkvz_, (const float *) L.ssm_conv1d.p, gdn_conv_[slot], d_qkv_conv_,
                                       conv_dim, hp_.ssm_conv_kernel, hp_.ssm_n_group, hp_.ssm_state_size, hp_.eps);
        k_q4_gdn_recur_norm_gate_1tok(q_, d_qkv_conv_, d_qkvz_, conv_dim, d_ba_, (const float *) L.ssm_dt.p,
                                      (const float *) L.ssm_a.p, (const float *) L.ssm_norm.p, gdn_state_[slot], d_gdn_out_,
                                      hp_.ssm_n_group, hp_.ssm_dt_rank, hp_.ssm_state_size, hp_.eps);
    } else {
        k_q4_gdn_conv_silu(q_, d_qkvz_, qkvz_dim, (const float *) L.ssm_conv1d.p, gdn_conv_[slot], d_qkv_conv_,
                           ntok, conv_dim, hp_.ssm_conv_kernel);
        k_q4_gdn_l2norm_prep(q_, d_qkv_conv_, d_ba_, (const float *) L.ssm_dt.p, (const float *) L.ssm_a.p,
                             d_beta_g_, ntok, conv_dim, hp_.ssm_n_group, hp_.ssm_dt_rank, hp_.ssm_state_size, hp_.eps);
        k_q4_gdn_recur(q_, d_qkv_conv_, d_beta_g_, gdn_state_[slot], d_gdn_out_,
                       ntok, conv_dim, hp_.ssm_n_group, hp_.ssm_dt_rank, hp_.ssm_state_size);
        k_q4_gdn_norm_gate(q_, d_gdn_out_, d_qkvz_, qkvz_dim, conv_dim, (const float *) L.ssm_norm.p,
                           ntok, hp_.ssm_dt_rank, hp_.ssm_state_size, hp_.eps);
    }
    run_matvec_or_gemm(L.ssm_out, d_gdn_out_, val_dim, d_block_out_, D, ntok);
}

void Qwen4Engine::run_qsa(int il, int ntok, int pos0) {
    const auto & L = model_->layers[il];
    const int slot = hp_.attn_slot[il];
    const int D = hp_.n_embd;
    const int hd = hp_.head_dim;
    const int kpool = hp_.kpool;
    const int top_k_pools = hp_.idx_top_k / std::max(1, kpool);

    // 1. Indexer K projection + pool update (always needed so future sparse tokens have pooled keys!)
    run_matvec_or_gemm(L.idx_k_proj, d_cur_, D, d_idx_k_, hp_.idx_head_dim, ntok);
    k_q4_idx_pool(q_, d_idx_k_, (const float *) L.idx_k_norm.p, idx_k_raw_tail_[slot], idx_k_pool_[slot],
                  ntok, pos0, hp_.idx_head_dim, kpool, hp_.rope_dim, hp_.rope_freq_base, hp_.eps);

    // 2. Indexer Q + scoring + exact Top-512 only when at least one token has > top_k_pools visible pools
    const int max_vis_pool = (pos0 + ntok) / kpool;
    if (kpool > 0 && max_vis_pool > top_k_pools) {
        run_matvec_or_gemm(L.idx_q_proj, d_cur_, D, d_idx_q_, hp_.idx_n_head * hp_.idx_head_dim, ntok);
        k_q4_idx_q_norm_rope(q_, d_idx_q_, (const float *) L.idx_q_norm.p, ntok, pos0,
                             hp_.idx_n_head, hp_.idx_head_dim, hp_.rope_dim, hp_.rope_freq_base, hp_.eps);
        k_q4_idx_score(q_, d_idx_q_, idx_k_pool_[slot], d_idx_score_,
                       ntok, pos0, n_pool_max_, hp_.idx_n_head, hp_.idx_head_dim, kpool);
        k_q4_idx_topk(q_, d_idx_score_, d_top_pools_, ntok, pos0, n_pool_max_, kpool, top_k_pools);
    }

    // 3. Q+Gate, K, V projections + RMSNorm + NeoX IMRoPE + KV store
    if (ntok == 1 && L.wq.ktype == L.wk.ktype && L.wq.ktype == L.wv.ktype) {
        dispatch_q4_mm(L.wq.ktype, [&](auto tag) {
            k_q4_mv3<tag.value>(q_, wref(L.wq), hp_.n_head * 2 * hd, d_qg_,
                                wref(L.wk), hp_.n_head_kv * hd, d_k_,
                                wref(L.wv), hp_.n_head_kv * hd, d_v_, D, d_cur_);
        });
    } else {
        run_matvec_or_gemm(L.wq, d_cur_, D, d_qg_, hp_.n_head * 2 * hd, ntok);
        run_matvec_or_gemm(L.wk, d_cur_, D, d_k_, hp_.n_head_kv * hd, ntok);
        run_matvec_or_gemm(L.wv, d_cur_, D, d_v_, hp_.n_head_kv * hd, ntok);
    }
    k_q4_qsa_prep_kv(q_, d_qg_, d_k_, d_v_, (const float *) L.attn_q_norm.p, (const float *) L.attn_k_norm.p,
                     d_q_, d_gate_, k_q_[slot], k_s_[slot], v_q_[slot], v_s_[slot],
                     ntok, pos0, n_ctx_, hp_.n_head, hp_.n_head_kv, hd,
                     hp_.rope_dim, hp_.rope_freq_base, hp_.eps, kv16_, kv4_);

    // 4. Sparse/Dense GQA attention + fused * sigmoid(gate) -> d_gdn_out_ (reused as [ntok, n_head * hd] = [ntok, 4096]!)
    if (ntok == 1) {
        k_q4_qsa_attn_decode(q_, d_q_, d_gate_, k_q_[slot], k_s_[slot], v_q_[slot], v_s_[slot],
                             d_top_pools_, d_attn_part_m_, d_attn_part_l_, d_attn_part_o_, d_gdn_out_,
                             pos0, n_ctx_, hp_.n_head, hp_.n_head_kv, hd, kpool, top_k_pools, kv16_, kv4_);
    } else {
        k_q4_qsa_attn_prefill(q_, d_q_, d_gate_, k_q_[slot], k_s_[slot], v_q_[slot], v_s_[slot],
                              d_top_pools_, d_gdn_out_, ntok, pos0, n_ctx_, hp_.n_head, hp_.n_head_kv, hd,
                              kpool, top_k_pools, kv16_, kv4_);
    }

    // 5. Output projection
    run_matvec_or_gemm(L.wo, d_gdn_out_, hp_.n_head * hd, d_block_out_, D, ntok);
}

void Qwen4Engine::run_moe(int il, int ntok, const float * cur_in, float * out_buf,
                          float * res_hc, const float * inj) {
    const auto & L = model_->layers[il];
    const int D = hp_.n_embd;
    const int n_exp = hp_.n_expert;
    const int n_used = hp_.n_used;
    const int nff = hp_.n_ff_exp;
    const float * x_cur = cur_in ? cur_in : d_cur_;
    float * y_out = out_buf ? out_buf : d_block_out_;
    float * rh_out = res_hc ? res_hc : d_res_hc_;
    const float * inj_in = inj ? inj : d_hc_inj_;

    // 1. Router: softmax BEFORE top-k, normalize top-8 weights
    run_matvec_or_gemm(L.gate_inp, x_cur, D, d_router_, n_exp, ntok);
    k_q4_route(q_, d_router_, d_exp_ids_, d_exp_wts_, ntok, n_exp, n_used);

    // 2. Routed MoE + Fused Shared Expert (overlapped on GPU while CPU computes offloaded decode MoE!)
    if (ntok == 1) {
        auto launch_shexp_1tok = [&]() {
            if (L.gate_shexp.ktype == L.up_shexp.ktype) {
                dispatch_q4_mm(L.gate_shexp.ktype, [&](auto tag) {
                    k_q4_shexp_gate_up_swiglu<tag.value>(q_, wref(L.gate_shexp), wref(L.up_shexp), D, hp_.n_ff_shexp, x_cur, d_shexp_g_);
                });
            } else {
                run_matvec_or_gemm(L.gate_shexp, x_cur, D, d_shexp_g_, hp_.n_ff_shexp, 1);
                run_matvec_or_gemm(L.up_shexp, x_cur, D, d_shexp_u_, hp_.n_ff_shexp, 1);
                k_q4_swiglu_inplace(q_, d_shexp_g_, d_shexp_u_, (size_t) hp_.n_ff_shexp);
            }
            run_matvec_or_gemm(L.down_shexp, d_shexp_g_, hp_.n_ff_shexp, d_shexp_out_, D, 1);
        };
        if (!model_->offloaded[il]) {
            launch_shexp_1tok();
            if (L.gate_up.ok()) {
                dispatch_q4_mm(L.gate_up.ktype, [&](auto tag) {
                    k_q4_moe_gate_up_swiglu<tag.value>(q_, wref(L.gate_up), D, nff, x_cur, d_exp_ids_, n_used, d_moe_act_f_);
                });
            } else {
                dispatch_q4_mm(L.gate_exp.ktype, [&](auto tag) {
                    k_q4_moe_gate_silu<tag.value>(q_, wref(L.gate_exp), D, nff, x_cur, d_exp_ids_, n_used, d_moe_act_f_);
                });
                dispatch_q4_mm(L.up_exp.ktype, [&](auto tag) {
                    k_q4_moe_up_mul<tag.value>(q_, wref(L.up_exp), D, nff, x_cur, d_exp_ids_, n_used, d_moe_act_f_);
                });
            }
            dispatch_q4_mm(L.down.ktype, [&](auto tag) {
                k_q4_moe_down_sum<tag.value>(q_, wref(L.down), nff, D, d_moe_act_f_, d_exp_ids_, d_exp_wts_, n_used, y_out);
            });
        } else {
            // Pull x, ids, wts into pinned host memory, immediately enqueue fused GPU shexp (zero GPU bubble!),
            // then wait ONLY on ev_d2h while GPU computes shexp in parallel with CPU run_swiglu()!
            q_.memcpy(h_moe_x_, x_cur, (size_t) D * sizeof(float));
            q_.memcpy(h_moe_ids_, d_exp_ids_, (size_t) n_used * sizeof(int32_t));
            sycl::event ev_d2h = q_.memcpy(h_moe_wts_, d_exp_wts_, (size_t) n_used * sizeof(float));
            launch_shexp_1tok();
            ev_d2h.wait();
            if (L.gate_up.ok()) {
                cpu_experts_.run_swiglu(L.gate_up, L.down, h_moe_x_, h_moe_ids_, h_moe_wts_, n_used, nff, D, h_moe_y_);
            } else {
                cpu_experts_.run_swiglu_split(L.gate_exp, L.up_exp, L.down, h_moe_x_, h_moe_ids_, h_moe_wts_, n_used, nff, D, h_moe_y_);
            }
            q_.memcpy(y_out, h_moe_y_, (size_t) D * sizeof(float));
        }
        k_q4_shexp_gate_hc_combine(q_, x_cur, (const float *) L.gate_inp_shexp.p, d_shexp_out_, y_out,
                                   inj_in, rh_out, 1, hp_.hc_mult, D);
        return;
    } else {
        const int n_pairs = ntok * n_used;
        k_q4_moe_bucket(q_, d_exp_ids_, n_pairs, n_exp, d_exp_cnt_, d_pairs_, d_tiles_, d_tile_off_);
        q_.fill(y_out, 0.0f, (size_t) ntok * D);
        const int max_tiles = n_pairs / QGT + n_exp + 4;
        if (!model_->offloaded[il]) {
            if (L.gate_up.ok()) {
                dispatch_q4_mm(L.gate_up.ktype, [&](auto tag) {
                    k_q4_gxmm<tag.value, QGX_SWIGLU, float>(q_, wref(L.gate_up), D, 2 * nff, x_cur, D, n_used,
                                                            d_pairs_, d_tiles_, max_tiles, nullptr,
                                                            nullptr, 0, d_moe_act_h_, nff, n_used, nullptr, 0, n_exp);
                });
            } else {
                dispatch_q4_mm(L.gate_exp.ktype, [&](auto tag) {
                    k_q4_gxmm<tag.value, QGX_SILU, float>(q_, wref(L.gate_exp), D, nff, x_cur, D, n_used,
                                                          d_pairs_, d_tiles_, max_tiles, nullptr,
                                                          nullptr, 0, d_moe_act_h_, nff, n_used, nullptr, 0, n_exp);
                });
                dispatch_q4_mm(L.up_exp.ktype, [&](auto tag) {
                    k_q4_gxmm<tag.value, QGX_MUL, float>(q_, wref(L.up_exp), D, nff, x_cur, D, n_used,
                                                         d_pairs_, d_tiles_, max_tiles, nullptr,
                                                         nullptr, 0, d_moe_act_h_, nff, n_used, nullptr, 0, n_exp);
                });
            }
            dispatch_q4_mm(L.down.ktype, [&](auto tag) {
                k_q4_gxmm<tag.value, QGX_ADD, sycl::half>(q_, wref(L.down), nff, D, d_moe_act_h_, nff, 1,
                                                          d_pairs_, d_tiles_, max_tiles, d_exp_wts_,
                                                          y_out, D, nullptr, nff, n_used, nullptr, 0, n_exp);
            });
        } else {
            // 3-stage pipeline: CPU pack into pinned bounce -> async BCS DMA -> GPU k_q4_gxmm ping-pong.
            auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
            auto pack_slice = [&](const W & src, int e0, int cnt, uint8_t * h_dst, uint8_t * d_dst, size_t & off) -> WRef {
                const size_t r0 = (size_t) e0 * (size_t) src.ne[1];
                const size_t rc = (size_t) cnt * (size_t) src.ne[1];
                WRef wr{};
                wr.rb = src.row_bytes;
                wr.arb = src.aux_row_bytes;
                wr.arb2 = src.aux2_row_bytes;
                const size_t b0 = rc * src.row_bytes;
                wr.p = d_dst + off;
                std::memcpy(h_dst + off, src.p + r0 * src.row_bytes, b0);
                off += align256(b0);
                if (src.aux) {
                    const size_t b1 = rc * src.aux_row_bytes;
                    wr.a = d_dst + off;
                    std::memcpy(h_dst + off, src.aux + r0 * src.aux_row_bytes, b1);
                    off += align256(b1);
                }
                if (src.aux2) {
                    const size_t b2 = rc * src.aux2_row_bytes;
                    wr.a2 = d_dst + off;
                    std::memcpy(h_dst + off, src.aux2 + r0 * src.aux2_row_bytes, b2);
                    off += align256(b2);
                }
                return wr;
            };
            const bool use_bcs = (bcs_ && bcs_->ok());
            sycl::event ev_comp[2];
            bool has_comp[2] = {false, false};
            int s_idx = 0;
            for (int e0 = 0; e0 < n_exp; e0 += stage_slice_e_, ++s_idx) {
                const int buf = s_idx & 1;
                if (has_comp[buf]) ev_comp[buf].wait();
                const int cnt = std::min(stage_slice_e_, n_exp - e0);
                const int e1 = e0 + cnt;
                size_t off = 0;
                WRef w_gu{}, w_g{}, w_u{};
                if (L.gate_up.ok()) {
                    w_gu = pack_slice(L.gate_up, e0, cnt, h_moe_stage_[buf], d_moe_stage_[buf], off);
                } else {
                    w_g = pack_slice(L.gate_exp, e0, cnt, h_moe_stage_[buf], d_moe_stage_[buf], off);
                    w_u = pack_slice(L.up_exp, e0, cnt, h_moe_stage_[buf], d_moe_stage_[buf], off);
                }
                const WRef w_dn = pack_slice(L.down, e0, cnt, h_moe_stage_[buf], d_moe_stage_[buf], off);
                if (use_bcs) {
                    sycl::event ev_bcs = bcs_->copy_raw_async(d_moe_stage_[buf], h_moe_stage_[buf], off, nullptr);
                    q_.ext_oneapi_submit_barrier({ev_bcs});
                } else {
                    q_.memcpy(d_moe_stage_[buf], h_moe_stage_[buf], off);
                }
                const int slice_max_tiles = std::min(max_tiles, n_pairs / QGT + cnt + 2);
                if (L.gate_up.ok()) {
                    dispatch_q4_moe_prefill(L.gate_up.ktype, [&](auto tag) {
                        k_q4_gxmm<tag.value, QGX_SWIGLU, float>(q_, w_gu, D, 2 * nff, x_cur, D, n_used,
                                                                d_pairs_, d_tiles_, slice_max_tiles, nullptr,
                                                                nullptr, 0, d_moe_act_h_, nff, n_used, d_tile_off_, e0, e1);
                    });
                } else {
                    dispatch_q4_moe_prefill(L.gate_exp.ktype, [&](auto tag) {
                        k_q4_gxmm<tag.value, QGX_SILU, float>(q_, w_g, D, nff, x_cur, D, n_used,
                                                              d_pairs_, d_tiles_, slice_max_tiles, nullptr,
                                                              nullptr, 0, d_moe_act_h_, nff, n_used, d_tile_off_, e0, e1);
                    });
                    dispatch_q4_moe_prefill(L.up_exp.ktype, [&](auto tag) {
                        k_q4_gxmm<tag.value, QGX_MUL, float>(q_, w_u, D, nff, x_cur, D, n_used,
                                                             d_pairs_, d_tiles_, slice_max_tiles, nullptr,
                                                             nullptr, 0, d_moe_act_h_, nff, n_used, d_tile_off_, e0, e1);
                    });
                }
                dispatch_q4_moe_prefill(L.down.ktype, [&](auto tag) {
                    ev_comp[buf] = k_q4_gxmm<tag.value, QGX_ADD, sycl::half>(q_, w_dn, nff, D, d_moe_act_h_, nff, 1,
                                                                             d_pairs_, d_tiles_, slice_max_tiles, d_exp_wts_,
                                                                             y_out, D, nullptr, nff, n_used, d_tile_off_, e0, e1);
                });
                has_comp[buf] = true;
            }
            q_.wait();
            if (use_bcs) bcs_->reset();
        }
    }

    // 3. Shared expert in TB_ sub-chunks + fused hc_combine directly into rh_out!
    for (int off = 0; off < ntok; off += TB_) {
        const int n = std::min(TB_, ntok - off);
        const float * xo = x_cur + (size_t) off * D;
        const float * yo = y_out + (size_t) off * D;
        run_matvec_or_gemm(L.gate_shexp, xo, D, d_shexp_g_, hp_.n_ff_shexp, n);
        run_matvec_or_gemm(L.up_shexp, xo, D, d_shexp_u_, hp_.n_ff_shexp, n);
        k_q4_swiglu_inplace(q_, d_shexp_g_, d_shexp_u_, (size_t) n * hp_.n_ff_shexp);
        run_matvec_or_gemm(L.down_shexp, d_shexp_g_, hp_.n_ff_shexp, d_shexp_out_, D, n);
        k_q4_shexp_gate_hc_combine(q_, xo, (const float *) L.gate_inp_shexp.p, d_shexp_out_, yo,
                                   inj_in + (size_t) off * hp_.hc_mult, rh_out + (size_t) off * hp_.hc_dim(), n, hp_.hc_mult, D);
    }
}

void Qwen4Engine::run_forward(const int * tokens, int ntok, int pos0, bool compute_logits) {
    if (pos0 + ntok > n_ctx_)
        throw std::runtime_error("qwen4: context length exceeded (" + std::to_string(pos0 + ntok) + " > " + std::to_string(n_ctx_) + ")");
    if (pos0 == 0) reset_state();
    kv_vmm_.ensure_committed(pos0 + ntok);

    // 1. Embed tokens -> replicate across hc_mult streams into d_res_hc_ (submits async to GPU so Layer 0 overlaps PLE pread!)
    q_.memcpy(d_toks_, tokens, (size_t) ntok * sizeof(int32_t));
    dispatch_q4_embed(model_->tok_embd.type, [&](auto tag) {
        k_q4_embed<tag.value>(q_, wref(model_->tok_embd), d_toks_, d_res_hc_, ntok, hp_.n_embd, hp_.hc_mult);
    });

    // 2. Run all 40 trunk layers (gather PLE right before ple_layer so it overlaps Layer 0's GPU execution!)
    for (int il = 0; il < hp_.n_layer; ++il) {
        const auto & L = model_->layers[il];
        if (il == hp_.ple_layer) {
            gather_ple_host(tokens, ntok, pos0);
            run_ple(il, ntok);
        }

        run_hc_pre(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, ntok, true);
        if (hp_.is_recr[il]) run_gdn(il, ntok);
        else run_qsa(il, ntok, pos0);
        k_q4_hc_combine(q_, d_res_hc_, d_block_out_, d_hc_inj_, ntok, hp_.hc_mult, hp_.n_embd);

        run_hc_pre(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, ntok, true);
        run_moe(il, ntok);  // fused with hc_combine!
    }

    // 4. Final hc_head mix + lm_head on the last token only
    if (compute_logits) {
        const float * last_hc = d_res_hc_ + (size_t) (ntok - 1) * hp_.hc_dim();
        run_hc_pre(last_hc, model_->hc_head_norm, W{}, model_->hc_head_down, W{}, model_->hc_head_up, 1, false);
        run_matvec_or_gemm(model_->output, d_cur_, hp_.n_embd, d_logits_, hp_.n_vocab, 1);
    }
}

void Qwen4Engine::run_forward_macro(const int * tokens, int ntok, int pos0, bool compute_logits) {
    if (pos0 + ntok > n_ctx_)
        throw std::runtime_error("qwen4: context length exceeded (" + std::to_string(pos0 + ntok) + " > " + std::to_string(n_ctx_) + ")");
    if (pos0 == 0) reset_state();
    kv_vmm_.ensure_committed(pos0 + ntok);

    const int D = hp_.n_embd;
    const int hc = hp_.hc_mult;
    const int hc_dim = hp_.hc_dim();

    // 1. Embed all M tokens into d_res_hc_macro_ in TB_ sub-chunks
    for (int off = 0; off < ntok; off += TB_) {
        const int n = std::min(TB_, ntok - off);
        q_.memcpy(d_toks_, tokens + off, (size_t) n * sizeof(int32_t));
        dispatch_q4_embed(model_->tok_embd.type, [&](auto tag) {
            k_q4_embed<tag.value>(q_, wref(model_->tok_embd), d_toks_, d_res_hc_macro_ + (size_t) off * hc_dim, n, D, hc);
        });
    }

    // 2. Layer-major loop across all 40 trunk layers: amortizes offloaded MoE PCIe transfers across all M tokens!
    for (int il = 0; il < hp_.n_layer; ++il) {
        const auto & L = model_->layers[il];

        if (il == hp_.ple_layer) {
            for (int off = 0; off < ntok; off += TB_) {
                const int n = std::min(TB_, ntok - off);
                gather_ple_host(tokens + off, n, pos0 + off);
                run_ple(il, n, d_res_hc_macro_ + (size_t) off * hc_dim);
            }
        }

        // Token mixer (GDN or QSA) in TB_ sub-chunks so GDN/QSA scratch stays TB_-sized and state updates stay strictly sequential
        for (int off = 0; off < ntok; off += TB_) {
            const int n = std::min(TB_, ntok - off);
            float * rh = d_res_hc_macro_ + (size_t) off * hc_dim;
            run_hc_pre(rh, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, n, true);
            if (hp_.is_recr[il]) run_gdn(il, n);
            else run_qsa(il, n, pos0 + off);
            k_q4_hc_combine(q_, rh, d_block_out_, d_hc_inj_, n, hc, D);
        }

        // FFN HC pre-mix in TB_ sub-chunks -> fills d_cur_macro_ [ntok, D] and d_inj_macro_ [ntok, hc]
        for (int off = 0; off < ntok; off += TB_) {
            const int n = std::min(TB_, ntok - off);
            run_hc_pre(d_res_hc_macro_ + (size_t) off * hc_dim,
                       L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, n, true,
                       d_cur_macro_ + (size_t) off * D, d_inj_macro_ + (size_t) off * hc);
        }

        // MoE + Shared Expert + fused hc_combine across ALL ntok tokens at once!
        run_moe(il, ntok, d_cur_macro_, d_block_out_macro_, d_res_hc_macro_, d_inj_macro_);
    }

    // 3. Final hc_head mix + lm_head on the last token only
    if (compute_logits) {
        const float * last_hc = d_res_hc_macro_ + (size_t) (ntok - 1) * hc_dim;
        run_hc_pre(last_hc, model_->hc_head_norm, W{}, model_->hc_head_down, W{}, model_->hc_head_up, 1, false);
        run_matvec_or_gemm(model_->output, d_cur_, D, d_logits_, hp_.n_vocab, 1);
    }
}

// ---------------------------------------------------------------------------------------------------
// EngineBase API

const std::vector<float> & Qwen4Engine::prefill(const std::vector<int> & tokens, int pos0) {
    if (tokens.empty()) return logits_;
    const int total = (int) tokens.size();
    int done = 0;
    while (done < total) {
        const int rem = total - done;
        if (d_res_hc_macro_ && rem >= 2 * TB_) {
            const int n = std::min(MB_, rem);
            const bool last = (done + n == total);
            run_forward_macro(tokens.data() + done, n, pos0 + done, last);
            done += n;
        } else {
            const int n = std::min(TB_, rem);
            const bool last = (done + n == total);
            run_forward(tokens.data() + done, n, pos0 + done, last);
            done += n;
        }
    }
    q_.memcpy(logits_.data(), d_logits_, (size_t) hp_.n_vocab * sizeof(float)).wait();
    return logits_;
}

const std::vector<float> & Qwen4Engine::step(int token, int pos) {
    run_forward(&token, 1, pos, true);
    q_.memcpy(logits_.data(), d_logits_, (size_t) hp_.n_vocab * sizeof(float)).wait();
    return logits_;
}

int Qwen4Engine::step_argmax(int token, int pos) {
    run_forward(&token, 1, pos, true);
    k_q4_argmax(q_, d_logits_, hp_.n_vocab, d_arg_v_, d_arg_i_, d_tok_out_);
    int32_t out = 0;
    q_.memcpy(&out, d_tok_out_, sizeof(int32_t)).wait();
    return out;
}

int Qwen4Engine::step_sample(int token, int pos, float temp, uint64_t seed) {
    if (temp <= 0.0f) return step_argmax(token, pos);
    run_forward(&token, 1, pos, true);
    k_q4_sample(q_, d_logits_, hp_.n_vocab, 1.0f / temp, seed, d_arg_v_, d_arg_i_, d_tok_out_);
    int32_t out = 0;
    q_.memcpy(&out, d_tok_out_, sizeof(int32_t)).wait();
    return out;
}

const std::vector<float> & Qwen4Engine::verify(const std::vector<int> &, int) {
    throw std::runtime_error("qwen4: verify() not yet implemented (MTP/DFlash-2 follow-up)");
}
std::vector<int32_t> Qwen4Engine::verify_argmax(const std::vector<int> &, int) {
    throw std::runtime_error("qwen4: verify_argmax() not yet implemented (MTP/DFlash-2 follow-up)");
}
std::array<int, 2> Qwen4Engine::verify_sample(const std::vector<int> &, int, float, uint64_t) {
    throw std::runtime_error("qwen4: verify_sample() not yet implemented (MTP/DFlash-2 follow-up)");
}
const std::vector<float> & Qwen4Engine::draft(int, int, int) {
    throw std::runtime_error("qwen4: draft() not supported");
}
void Qwen4Engine::commit(int) {}

// ---------------------------------------------------------------------------------------------------
// Snapshots (save / restore / stash / drop)

int Qwen4Engine::save(int id, int pos) {
    q_.wait();
    Snapshot s;
    s.pos = pos;
    s.tok_hist.assign(tok_hist_.begin(), tok_hist_.begin() + std::min<size_t>((size_t) pos, tok_hist_.size()));
    const size_t st_one = (size_t) hp_.ssm_dt_rank * hp_.ssm_state_size * hp_.ssm_state_size;
    const size_t cv_one = (size_t) (hp_.ssm_conv_kernel - 1) * hp_.gdn_conv_dim();
    s.gdn_state.resize((size_t) hp_.n_recr * st_one);
    s.gdn_conv.resize((size_t) hp_.n_recr * cv_one);
    for (int i = 0; i < hp_.n_recr; ++i) {
        q_.memcpy(s.gdn_state.data() + (size_t) i * st_one, gdn_state_[i], st_one * sizeof(float));
        q_.memcpy(s.gdn_conv.data() + (size_t) i * cv_one, gdn_conv_[i], cv_one * sizeof(float));
    }
    if (ple_hist_) {
        s.ple_hist.resize((size_t) ple_hist_len_ * hp_.hc_dim());
        q_.memcpy(s.ple_hist.data(), ple_hist_, s.ple_hist.size() * sizeof(float));
    }
    const size_t tail_one = (size_t) std::max(1, hp_.kpool) * hp_.idx_head_dim;
    s.idx_raw_tail.resize((size_t) hp_.n_attn * tail_one);
    for (int i = 0; i < hp_.n_attn; ++i) {
        q_.memcpy(s.idx_raw_tail.data() + (size_t) i * tail_one, idx_k_raw_tail_[i], tail_one * sizeof(float));
    }
    q_.wait();
    snaps_[id] = std::move(s);
    return 0;
}

int Qwen4Engine::restore(int id) {
    auto it = snaps_.find(id);
    if (it == snaps_.end() || it->second.pos < 0) return -1;
    const auto & s = it->second;
    tok_hist_ = s.tok_hist;
    const size_t st_one = (size_t) hp_.ssm_dt_rank * hp_.ssm_state_size * hp_.ssm_state_size;
    const size_t cv_one = (size_t) (hp_.ssm_conv_kernel - 1) * hp_.gdn_conv_dim();
    for (int i = 0; i < hp_.n_recr; ++i) {
        q_.memcpy(gdn_state_[i], s.gdn_state.data() + (size_t) i * st_one, st_one * sizeof(float));
        q_.memcpy(gdn_conv_[i], s.gdn_conv.data() + (size_t) i * cv_one, cv_one * sizeof(float));
    }
    if (ple_hist_ && !s.ple_hist.empty()) {
        q_.memcpy(ple_hist_, s.ple_hist.data(), s.ple_hist.size() * sizeof(float));
    }
    const size_t tail_one = (size_t) std::max(1, hp_.kpool) * hp_.idx_head_dim;
    for (int i = 0; i < hp_.n_attn; ++i) {
        q_.memcpy(idx_k_raw_tail_[i], s.idx_raw_tail.data() + (size_t) i * tail_one, tail_one * sizeof(float));
    }
    if (!s.kv_full.empty() && s.pos > 0) {
        kv_vmm_.ensure_committed(s.pos);
        const uint8_t * p = s.kv_full.data();
        const size_t q_bytes = (size_t) s.pos * kv_q_row_bytes_;
        const size_t s_bytes = (size_t) s.pos * kv_s_row_elems_ * sizeof(sycl::half);
        for (int a = 0; a < hp_.n_attn; ++a) {
            for (int hk = 0; hk < hp_.n_head_kv; ++hk) {
                q_.memcpy(k_q_[a] + (size_t) hk * n_ctx_ * kv_q_row_bytes_, p, q_bytes); p += q_bytes;
                q_.memcpy(v_q_[a] + (size_t) hk * n_ctx_ * kv_q_row_bytes_, p, q_bytes); p += q_bytes;
                if (!kv16_) {
                    q_.memcpy(k_s_[a] + (size_t) hk * n_ctx_ * kv_s_row_elems_, p, s_bytes); p += s_bytes;
                    q_.memcpy(v_s_[a] + (size_t) hk * n_ctx_ * kv_s_row_elems_, p, s_bytes); p += s_bytes;
                }
            }
        }
        const int n_pools = s.pos / std::max(1, hp_.kpool);
        const size_t p_bytes = (size_t) n_pools * hp_.idx_head_dim * sizeof(sycl::half);
        if (p_bytes > 0 && !s.idx_pool_full.empty()) {
            const uint8_t * ip = s.idx_pool_full.data();
            for (int a = 0; a < hp_.n_attn; ++a) {
                q_.memcpy(idx_k_pool_[a], ip, p_bytes);
                ip += p_bytes;
            }
        }
    }
    q_.wait();
    return s.pos;
}

int Qwen4Engine::stash(int src, int dst) {
    auto it = snaps_.find(src);
    if (it == snaps_.end() || it->second.pos < 0) return -1;
    q_.wait();
    Snapshot s = it->second;
    if (s.pos > 0) {
        const size_t q_bytes = (size_t) s.pos * kv_q_row_bytes_;
        const size_t s_bytes = kv16_ ? 0 : (size_t) s.pos * kv_s_row_elems_ * sizeof(sycl::half);
        s.kv_full.resize((size_t) hp_.n_attn * hp_.n_head_kv * 2 * (q_bytes + s_bytes));
        uint8_t * p = s.kv_full.data();
        for (int a = 0; a < hp_.n_attn; ++a) {
            for (int hk = 0; hk < hp_.n_head_kv; ++hk) {
                q_.memcpy(p, k_q_[a] + (size_t) hk * n_ctx_ * kv_q_row_bytes_, q_bytes); p += q_bytes;
                q_.memcpy(p, v_q_[a] + (size_t) hk * n_ctx_ * kv_q_row_bytes_, q_bytes); p += q_bytes;
                if (!kv16_) {
                    q_.memcpy(p, k_s_[a] + (size_t) hk * n_ctx_ * kv_s_row_elems_, s_bytes); p += s_bytes;
                    q_.memcpy(p, v_s_[a] + (size_t) hk * n_ctx_ * kv_s_row_elems_, s_bytes); p += s_bytes;
                }
            }
        }
        const int n_pools = s.pos / std::max(1, hp_.kpool);
        const size_t p_bytes = (size_t) n_pools * hp_.idx_head_dim * sizeof(sycl::half);
        if (p_bytes > 0) {
            s.idx_pool_full.resize((size_t) hp_.n_attn * p_bytes);
            uint8_t * ip = s.idx_pool_full.data();
            for (int a = 0; a < hp_.n_attn; ++a) {
                q_.memcpy(ip, idx_k_pool_[a], p_bytes);
                ip += p_bytes;
            }
        }
        q_.wait();
    }
    snaps_[dst] = std::move(s);
    return 0;
}

int Qwen4Engine::drop(int id) {
    snaps_.erase(id);
    return 0;
}

}  // namespace ink

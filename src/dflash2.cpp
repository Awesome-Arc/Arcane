// Native DFlash2 drafter (see dflash2.h). The forward pass follows SGLang's DFlash2DraftModel (python/sglang/srt/models
// /dflash.py) with the Inkling patch of the model card: target-embedding (with its norm) block inputs, explicit taps
// [5, 23, 41, 48], softcap after the selector correction, candidates limited to the text vocabulary.
#include "dflash2.h"

#include "device.h"
#include "draft_kernels.h"
#include "kernels.h"
#include "quant.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace ink {

namespace {

// ---------------------------------------------------------------------------------------------------
// loading

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off = 0, end = 0;
};

// The safetensors header is flat JSON: {"name": {"dtype": "...", "shape": [...], "data_offsets": [a, b]}, ...}
std::map<std::string, StTensor> parse_st_header(const std::string & h) {
    std::map<std::string, StTensor> out;
    size_t i = 0;
    auto skip = [&] { while (i < h.size() && (isspace((unsigned char) h[i]) || h[i] == ',' || h[i] == ':')) ++i; };
    auto str = [&] {
        skip();
        if (h[i] != '"') throw std::runtime_error("safetensors header: expected a string");
        const size_t j = h.find('"', i + 1);
        std::string s = h.substr(i + 1, j - i - 1);
        i = j + 1;
        return s;
    };
    auto nums = [&] {
        skip();
        std::vector<int64_t> v;
        if (h[i] != '[') throw std::runtime_error("safetensors header: expected a list");
        ++i;
        while (true) {
            skip();
            if (h[i] == ']') { ++i; break; }
            size_t n = 0;
            v.push_back(std::stoll(h.substr(i), &n));
            i += n;
        }
        return v;
    };
    skip();
    if (h[i] != '{') throw std::runtime_error("safetensors header: not an object");
    ++i;
    while (true) {
        skip();
        if (h[i] == '}') break;
        const std::string name = str();
        skip();
        if (h[i] != '{') throw std::runtime_error("safetensors header: bad entry");
        ++i;
        StTensor t;
        while (true) {
            skip();
            if (h[i] == '}') { ++i; break; }
            const std::string k = str();
            if (k == "dtype") t.dtype = str();
            else if (k == "shape") t.shape = nums();
            else if (k == "data_offsets") {
                auto v = nums();
                t.off = (size_t) v.at(0);
                t.end = (size_t) v.at(1);
            } else {  // __metadata__ values: skip a string or an object
                skip();
                if (h[i] == '"') str();
                else if (h[i] == '{') {
                    int depth = 0;
                    do {
                        if (h[i] == '{') ++depth;
                        if (h[i] == '}') --depth;
                        ++i;
                    } while (depth > 0);
                }
            }
        }
        if (name != "__metadata__") out[name] = t;
    }
    return out;
}

double cfg_num(const std::string & cfg, const std::string & key) {
    const size_t k = cfg.find("\"" + key + "\"");
    if (k == std::string::npos) throw std::runtime_error("dflash2 config.json: missing " + key);
    size_t i = cfg.find(':', k) + 1;
    while (isspace((unsigned char) cfg[i])) ++i;
    return std::stod(cfg.substr(i));
}

inline float bf16f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f16bits(float v) {
    sycl::half h(v);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// Round a BF16 [rows][cols] matrix to the drafter layout. Q4: d = (signed max) / -8, q = round(x / d) + 8 in [0, 15]
// (the GGUF Q4_0 rule), values j and j + 16 of a block share byte j (low, high nibble). Q8: d = absmax / 127.
void quantize_rows(const uint16_t * src, int64_t rows, int64_t cols, bool q4, uint8_t * vals, uint8_t * scales) {
    const int64_t nb = cols / 32;
    const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned w = 0; w < nt; ++w)
        th.emplace_back([=] {
            for (int64_t r = w; r < rows; r += nt) {
                const uint16_t * s = src + r * cols;
                for (int64_t b = 0; b < nb; ++b) {
                    float x[32], amax = 0.0f, mx = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        x[j] = bf16f(s[b * 32 + j]);
                        if (std::fabs(x[j]) > amax) {
                            amax = std::fabs(x[j]);
                            mx = x[j];
                        }
                    }
                    uint16_t * sc = (uint16_t *) scales + r * nb + b;
                    if (q4) {
                        const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                        *sc = f16bits(d);
                        uint8_t * v = vals + r * (cols / 2) + b * 16;
                        for (int j = 0; j < 16; ++j) {
                            const int lo = std::clamp((int) std::lrint(x[j] * id) + 8, 0, 15);
                            const int hi = std::clamp((int) std::lrint(x[j + 16] * id) + 8, 0, 15);
                            v[j] = (uint8_t) (lo | (hi << 4));
                        }
                    } else {
                        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                        *sc = f16bits(d);
                        int8_t * v = (int8_t *) vals + r * cols + b * 32;
                        for (int j = 0; j < 32; ++j) v[j] = (int8_t) std::clamp((int) std::lrint(x[j] * id), -127, 127);
                    }
                }
            }
        });
    for (auto & t : th) t.join();
}

// ---------------------------------------------------------------------------------------------------
// kernels

// int8 blocks of 32 for the drafter matmuls: xq, scale xd, and the integer sum of the block xs (the Q4 offset term).
void k_df_quant(sycl::queue & q, const float * x, size_t xstride, int cols, int max_tok, const int32_t * ntokp,
                int8_t * xq, float * xd, float * xs) {
    const int nblk = cols / 32;
    const size_t nsg = (size_t) max_tok * nblk;
    q.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int tok = (int) (gid / nblk), b = (int) (gid % nblk), lane = (int) sg.get_local_id()[0];
        if (ntokp && tok >= *ntokp) return;
        const float * row = x + (size_t) tok * xstride + (size_t) b * 32;
        const float v0 = row[2 * lane], v1 = row[2 * lane + 1];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        const int q0 = (int) sycl::rint(v0 * id), q1 = (int) sycl::rint(v1 * id);
        const int qs = sycl::reduce_over_group(sg, q0 + q1, sycl::plus<int>());
        int8_t * dst = xq + ((size_t) tok * cols + (size_t) b * 32);
        dst[2 * lane] = (int8_t) q0;
        dst[2 * lane + 1] = (int8_t) q1;
        if (lane == 0) {
            xd[(size_t) tok * nblk + b] = d;
            xs[(size_t) tok * nblk + b] = (float) qs;
        }
    });
}

// one block of 32 weights as 8 int32 words of 4 signed/unsigned int8 values (Q4: unsigned 0..15, offset 8 applied later)
template <bool Q4> inline void df_unpack(const uint8_t * wp, int32_t w[8]) {
    if constexpr (Q4) {
        const sycl::uint4 w4 = *(const sycl::uint4 *) wp;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = (int32_t) (w4[i] & 0x0F0F0F0Fu);
            w[4 + i] = (int32_t) ((w4[i] >> 4) & 0x0F0F0F0Fu);
        }
    } else {
        const sycl::int4 * p = (const sycl::int4 *) wp;
        const sycl::int4 a = p[0], b = p[1];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = a[i];
            w[4 + i] = b[i];
        }
    }
}
inline int32_t df_dot8(const int32_t w[8], const int8_t * xp) {
    const sycl::int4 * xv = (const sycl::int4 *) xp;
    const sycl::int4 x0 = xv[0], x1 = xv[1];
    int32_t s = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s = dp4a(w[i], x0[i], s);
    #pragma unroll
    for (int i = 0; i < 4; ++i) s = dp4a(w[4 + i], x1[i], s);
    return s;
}

// y[tok][r] = W[r] . x[tok] for tok < ntok (<= MM); a sub-group per row, lanes over 32-blocks.
template <int MM, bool Q4>
void k_df_mv(sycl::queue & q, DfMat w, const int8_t * xq, const float * xd, const float * xs, const int32_t * ntokp,
             float * y, size_t ys) {
    const int cols = w.cols, rows = w.rows, nblk = cols / 32;
    const size_t vrb = Q4 ? (size_t) cols / 2 : (size_t) cols;
    q.parallel_for(sycl::nd_range<1>(((size_t) rows + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (r >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const int ntok = ntokp ? *ntokp : MM;
        const uint8_t * wp = w.p + (size_t) r * vrb;
        const uint8_t * ws = w.s + (size_t) r * nblk * 2;
        float acc[MM];
        #pragma unroll
        for (int m = 0; m < MM; ++m) acc[m] = 0.0f;
        for (int ib = lane; ib < nblk; ib += SG) {
            const float d = q::f16(ws + (size_t) ib * 2);
            int32_t wv[8];
            df_unpack<Q4>(wp + (size_t) ib * (Q4 ? 16 : 32), wv);
            #pragma unroll
            for (int m = 0; m < MM; ++m) {
                const size_t bi = (size_t) m * nblk + ib;
                const float s = (float) df_dot8(wv, xq + (size_t) m * cols + (size_t) ib * 32);
                acc[m] += d * xd[bi] * (Q4 ? s - 8.0f * xs[bi] : s);
            }
        }
        #pragma unroll
        for (int m = 0; m < MM; ++m) {
            const float v = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0 && m < ntok) y[(size_t) m * ys + r] = v;
        }
    });
}

// The same with RR rows per sub-group: a lane unpacks the RR rows' block once, then walks the tokens, loading each
// token's activations once for all RR rows (the one-row kernel reloaded the 8 tokens' activations per 16 bytes of
// weights: ~20x the weight traffic through the caches).
template <int MM, bool Q4, int RR>
void k_df_mvr(sycl::queue & q, DfMat w, const int8_t * xq, const float * xd, const float * xs, const int32_t * ntokp,
              float * y, size_t ys) {
    const int cols = w.cols, rows = w.rows, nblk = cols / 32;
    const size_t vrb = Q4 ? (size_t) cols / 2 : (size_t) cols;
    const size_t groups = ((size_t) rows + RPG * RR - 1) / (RPG * RR);
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r0 = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]) * RR;
        if (r0 >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const int ntok = ntokp ? *ntokp : MM;
        float acc[RR][MM];
        #pragma unroll
        for (int r = 0; r < RR; ++r)
            #pragma unroll
            for (int m = 0; m < MM; ++m) acc[r][m] = 0.0f;
        for (int ib = lane; ib < nblk; ib += SG) {
            int32_t wv[RR][8];
            float d[RR];
            #pragma unroll
            for (int r = 0; r < RR; ++r) {
                const int rr = sycl::min(r0 + r, rows - 1);
                df_unpack<Q4>(w.p + (size_t) rr * vrb + (size_t) ib * (Q4 ? 16 : 32), wv[r]);
                d[r] = q::f16(w.s + ((size_t) rr * nblk + ib) * 2);
            }
            #pragma unroll
            for (int m = 0; m < MM; ++m) {
                const size_t bi = (size_t) m * nblk + ib;
                const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                const sycl::int4 x0 = xv[0], x1 = xv[1];
                const float sx = xd[bi], off = Q4 ? 8.0f * xs[bi] : 0.0f;
                #pragma unroll
                for (int r = 0; r < RR; ++r) {
                    int32_t sacc = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sacc = dp4a(wv[r][i], x0[i], sacc);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sacc = dp4a(wv[r][4 + i], x1[i], sacc);
                    acc[r][m] += d[r] * sx * ((float) sacc - off);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RR; ++r)
            #pragma unroll
            for (int m = 0; m < MM; ++m) {
                const float v = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0 && m < ntok && r0 + r < rows) y[(size_t) m * ys + r0 + r] = v;
            }
    });
}

// act[tok][r] = silu(gate[r] . x) * (up[r] . x)
template <int MM, bool Q4>
void k_df_gu(sycl::queue & q, DfMat wg, DfMat wu, const int8_t * xq, const float * xd, const float * xs, float * act) {
    const int cols = wg.cols, rows = wg.rows, nblk = cols / 32;
    const size_t vrb = Q4 ? (size_t) cols / 2 : (size_t) cols;
    q.parallel_for(sycl::nd_range<1>(((size_t) rows + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (r >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const uint8_t * gp = wg.p + (size_t) r * vrb, * up = wu.p + (size_t) r * vrb;
        const uint8_t * gs = wg.s + (size_t) r * nblk * 2, * us = wu.s + (size_t) r * nblk * 2;
        float ag[MM], au[MM];
        #pragma unroll
        for (int m = 0; m < MM; ++m) ag[m] = au[m] = 0.0f;
        for (int ib = lane; ib < nblk; ib += SG) {
            const float dg = q::f16(gs + (size_t) ib * 2), du = q::f16(us + (size_t) ib * 2);
            int32_t g8[8], u8[8];
            df_unpack<Q4>(gp + (size_t) ib * (Q4 ? 16 : 32), g8);
            df_unpack<Q4>(up + (size_t) ib * (Q4 ? 16 : 32), u8);
            #pragma unroll
            for (int m = 0; m < MM; ++m) {
                const size_t bi = (size_t) m * nblk + ib;
                const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                const sycl::int4 x0 = xv[0], x1 = xv[1];
                int32_t sg_ = 0, su = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sg_ = dp4a(g8[i], x0[i], sg_);
                    su = dp4a(u8[i], x0[i], su);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sg_ = dp4a(g8[4 + i], x1[i], sg_);
                    su = dp4a(u8[4 + i], x1[i], su);
                }
                const float sc = xd[bi], off = Q4 ? 8.0f * xs[bi] : 0.0f;
                ag[m] += dg * sc * ((float) sg_ - off);
                au[m] += du * sc * ((float) su - off);
            }
        }
        #pragma unroll
        for (int m = 0; m < MM; ++m) {
            const float vg = sycl::reduce_over_group(sg, ag[m], sycl::plus<float>());
            const float vu = sycl::reduce_over_group(sg, au[m], sycl::plus<float>());
            if (lane == 0) act[(size_t) m * rows + r] = siluf(vg) * vu;
        }
    });
}

// The target LM head (Q4_KR) for K draft rows: RR rows per sub-group, lanes over 64-value groups (coalesced 32-byte
// loads within a row), so each activation block loaded serves RR rows. 4 rows: 1.46 ms for 7 rows (a lane per row:
// 2.27; a lane per group, one row per sub-group: 2.73).
template <int K, int RR>
void k_df_head_rr(sycl::queue & q, WRef w, const int8_t * xq, const float * xd, const float * xsum, int rows, float * y) {
    constexpr int nblk = D / 32, ngrp = nblk / 2;
    const size_t groups = ((size_t) rows + RPG * RR - 1) / (RPG * RR);
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r0 = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]) * RR;
        if (r0 >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        float acc[RR][K];
        #pragma unroll
        for (int r = 0; r < RR; ++r)
            #pragma unroll
            for (int m = 0; m < K; ++m) acc[r][m] = 0.0f;
        for (int g = lane; g < ngrp; g += SG) {
            const int ib0 = 2 * g, ib1 = 2 * g + 1;
            int32_t lo[RR][8], hi[RR][8];
            float s0[RR], m0[RR], s1[RR], m1[RR];
            #pragma unroll
            for (int r = 0; r < RR; ++r) {
                const size_t rr = (size_t) sycl::min(r0 + r, rows - 1);
                const uint8_t * rp = w.p + rr * w.rb + (size_t) g * 32;
                const sycl::uint4 a4 = *(const sycl::uint4 *) rp, b4 = *(const sycl::uint4 *) (rp + 16);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    lo[r][k] = (int32_t) (a4[k] & 0x0F0F0F0Fu);
                    lo[r][4 + k] = (int32_t) (b4[k] & 0x0F0F0F0Fu);
                    hi[r][k] = (int32_t) ((a4[k] >> 4) & 0x0F0F0F0Fu);
                    hi[r][4 + k] = (int32_t) ((b4[k] >> 4) & 0x0F0F0F0Fu);
                }
                const uint8_t * ra = w.a + rr * w.arb, * ra2 = w.a2 + rr * w.arb2;
                const uint16_t dd = q::rd16(ra2 + (ib0 / 8) * 4), dm = q::rd16(ra2 + (ib0 / 8) * 4 + 2);
                const float fd = q::f16((const uint8_t *) &dd), fm = q::f16((const uint8_t *) &dm);
                s0[r] = fd * (float) ra[2 * ib0];
                m0[r] = -fm * (float) ra[2 * ib0 + 1];
                s1[r] = fd * (float) ra[2 * ib1];
                m1[r] = -fm * (float) ra[2 * ib1 + 1];
            }
            #pragma unroll
            for (int m = 0; m < K; ++m) {
                const int b0 = m * nblk + ib0;
                const int8_t * xp = xq + (size_t) m * D;
                const float xd0 = xd[b0], xd1 = xd[b0 + 1], xs0 = xsum[b0], xs1 = xsum[b0 + 1];
                #pragma unroll
                for (int r = 0; r < RR; ++r) {
                    const float v0 = (float) df_dot8(lo[r], xp + (size_t) ib0 * 32);
                    const float v1 = (float) df_dot8(hi[r], xp + (size_t) ib1 * 32);
                    acc[r][m] += s0[r] * xd0 * v0 + m0[r] * xs0 + s1[r] * xd1 * v1 + m1[r] * xs1;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RR; ++r)
            #pragma unroll
            for (int m = 0; m < K; ++m) {
                const float v = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0 && r0 + r < rows) y[(size_t) m * rows + r0 + r] = v;
            }
    });
}

// gate/up with RR output rows per sub-group (2 RR weight rows): each activation block loaded serves them all
// (2 rows: 0.46 ms a draft, one row: 0.59)
template <int MM, bool Q4, int RR>
void k_df_gur(sycl::queue & q, DfMat wg, DfMat wu, const int8_t * xq, const float * xd, const float * xs, float * act) {
    const int cols = wg.cols, rows = wg.rows, nblk = cols / 32;
    const size_t vrb = Q4 ? (size_t) cols / 2 : (size_t) cols;
    const size_t groups = ((size_t) rows + RPG * RR - 1) / (RPG * RR);
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r0 = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]) * RR;
        if (r0 >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        float ag[RR][MM], au[RR][MM];
        #pragma unroll
        for (int r = 0; r < RR; ++r)
            #pragma unroll
            for (int m = 0; m < MM; ++m) ag[r][m] = au[r][m] = 0.0f;
        for (int ib = lane; ib < nblk; ib += SG) {
            int32_t g8[RR][8], u8[RR][8];
            float dg[RR], du[RR];
            #pragma unroll
            for (int r = 0; r < RR; ++r) {
                const size_t rr = (size_t) sycl::min(r0 + r, rows - 1);
                df_unpack<Q4>(wg.p + rr * vrb + (size_t) ib * (Q4 ? 16 : 32), g8[r]);
                df_unpack<Q4>(wu.p + rr * vrb + (size_t) ib * (Q4 ? 16 : 32), u8[r]);
                dg[r] = q::f16(wg.s + (rr * nblk + ib) * 2);
                du[r] = q::f16(wu.s + (rr * nblk + ib) * 2);
            }
            #pragma unroll
            for (int m = 0; m < MM; ++m) {
                const size_t bi = (size_t) m * nblk + ib;
                const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) m * cols + (size_t) ib * 32);
                const sycl::int4 x0 = xv[0], x1 = xv[1];
                const float sx = xd[bi], off = Q4 ? 8.0f * xs[bi] : 0.0f;
                #pragma unroll
                for (int r = 0; r < RR; ++r) {
                    int32_t sg_ = 0, su = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sg_ = dp4a(g8[r][i], x0[i], sg_);
                        su = dp4a(u8[r][i], x0[i], su);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sg_ = dp4a(g8[r][4 + i], x1[i], sg_);
                        su = dp4a(u8[r][4 + i], x1[i], su);
                    }
                    ag[r][m] += dg[r] * sx * ((float) sg_ - off);
                    au[r][m] += du[r] * sx * ((float) su - off);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RR; ++r)
            #pragma unroll
            for (int m = 0; m < MM; ++m) {
                const float vg = sycl::reduce_over_group(sg, ag[r][m], sycl::plus<float>());
                const float vu = sycl::reduce_over_group(sg, au[r][m], sycl::plus<float>());
                if (lane == 0 && r0 + r < rows) act[(size_t) m * rows + r0 + r] = siluf(vg) * vu;
            }
    });
}

// the block inputs: RMSNorm(target embedding) * target token_embd_norm for ids[0..M)
void k_df_embed(sycl::queue & q, WRef embd, uint32_t type, const float * tok_norm, const int32_t * ids, float * x, float eps) {
    q.parallel_for(sycl::nd_range<1>((size_t) 8 * WG, WG), [=](sycl::nd_item<1> it) {
        const int m = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const uint8_t * row = embd.p + (size_t) ids[m] * embd.rb;
        const q::BlockShape bs = q::shape(type);
        float v[32];
        float ss = 0.0f;
        const bool mine = l < D / 32;
        if (mine) {
            const int c0 = l * 32;
            q::decode32(type, row + (size_t) (c0 / bs.elems) * bs.bytes, (c0 % bs.elems) / 32, v);
            for (int j = 0; j < 32; ++j) ss += v[j] * v[j];
        }
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = 1.0f / sycl::sqrt(ss / D + eps);
        if (mine)
            for (int j = 0; j < 32; ++j) x[(size_t) m * D + l * 32 + j] = v[j] * r * tok_norm[l * 32 + j];
    });
}

// grouped dynamic depthwise conv across the block: out[m][c] = sum_tap (base[side][tap][c] + cf[m][side][tap][c / G]) *
// in[m - tap][c] (zero before the block start)
void k_df_conv(sycl::queue & q, const float * in, const float * cf, const float * base, int side, int taps, int groups,
               int gsize, float * out) {
    const int cfw = 2 * taps * groups;
    q.parallel_for(sycl::range<2>(8, D), [=](sycl::id<2> id) {
        const int m = (int) id[0], c = (int) id[1], g = c / gsize;
        float acc = 0.0f;
        for (int tap = 0; tap < taps; ++tap) {
            if (m - tap < 0) break;
            const float coef = base[(size_t) (side * taps + tap) * D + c] + cf[(size_t) m * cfw + (side * taps + tap) * groups + g];
            acc += coef * in[(size_t) (m - tap) * D + c];
        }
        out[(size_t) m * D + c] = acc;
    });
}

// per-head RMSNorm + NeoX RoPE: Q -> qf, K -> kblk; V -> vblk. qkv rows are [Q (nh HD) | K (nkv HD) | V (nkv HD)].
void k_df_qkv_post(sycl::queue & q, const float * qkv, const float * qnw, const float * knw, const float * inv_freq,
                   const int32_t * pos0p, float * qf, float * kblk, float * vblk, int nh, int nkv, float eps) {
    const int groups = nh + 2 * nkv;
    const size_t PJ = (size_t) (nh + 2 * nkv) * HD;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sx(HD, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) 8 * groups * HD, HD), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int gg = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int u = gg / groups, g = gg % groups;
            const float * pr = qkv + (size_t) u * PJ;
            if (g >= nh + nkv) {
                const int kh = g - nh - nkv;
                vblk[((size_t) u * nkv + kh) * HD + t] = pr[(size_t) (nh + nkv) * HD + kh * HD + t];
                return;
            }
            const bool isq = g < nh;
            const float v = isq ? pr[(size_t) g * HD + t] : pr[(size_t) nh * HD + (g - nh) * HD + t];
            const float ss = sycl::reduce_over_group(grp, v * v, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(ss / HD + eps);
            sx[t] = v * r * (isq ? qnw[t] : knw[t]);
            sycl::group_barrier(grp);
            const int j = t & 63;
            const float ang = (float) (*pos0p + u) * inv_freq[j];
            const float cs = sycl::cos(ang), sn = sycl::sin(ang);
            const float x0 = sx[j], x1 = sx[j + 64];
            const float o = (t < 64) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
            if (isq) qf[((size_t) u * nh + g) * HD + t] = o;
            else kblk[((size_t) u * nkv + (g - nh)) * HD + t] = o;
        });
    });
}

// gather the 4 taps of n tokens into token-major rows [n][4 D]
void k_df_concat(sycl::queue & q, const float * feats, int tap_cap, int tok_off, int n, float * out) {
    q.parallel_for(sycl::range<2>((size_t) n, 4 * D), [=](sycl::id<2> id) {
        const int t = (int) id[0], i = (int) id[1], k = i / D, c = i % D;
        out[(size_t) t * 4 * D + i] = feats[((size_t) k * tap_cap + tok_off + t) * D + c];
    });
}

// top-16 (value, id) of each logit row in two stages: TKB work-groups per row each keep their part's top 16, then one
// work-group per row merges the TKB x 16 candidates. Ties go to the lower id (argmax order).
constexpr int TKB = 256, TKW = 256;
template <int CAP> inline void tk_rounds(const sycl::group<1> & grp, int t, float (&v)[CAP], int (&id)[CAP], int32_t * oid, float * oval) {
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int bid = 0x7fffffff, bj = -1;
        #pragma unroll
        for (int j = 0; j < CAP; ++j)
            if (v[j] > bv || (v[j] == bv && id[j] < bid)) {
                bv = v[j];
                bid = id[j];
                bj = j;
            }
        const float gv = sycl::reduce_over_group(grp, bv, sycl::maximum<float>());
        const int gid = sycl::reduce_over_group(grp, bv == gv ? bid : 0x7fffffff, sycl::minimum<int>());
        if (bv == gv && bid == gid) {
            #pragma unroll
            for (int j = 0; j < CAP; ++j)
                if (j == bj) v[j] = -INFINITY;
        }
        if (t == 0) {
            oid[k] = gid;
            oval[k] = gv;
        }
    }
}
void k_df_topk16(sycl::queue & q, const float * logits, int n, int rows, int32_t * pid, float * pval, int32_t * ids, float * vals) {
    const int part = (n + TKB - 1) / TKB;
    q.parallel_for(sycl::nd_range<1>((size_t) rows * TKB * TKW, TKW), [=](sycl::nd_item<1> it) {
        const int g = (int) it.get_group(0), t = (int) it.get_local_id(0), row = g / TKB, b = g % TKB;
        const float * lr = logits + (size_t) row * n;
        float v[4];
        int id[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = b * part + t + j * TKW;
            const bool ok = t + j * TKW < part && i < n;
            v[j] = ok ? lr[i] : -INFINITY;
            id[j] = ok ? i : 0x7fffffff;
        }
        // parts are <= 4 * TKW long (n <= 4 TKW TKB = 262144): each thread holds 4
        tk_rounds<4>(it.get_group(), t, v, id, pid + (size_t) g * 16, pval + (size_t) g * 16);
    });
    q.parallel_for(sycl::nd_range<1>((size_t) rows * TKW, TKW), [=](sycl::nd_item<1> it) {
        const int row = (int) it.get_group(0), t = (int) it.get_local_id(0);
        float v[16];
        int id[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int c = t + j * TKW;  // TKB * 16 = 4096 candidates
            v[j] = pval[(size_t) row * TKB * 16 + c];
            id[j] = pid[(size_t) row * TKB * 16 + c];
        }
        tk_rounds<16>(it.get_group(), t, v, id, ids + row * 16, vals + row * 16);
    });
}

// a codebook value: row id, dimension r (rank 256: 8 blocks)
template <bool Q4> inline float df_cb(const uint8_t * p, const uint8_t * s, int rank, int row, int r) {
    const int b = r / 32, j = r % 32;
    const float d = q::f16(s + ((size_t) row * (rank / 32) + b) * 2);
    if constexpr (Q4) {
        const uint8_t by = p[(size_t) row * (rank / 2) + b * 16 + (j & 15)];
        return d * (float) ((j < 16 ? (by & 15) : (by >> 4)) - 8);
    } else {
        return d * (float) (int8_t) p[(size_t) row * rank + r];
    }
}

// scores[e][p][c] = softcap(unary[e][c] + <A[pred(e, p)] * hp[e], B[cand[e][c]]>), pred(0, .) = anchor, else cand[e - 1][p]
template <bool Q4>
void k_df_select(sycl::queue & q, int K, const int32_t * cid, const float * cval, const float * hpj, const int32_t * anchor, DfMat pa,
                 DfMat pb, int rank, float cap, float * scores) {
    q.parallel_for(sycl::nd_range<1>((size_t) K * 256, 256), [=](sycl::nd_item<1> it) {
        const int e = (int) it.get_group(0), t = (int) it.get_local_id(0), p = t / 16, c = t % 16;
        const int pred = e == 0 ? *anchor : cid[(e - 1) * 16 + p];
        const int succ = cid[e * 16 + c];
        const float * h = hpj + (size_t) e * rank;
        float dot = 0.0f;
        for (int r = 0; r < rank; ++r) dot += df_cb<Q4>(pa.p, pa.s, rank, pred, r) * h[r] * df_cb<Q4>(pb.p, pb.s, rank, succ, r);
        const float x = cval[e * 16 + c] + dot;
        scores[(size_t) (e * 16 + p) * 16 + c] = cap * sycl::tanh(x / cap);
    });
}

// greedy walk: slot 0 from the anchor row, then each slot's row is the previous pick
// also conf[e]: the selector's probability of the pick (softmax of its row at temperature 1)
void k_df_walk(sycl::queue & q, int K, const float * scores, const int32_t * cid, int32_t * out, float * conf) {
    q.single_task([=] {
        int idx = 0;
        for (int e = 0; e < K; ++e) {
            const float * row = scores + (size_t) (e * 16 + (e == 0 ? 0 : idx)) * 16;
            int b = 0;
            for (int c = 1; c < 16; ++c)
                if (row[c] > row[b]) b = c;
            float z = 0.0f;
            for (int c = 0; c < 16; ++c) z += sycl::exp(row[c] - row[b]);
            idx = b;
            out[e] = cid[e * 16 + idx];
            conf[e] = 1.0f / z;
        }
    });
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Dflash2Model

Dflash2Model::Dflash2Model(sycl::queue & q, const std::string & dir, const Model & target, int bits) : q_(q) {
    if (const char * e = getenv("INK_DFLASH2_BITS")) bits = atoi(e);
    if (bits != 4 && bits != 8) throw std::runtime_error("dflash2: bits must be 4 or 8");
    const bool q4 = bits == 4;
    std::ifstream cf(dir + "/config.json");
    if (!cf) throw std::runtime_error("dflash2: no config.json in " + dir);
    std::stringstream ss;
    ss << cf.rdbuf();
    const std::string cfg = ss.str();
    if (cfg.find("DFlash2DraftModel") == std::string::npos) throw std::runtime_error("dflash2: config.json is not a DFlash2DraftModel");
    if (cfg.find("after_correction") == std::string::npos) throw std::runtime_error("dflash2: expected selector_softcap_mode after_correction");
    hp.n_embd = (int) cfg_num(cfg, "hidden_size");
    hp.n_ff = (int) cfg_num(cfg, "intermediate_size");
    hp.n_layer = (int) cfg_num(cfg, "num_hidden_layers");
    hp.n_head = (int) cfg_num(cfg, "num_attention_heads");
    hp.n_head_kv = (int) cfg_num(cfg, "num_key_value_heads");
    hp.head_dim = (int) cfg_num(cfg, "head_dim");
    hp.block = (int) cfg_num(cfg, "block_size");
    hp.window = (int) cfg_num(cfg, "sliding_window");
    hp.conv_taps = (int) cfg_num(cfg, "conv_kernel_size");
    hp.conv_group = (int) cfg_num(cfg, "conv_group_size");
    hp.rank = (int) cfg_num(cfg, "selector_rank");
    hp.top_k = (int) cfg_num(cfg, "selector_top_k");
    hp.mask_token = (int) cfg_num(cfg, "mask_token_id");
    hp.eps = (float) cfg_num(cfg, "rms_norm_eps");
    hp.rope_theta = (float) cfg_num(cfg, "rope_theta");
    hp.softcap = (float) cfg_num(cfg, "final_logit_softcapping");
    hp.n_vocab = target.hp.n_vocab;
    if (hp.n_embd != D || hp.n_embd != target.hp.n_embd || hp.head_dim != HD || hp.block != 8 || hp.top_k != 16 ||
        hp.rank != 256 || hp.conv_taps < 1 || hp.n_head % hp.n_head_kv || hp.n_head / hp.n_head_kv != 4)
        throw std::runtime_error("dflash2: unsupported configuration (expected the Inkling 2 Mini DFlash2 draft)");
    if (cfg.find("\"target_layer_ids\"") == std::string::npos) throw std::runtime_error("dflash2: config has no target_layer_ids");
    {
        const size_t k = cfg.find("\"target_layer_ids\"");
        const std::string ids = cfg.substr(cfg.find('[', k), cfg.find(']', k) - cfg.find('[', k) + 1);
        std::string compact;
        for (char ch : ids)
            if (!isspace((unsigned char) ch)) compact += ch;
        if (compact != "[5,23,41,48]") throw std::runtime_error("dflash2: expected target_layer_ids [5, 23, 41, 48], got " + compact);
    }

    const std::string path = dir + "/model.safetensors";
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("dflash2: cannot open " + path);
    struct stat st{};
    fstat(fd, &st);
    const size_t fsize = (size_t) st.st_size;
    const uint8_t * map = (const uint8_t *) mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("dflash2: mmap failed");
    uint64_t hlen = 0;
    std::memcpy(&hlen, map, 8);
    const auto T = parse_st_header(std::string((const char *) map + 8, hlen));
    const uint8_t * data = map + 8 + hlen;

    auto get = [&](const std::string & n) -> const StTensor & {
        auto it = T.find(n);
        if (it == T.end()) throw std::runtime_error("dflash2: missing tensor " + n);
        if (it->second.dtype != "BF16") throw std::runtime_error("dflash2: " + n + " is not BF16");
        return it->second;
    };
    // size check before allocating
    uint64_t need = 0;
    for (const auto & [n, t] : T) {
        int64_t ne = 1;
        for (int64_t d : t.shape) ne *= d;
        need += t.shape.size() == 2 && t.shape[1] % 32 == 0 ? (uint64_t) ne * (q4 ? 18 : 34) / 32 : (uint64_t) ne * 4;
    }
    Model::check_fits(q_, need, "dflash2 weights");

    auto up = [&](const void * h, size_t n) {
        uint8_t * d = sycl::malloc_device<uint8_t>(n, q_);
        if (!d) throw std::runtime_error("dflash2: device allocation failed");
        allocs_.push_back(d);
        q_.memcpy(d, h, n).wait();
        weight_bytes += n;
        return d;
    };
    auto vecf = [&](const std::string & n, size_t expect) -> const float * {
        const StTensor & t = get(n);
        size_t ne = 1;
        for (int64_t d : t.shape) ne *= (size_t) d;
        if (ne != expect) throw std::runtime_error("dflash2: " + n + " has an unexpected size");
        std::vector<float> f(ne);
        const uint16_t * s = (const uint16_t *) (data + t.off);
        for (size_t i = 0; i < ne; ++i) f[i] = bf16f(s[i]);
        return (const float *) up(f.data(), ne * 4);
    };
    auto mat = [&](const std::string & n, int rows, int cols) {
        const StTensor & t = get(n);
        if (t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols)
            throw std::runtime_error("dflash2: " + n + " has an unexpected shape");
        const size_t vb = q4 ? (size_t) rows * cols / 2 : (size_t) rows * cols, sb = (size_t) rows * (cols / 32) * 2;
        std::vector<uint8_t> h(vb + sb);
        quantize_rows((const uint16_t *) (data + t.off), rows, cols, q4, h.data(), h.data() + vb);
        const uint8_t * d = up(h.data(), h.size());
        DfMat m;
        m.p = d;
        m.s = d + vb;
        m.rows = rows;
        m.cols = cols;
        m.q4 = q4;
        return m;
    };

    const int nh = hp.n_head, nkv = hp.n_head_kv, groups = D / hp.conv_group, cfr = 2 * hp.conv_taps * groups;
    const int64_t cb_rows = get("candidate_selector.predecessor_codebook").shape.at(0);
    if (cb_rows < hp.n_vocab) throw std::runtime_error("dflash2: codebooks smaller than the target vocabulary");
    fc = mat("fc.weight", D, 4 * D);
    hidden_norm = vecf("hidden_norm.weight", D);
    out_norm = vecf("norm.weight", D);
    hproj = mat("candidate_selector.hidden_projection.weight", hp.rank, D);
    pred_cb = mat("candidate_selector.predecessor_codebook", (int) cb_rows, hp.rank);
    succ_cb = mat("candidate_selector.successor_codebook", (int) cb_rows, hp.rank);
    layers.resize(hp.n_layer);
    for (int i = 0; i < hp.n_layer; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Dflash2Layer & l = layers[i];
        l.in_norm = vecf(p + "input_layernorm.weight", D);
        l.post_norm = vecf(p + "post_attention_layernorm.weight", D);
        l.q_norm = vecf(p + "self_attn.q_norm.weight", HD);
        l.k_norm = vecf(p + "self_attn.k_norm.weight", HD);
        l.attn_base = vecf(p + "attention_conv.base_kernel", (size_t) 2 * hp.conv_taps * D);
        l.mlp_base = vecf(p + "mlp_conv.base_kernel", (size_t) 2 * hp.conv_taps * D);
        l.attn_cf = mat(p + "attention_conv.kernel_projection.weight", cfr, D);
        l.mlp_cf = mat(p + "mlp_conv.kernel_projection.weight", cfr, D);
        l.q = mat(p + "self_attn.q_proj.weight", nh * HD, D);
        l.k = mat(p + "self_attn.k_proj.weight", nkv * HD, D);
        l.v = mat(p + "self_attn.v_proj.weight", nkv * HD, D);
        l.o = mat(p + "self_attn.o_proj.weight", D, nh * HD);
        l.gate = mat(p + "mlp.gate_proj.weight", hp.n_ff, D);
        l.up = mat(p + "mlp.up_proj.weight", hp.n_ff, D);
        l.down = mat(p + "mlp.down_proj.weight", D, hp.n_ff);
    }
    munmap((void *) map, fsize);
    q_.wait();
}

Dflash2Model::~Dflash2Model() {
    q_.wait();
    for (void * p : allocs_) sycl::free(p, q_);
}

// ---------------------------------------------------------------------------------------------------
// Dflash2Engine

template <typename T> T * Dflash2Engine::dev(size_t n) {
    T * p = sycl::malloc_device<T>(n, q_);
    if (!p) throw std::runtime_error("dflash2: device allocation failed");
    allocs_.push_back(p);
    return p;
}

Dflash2Engine::Dflash2Engine(sycl::queue & q, const Model & target, const Dflash2Model & dm)
    : q_(q), target_(target), dm_(dm), hp_(dm.hp) {
    const int nh = hp_.n_head, nkv = hp_.n_head_kv, kvw = nkv * HD;
    ring_ = hp_.window + 64;
    // B580, UD-Q2_K_XL, 4-bit KV (test-verify, 2026-11-28): step / check 2 / 4 / 8 at 2k and at 80k of context;
    // each depth range starts from the interpolation at its middle and then follows what is measured here
    {
        const float lo[4] = {14.75f, 23.2f, 32.6f, 52.4f}, hi[4] = {20.5f, 43.1f, 55.9f, 82.9f};
        const float mid[4] = {4096, 20480, 49152, 90000};
        for (int b = 0; b < 4; ++b) {
            const float t = std::clamp((mid[b] - 2000.0f) / 78000.0f, 0.0f, 1.2f);
            for (int c = 0; c < 4; ++c) cost_[b][c] = lo[c] + t * (hi[c] - lo[c]);
            cost_[b][DRAFT] = 6.0f;
        }
    }
    nc_ = (hp_.window + SCH - 1) / SCH;
    const size_t V = (size_t) hp_.n_vocab;
    Model::check_fits(q_, (uint64_t) ring_bytes() + 7 * V * 4 + (64ull << 20), "dflash2 state");
    for (int il = 0; il < hp_.n_layer; ++il) {
        kc_.push_back(dev<int8_t>((size_t) ring_ * kvw));
        vc_.push_back(dev<int8_t>((size_t) ring_ * kvw));
        ks_.push_back(dev<sycl::half>((size_t) ring_ * kvw / 32));
        vs_.push_back(dev<sycl::half>((size_t) ring_ * kvw / 32));
    }
    inv_freq_ = dev<float>(HD / 2);
    std::vector<float> fr(HD / 2);
    for (int j = 0; j < HD / 2; ++j) fr[j] = (float) std::pow((double) hp_.rope_theta, -2.0 * j / (double) HD);
    q_.memcpy(inv_freq_, fr.data(), fr.size() * sizeof(float));

    d_ids_ = dev<int32_t>(M);
    d_pos0_ = dev<int32_t>(1);
    d_m_ = dev<int32_t>(1);
    d_out_ = dev<int32_t>(7);
    q_.fill(d_m_, (int32_t) M, 1);
    d_conf_ = dev<float>(7);
    d_kk_ = dev<int32_t>(3);
    q_.fill(d_kk_, (int32_t) 1, 1);
    q_.fill(d_kk_ + 1, (int32_t) 3, 1);
    q_.fill(d_kk_ + 2, (int32_t) 7, 1);
    tk_id_ = dev<int32_t>((size_t) 7 * TKB * 16);
    tk_val_ = dev<float>((size_t) 7 * TKB * 16);
    std::vector<int32_t> ids(M, hp_.mask_token);
    q_.memcpy(d_ids_, ids.data(), M * 4);

    const size_t maxc = std::max<size_t>(4 * D, hp_.n_ff);
    x_ = dev<float>((size_t) M * D);
    res_ = dev<float>((size_t) M * D);
    h_ = dev<float>((size_t) M * D);
    t_ = dev<float>((size_t) M * D);
    cf_ = dev<float>((size_t) M * 2 * hp_.conv_taps * (D / hp_.conv_group));
    qkv_ = dev<float>((size_t) M * (nh + 2 * nkv) * HD);
    qf_ = dev<float>((size_t) M * nh * HD);
    kblk_ = dev<float>((size_t) M * kvw);
    vblk_ = dev<float>((size_t) M * kvw);
    part_ = dev<float>((size_t) M * nh * nc_ * (HD + 2));
    att_ = dev<float>((size_t) M * nh * HD);
    act_ = dev<float>((size_t) M * hp_.n_ff);
    xq_ = dev<int8_t>((size_t) M * maxc);
    xd_ = dev<float>((size_t) M * maxc / 32);
    xs_ = dev<float>((size_t) M * maxc / 32);
    hfin_ = dev<float>((size_t) 7 * D);
    logits_ = dev<float>(7 * V);
    lsum_ = dev<float>((size_t) 7 * D / 32);
    hpj_ = dev<float>((size_t) 7 * hp_.rank);
    cid_ = dev<int32_t>(7 * 16);
    cval_ = dev<float>(7 * 16);
    scores_ = dev<float>(7 * 16 * 16);
    inj_f_ = dev<float>((size_t) M * 4 * D);
    inj_c_ = dev<float>((size_t) M * D);
    inj_kv_ = dev<float>((size_t) M * 2 * kvw);
    q_.wait();
}

Dflash2Engine::~Dflash2Engine() {
    q_.wait();
    for (void * p : allocs_) sycl::free(p, q_);
}

size_t Dflash2Engine::ring_bytes() const {
    const size_t kvw = (size_t) hp_.n_head_kv * HD;
    return (size_t) hp_.n_layer * 2 * ((size_t) ring_ * kvw + (size_t) ring_ * kvw / 32 * sizeof(sycl::half));
}

void Dflash2Engine::mv(const DfMat & w, const int8_t * xq, const float * xd, const float * xs, float * y, size_t ys, int ntok_max,
                       const int32_t * ntokp) {
    if (w.q4 && ntok_max > 1) {  // 2 rows a sub-group: measured best (1: 1.55, 2: 1.03, 4: 1.1 ms a draft)
        k_df_mvr<8, true, 2>(q_, w, xq, xd, xs, ntokp, y, ys);
        return;
    }
    if (w.q4) {
        if (ntok_max == 1) k_df_mv<1, true>(q_, w, xq, xd, xs, ntokp, y, ys);
        else k_df_mv<8, true>(q_, w, xq, xd, xs, ntokp, y, ys);
    } else {
        if (ntok_max == 1) k_df_mv<1, false>(q_, w, xq, xd, xs, ntokp, y, ys);
        else k_df_mv<8, false>(q_, w, xq, xd, xs, ntokp, y, ys);
    }
}

void Dflash2Engine::inject(const float * feats, int tap_cap, int n, int pos0) {
    if (n <= 0) return;
    const int nkv = hp_.n_head_kv, kvw = nkv * HD;
    for (int off = 0; off < n; off += M) {
        const int cnt = std::min(M, n - off), p0 = pos0 + off;
        q_.fill(d_pos0_, (int32_t) p0, 1);
        q_.fill(d_m_, (int32_t) cnt, 1);
        k_df_concat(q_, feats, tap_cap, off, cnt, inj_f_);
        k_df_quant(q_, inj_f_, 4 * D, 4 * D, cnt, nullptr, xq_, xd_, xs_);
        mv(dm_.fc, xq_, xd_, xs_, inj_c_, D, cnt == 1 ? 1 : M, d_m_);
        k_dspark_rmsnorm<M>(q_, inj_c_, dm_.hidden_norm, x_, d_m_, 0, cnt, hp_.eps);
        k_df_quant(q_, x_, D, D, cnt, nullptr, xq_, xd_, xs_);
        for (int il = 0; il < hp_.n_layer; ++il) {
            const Dflash2Layer & L = dm_.layers[il];
            mv(L.k, xq_, xd_, xs_, inj_kv_, 2 * kvw, cnt == 1 ? 1 : M, d_m_);
            mv(L.v, xq_, xd_, xs_, inj_kv_ + kvw, 2 * kvw, cnt == 1 ? 1 : M, d_m_);
            k_dspark_kv_put_ctx(q_, inj_kv_, 0, cnt, L.k_norm, inv_freq_, d_pos0_, kc_[il], vc_[il], ks_[il], vs_[il], nkv, ring_,
                                ring_, hp_.eps, false);
        }
    }
    q_.fill(d_m_, (int32_t) M, 1);
}

void Dflash2Engine::record_draft(int K) {
    const int nh = hp_.n_head, nkv = hp_.n_head_kv, ratio = nh / nkv;
    const int taps = hp_.conv_taps, groups = D / hp_.conv_group, cfw = 2 * taps * groups;
    const size_t PJ = (size_t) (nh + 2 * nkv) * HD;
    const bool q4 = dm_.fc.q4;
    const W & emb = target_.tok_embd;
    k_df_embed(q_, wref(emb), emb.type, target_.tok_norm.f32(), d_ids_, x_, target_.hp.eps);
    q_.memcpy(res_, x_, (size_t) M * D * sizeof(float));
    for (int il = 0; il < hp_.n_layer; ++il) {
        const Dflash2Layer & L = dm_.layers[il];
        if (il > 0) k_dspark_add(q_, t_, res_, d_m_, D);  // res += previous layer output
        k_dspark_rmsnorm<M>(q_, res_, L.in_norm, h_, d_m_, 0, M, hp_.eps);
        // attention conv kernels from the attention input, then the input conv
        k_df_quant(q_, h_, D, D, M, nullptr, xq_, xd_, xs_);
        mv(L.attn_cf, xq_, xd_, xs_, cf_, cfw, M, nullptr);
        k_df_conv(q_, h_, cf_, L.attn_base, 0, taps, groups, hp_.conv_group, t_);
        k_df_quant(q_, t_, D, D, M, nullptr, xq_, xd_, xs_);
        mv(L.q, xq_, xd_, xs_, qkv_, PJ, M, nullptr);
        mv(L.k, xq_, xd_, xs_, qkv_ + (size_t) nh * HD, PJ, M, nullptr);
        mv(L.v, xq_, xd_, xs_, qkv_ + (size_t) (nh + nkv) * HD, PJ, M, nullptr);
        k_df_qkv_post(q_, qkv_, L.q_norm, L.k_norm, inv_freq_, d_pos0_, qf_, kblk_, vblk_, nh, nkv, hp_.eps);
        k_dspark_attn<SCH, M, 4>(q_, qf_, kc_[il], vc_[il], ks_[il], vs_[il], d_pos0_, d_m_, part_, nh, nkv, hp_.window, ring_,
                                 ring_, SCH, nc_, nc_, true, false);
        k_dspark_combine<M>(q_, qf_, kblk_, vblk_, part_, att_, d_pos0_, d_m_, nh, nkv, ratio, hp_.window, SCH, nc_, nc_, true);
        k_df_quant(q_, att_, (size_t) nh * HD, nh * HD, M, nullptr, xq_, xd_, xs_);
        mv(L.o, xq_, xd_, xs_, h_, D, M, nullptr);
        k_df_conv(q_, h_, cf_, L.attn_base, 1, taps, groups, hp_.conv_group, t_);
        k_dspark_add(q_, t_, res_, d_m_, D);
        k_dspark_rmsnorm<M>(q_, res_, L.post_norm, h_, d_m_, 0, M, hp_.eps);
        // MLP with its conv pair
        k_df_quant(q_, h_, D, D, M, nullptr, xq_, xd_, xs_);
        mv(L.mlp_cf, xq_, xd_, xs_, cf_, cfw, M, nullptr);
        k_df_conv(q_, h_, cf_, L.mlp_base, 0, taps, groups, hp_.conv_group, t_);
        k_df_quant(q_, t_, D, D, M, nullptr, xq_, xd_, xs_);
        if (q4) k_df_gur<M, true, 2>(q_, L.gate, L.up, xq_, xd_, xs_, act_);
        else k_df_gu<M, false>(q_, L.gate, L.up, xq_, xd_, xs_, act_);
        k_df_quant(q_, act_, hp_.n_ff, hp_.n_ff, M, nullptr, xq_, xd_, xs_);
        mv(L.down, xq_, xd_, xs_, h_, D, M, nullptr);
        k_df_conv(q_, h_, cf_, L.mlp_base, 1, taps, groups, hp_.conv_group, t_);  // layer output in t_
    }
    k_dspark_add(q_, t_, res_, d_m_, D);
    k_dspark_rmsnorm<M>(q_, res_, dm_.out_norm, hfin_, d_m_, 1, K, hp_.eps);  // rows 1..K draft slots 1..K
    // candidates: the target LM head on the K rows, top-16 each (unary logits, uncapped)
    const W & o = target_.output;
    const int32_t * dk = d_kk_ + (K == 1 ? 0 : K == 3 ? 1 : 2);
    k_dspark_quant_lm(q_, hfin_, K, dk, xq_, xd_, lsum_);
    auto head = [&](auto kc) {
        constexpr int KK = decltype(kc)::value;
        if (o.ktype == q::Q4_KR) k_df_head_rr<KK, 4>(q_, wref(o), xq_, xd_, lsum_, hp_.n_vocab, logits_);
        else
            dispatch_type(o.ktype, [&](auto tag) {
                constexpr uint32_t T = decltype(tag)::value;
                k_dspark_lm_head<T, KK, false>(q_, wref(o), xq_, xd_, lsum_, hfin_, D, hp_.n_vocab, dk, logits_);
            });
    };
    if (K == 1) head(std::integral_constant<int, 1>{});
    else if (K == 3) head(std::integral_constant<int, 3>{});
    else head(std::integral_constant<int, 7>{});
    k_df_topk16(q_, logits_, hp_.n_vocab, K, tk_id_, tk_val_, cid_, cval_);
    // selector
    k_df_quant(q_, hfin_, D, D, K, nullptr, xq_, xd_, xs_);
    if (q4) k_df_mv<8, true>(q_, dm_.hproj, xq_, xd_, xs_, dk, hpj_, hp_.rank);
    else k_df_mv<8, false>(q_, dm_.hproj, xq_, xd_, xs_, dk, hpj_, hp_.rank);
    if (q4) k_df_select<true>(q_, K, cid_, cval_, hpj_, d_ids_, dm_.pred_cb, dm_.succ_cb, hp_.rank, hp_.softcap, scores_);
    else k_df_select<false>(q_, K, cid_, cval_, hpj_, d_ids_, dm_.pred_cb, dm_.succ_cb, hp_.rank, hp_.softcap, scores_);
    k_df_walk(q_, K, scores_, cid_, d_out_, d_conf_);
}

void Dflash2Engine::draft(int last_tok, int pos0, int k, int32_t * out_toks) {
    if (k < 1 || k > 7) throw std::runtime_error("dflash2 draft: k out of range");
    const int K = k <= 1 ? 1 : k <= 3 ? 3 : 7, gi = K == 1 ? 0 : K == 3 ? 1 : 2;
    const auto t0 = std::chrono::steady_clock::now();
    q_.fill(d_ids_, (int32_t) last_tok, 1);
    q_.fill(d_pos0_, (int32_t) pos0, 1);
    if (!graph_tried_[gi]) {
        graph_tried_[gi] = true;
        try {
            namespace sx = sycl::ext::oneapi::experimental;
            sx::command_graph<sx::graph_state::modifiable> rec(q_.get_context(), q_.get_device());
            rec.begin_recording(q_);
            record_draft(K);
            rec.end_recording(q_);
            graphs_[gi] = std::make_unique<ExecGraph>(rec.finalize());
        } catch (const std::exception & e) {
            std::fprintf(stderr, "dflash2: command graph unavailable (%s)\n", e.what());
            graphs_[gi].reset();
        }
    }
    if (graphs_[gi]) q_.ext_oneapi_graph(*graphs_[gi]);
    else record_draft(K);
    int32_t out[7];
    q_.memcpy(out, d_out_, sizeof(out));
    q_.memcpy(conf_, d_conf_, sizeof(conf_)).wait();
    std::memcpy(out_toks, out, (size_t) k * sizeof(int32_t));
    last_draft_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (K == 7) note_cost(DRAFT, last_draft_ms, pos0);
}

void Dflash2Engine::save(Snapshot & s, int pos) {
    const size_t kvw = (size_t) hp_.n_head_kv * HD, vb = (size_t) ring_ * kvw, sb = vb / 32 * sizeof(sycl::half);
    s.kv.resize(ring_bytes());
    size_t o = 0;
    for (int il = 0; il < hp_.n_layer; ++il) {
        q_.memcpy(s.kv.data() + o, kc_[il], vb); o += vb;
        q_.memcpy(s.kv.data() + o, vc_[il], vb); o += vb;
        q_.memcpy(s.kv.data() + o, ks_[il], sb); o += sb;
        q_.memcpy(s.kv.data() + o, vs_[il], sb); o += sb;
    }
    q_.wait();
    s.pos = pos;
}

void Dflash2Engine::restore(const Snapshot & s) {
    if (s.kv.size() != ring_bytes()) throw std::runtime_error("dflash2 restore: invalid snapshot");
    forget();
    const size_t kvw = (size_t) hp_.n_head_kv * HD, vb = (size_t) ring_ * kvw, sb = vb / 32 * sizeof(sycl::half);
    size_t o = 0;
    for (int il = 0; il < hp_.n_layer; ++il) {
        q_.memcpy(kc_[il], s.kv.data() + o, vb); o += vb;
        q_.memcpy(vc_[il], s.kv.data() + o, vb); o += vb;
        q_.memcpy(ks_[il], s.kv.data() + o, sb); o += sb;
        q_.memcpy(vs_[il], s.kv.data() + o, sb); o += sb;
    }
    q_.wait();
}

// P(a drafted token is accepted | the earlier ones were) against the selector's confidence in it: measured on six
// temperature-1 traces (code, edit, explanation, TypeScript, refactor; UD-Q2_K_XL target, Q4 drafter), 2026-11-28;
// fitting on three and testing on the other three gave the same speed as fitting on all.
static const float kConfEdge[] = {0.0f, 0.2f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.99f};
static const float kConfAcc[] = {0.09f, 0.21f, 0.29f, 0.40f, 0.43f, 0.53f, 0.62f, 0.73f, 0.82f, 0.98f};

int Dflash2Engine::pick(int max_k, int pos) const {
    auto p = [](float c) {
        int b = 0;
        for (int i = 1; i < 10; ++i)
            if (c >= kConfEdge[i]) b = i;
        return kConfAcc[b];
    };
    const float * cost = cost_[depth_bin(pos)];
    const float d = cost[DRAFT];
    float best = 1.0f / (d + cost[STEP]);
    int bk = 0;
    const int ks[3] = {1, 3, 7};
    const Cost cs[3] = {CHECK2, CHECK4, CHECK8};
    for (int j = 0; j < 3; ++j) {
        if (ks[j] > max_k) break;
        float e = 1.0f, pr = 1.0f;
        for (int i = 0; i < ks[j]; ++i) {
            pr *= p(conf_[i]);
            e += pr;
        }
        const float v = e / (d + cost[cs[j]]);
        if (v > best) {
            best = v;
            bk = ks[j];
        }
    }
    return bk;
}

void Dflash2Engine::note_cost(Cost c, float ms, int pos) {
    float & v = cost_[depth_bin(pos)][c];
    // 10% per sample, each sample clamped to [0.5, 1.5] x the estimate: one slow call (a graph rebuild, a stash, the
    // desktop) cannot make a check size look twice as dear for the next dozen decisions, a real trend still gets through
    // (2026-11-28: 25% unclamped let single 54-62 ms spikes steer the policy, 3-5% slower on replayed traces)
    if (ms > 0.0f && ms < 2000.0f) v += 0.10f * (std::clamp(ms, 0.5f * v, 1.5f * v) - v);
}

int Dflash2Engine::next_draft(int last_tok, int pos, const int32_t * recent, int n_recent, int32_t * out_toks) {
    const int off = pos - pend_pos_;  // slots of the previous draft already behind us
    if (pend_pos_ >= 0 && off >= 1 && off <= 6 && last_tok == pend_tok_[off - 1] && n_recent >= off - 1) {
        bool ok = true;
        for (int j = 1; j < off && ok; ++j) ok = recent[n_recent - off + j] == pend_tok_[j - 1];  // token at pend_pos_ + j
        if (ok) {
            const int n = 7 - off;
            for (int i = 0; i < n; ++i) {
                out_toks[i] = pend_tok_[off + i];
                conf_[i] = pend_conf_[off + i];
            }
            for (int i = n; i < 7; ++i) conf_[i] = 0.0f;
            ++n_reused;
            last_fresh_ = false;
            return n;
        }
    }
    if (skip_ > 0) {
        --skip_;
        ++n_skipped;
        pend_pos_ = -1;
        return 0;
    }
    draft(last_tok, pos, 7, out_toks);
    pend_pos_ = pos;
    std::memcpy(pend_tok_, out_toks, sizeof(pend_tok_));
    std::memcpy(pend_conf_, conf_, sizeof(pend_conf_));
    ++n_drafted;
    last_fresh_ = true;
    return 7;
}

void Dflash2Engine::note_pick(int k) {
    if (k > 0) backoff_ = 1;
    else if (last_fresh_) {  // a fresh draft not worth checking: skip the next few drafts (1, 2, 4 steps)
        skip_ = backoff_;
        backoff_ = std::min(backoff_ * 2, 4);
    }
}

}  // namespace ink

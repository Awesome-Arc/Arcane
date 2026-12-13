#include "cpu_experts.h"

#include "quant.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

namespace {

float g_ue4m3[256];  // UE4M3 scale byte -> float (halved, as q::ue4m3)
struct Init {
    Init() {
        for (int i = 0; i < 256; ++i) g_ue4m3[i] = q::ue4m3((uint8_t) i);
    }
} g_init [[maybe_unused]];

inline float h2f(const uint8_t * p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return (float) sycl::bit_cast<sycl::half>(h);
}

// x (n values) -> int8 in blocks of 32 with one scale each
void quantize(const float * x, int n, int8_t * q, float * d) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[32 * b + j]));
        const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
        d[b] = s;
        for (int j = 0; j < 32; ++j) q[32 * b + j] = (int8_t) std::lrint(x[32 * b + j] * is);
    }
}

// ---- scalar reference dots (row of the repacked layout . int8 x)

float dot_nvfp4_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 64; ++b) {
        const uint8_t * qs = v + 32 * b;
        for (int s = 0; s < 4; ++s) {
            int32_t isum = 0;
            const int8_t * x = xq + 64 * b + 16 * s;
            for (int j = 0; j < 8; ++j) {
                isum += tables::kvalues_fp4[qs[8 * s + j] & 15] * x[j];
                isum += tables::kvalues_fp4[qs[8 * s + j] >> 4] * x[8 + j];
            }
            acc += (float) isum * g_ue4m3[a[4 * b + s]] * xd[(64 * b + 16 * s) / 32];
        }
    }
    return acc;
}

float dot_q8_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const int8_t * v = (const int8_t *) (w.p + row * w.row_bytes);
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 32; ++b) {
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += v[32 * b + j] * xq[32 * b + j];
        acc += (float) isum * h2f(a + 2 * b) * xd[b];
    }
    return acc;
}

// x (n values) -> int8 in blocks of 32 with scale and float sum (sum needed by Q4_KR/Q5_KR min term)
void quantize_with_sum(const float * x, int n, int8_t * q, float * d, float * sums) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f, sum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = x[32 * b + j];
            amax = std::max(amax, std::fabs(v));
            sum += v;
        }
        const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
        d[b] = s;
        sums[b] = sum;
        for (int j = 0; j < 32; ++j) q[32 * b + j] = (int8_t) std::lrint(x[32 * b + j] * is);
    }
}

float dot_q4kr_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float * xs) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int g = 0; g < 4; ++g) {
            const uint8_t * qs = v + 128 * b + 32 * g;
            const uint8_t * sm = a + 16 * b + 4 * g;
            const float d1 = d * (float) sm[0], m1 = dmin * (float) sm[1];
            const float d2 = d * (float) sm[2], m2 = dmin * (float) sm[3];
            const int c0 = 8 * b + 2 * g, c1 = c0 + 1;
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 32; ++j) {
                s0 += (int) (qs[j] & 0xF) * xq[32 * c0 + j];
                s1 += (int) (qs[j] >> 4) * xq[32 * c1 + j];
            }
            acc += (float) s0 * d1 * xd[c0] - m1 * xs[c0] + (float) s1 * d2 * xd[c1] - m2 * xs[c1];
        }
    }
    return acc;
}

float dot_q5kr_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float * xs) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            const uint8_t * qs = v + 16 * ib;
            uint32_t qh;
            std::memcpy(&qh, a + 8 * ib, 4);
            const float dl = d * (float) a[8 * ib + 4], ml = dmin * (float) a[8 * ib + 5];
            int32_t isum = 0;
            for (int j = 0; j < 16; ++j) {
                const int q0 = (qs[j] & 0xF) | (((qh >> j) & 1u) << 4);
                const int q1 = (qs[j] >> 4) | (((qh >> (16 + j)) & 1u) << 4);
                isum += q0 * xq[32 * ib + j] + q1 * xq[32 * ib + 16 + j];
            }
            acc += (float) isum * dl * xd[ib] - ml * xs[ib];
        }
    }
    return acc;
}

float dot_q6kr_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float *) {
    const int8_t * v = (const int8_t *) (w.p + row * w.row_bytes);
    const int8_t * a = (const int8_t *) (w.aux + row * w.aux_row_bytes);
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 2 * b);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                s0 += (int) v[32 * ib + j] * xq[32 * ib + j];
                s1 += (int) v[32 * ib + 16 + j] * xq[32 * ib + 16 + j];
            }
            acc += d * xd[ib] * ((float) s0 * (float) a[2 * ib] + (float) s1 * (float) a[2 * ib + 1]);
        }
    }
    return acc;
}

float dot_q8_scalar_s(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float *) {
    return dot_q8_scalar(w, row, cols, xq, xd);
}

// ---- AVX2

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// signed int8 dot of 32 bytes -> 8 int32 (pairs summed: lanes 0-3 = bytes 0-15, lanes 4-7 = bytes 16-31)
__attribute__((target("avx2,fma"))) inline __m256i dot32(__m256i w, __m256i x) {
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}

__attribute__((target("avx2,fma"))) float dot_nvfp4_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) tables::kvalues_fp4);
    const __m256i lut = _mm256_set_m128i(lut128, lut128);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int c = 0; c < cols / 32; ++c) {  // 32 values = 2 sub-blocks of 16 = 16 bytes of nibbles
        const int b = c / 2, h = c % 2;
        const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 32 * b + 16 * h));
        const __m128i lo = _mm_and_si128(raw, m4), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        // sub-block 2h: [lo bytes 0-7, hi bytes 0-7]; sub-block 2h+1: [lo bytes 8-15, hi bytes 8-15]
        const __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
        const __m256i wv = _mm256_shuffle_epi8(lut, idx);
        const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * c));
        const __m256 f = _mm256_cvtepi32_ps(dot32(wv, xv));
        const float sa = g_ue4m3[a[4 * b + 2 * h]] * xd[c], sb = g_ue4m3[a[4 * b + 2 * h + 1]] * xd[c];
        acc = _mm256_fmadd_ps(f, _mm256_set_m128(_mm_set1_ps(sb), _mm_set1_ps(sa)), acc);
    }
    return hsum(acc);
}

__attribute__((target("avx2,fma"))) float dot_q8_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 32; ++b) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *) (v + 32 * b));
        const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * b));
        const __m256 f = _mm256_cvtepi32_ps(dot32(wv, xv));
        acc = _mm256_fmadd_ps(f, _mm256_set1_ps(h2f(a + 2 * b) * xd[b]), acc);
    }
    return hsum(acc);
}

__attribute__((target("avx2,fma"))) float dot_q8_avx2_s(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float *) {
    return dot_q8_avx2(w, row, cols, xq, xd);
}

__attribute__((target("avx2,fma"))) inline __m256i dot32_u8i8(__m256i u, __m256i x) {
    const __m256i p16 = _mm256_maddubs_epi16(u, x);
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}

__attribute__((target("avx2,fma"))) float dot_q4kr_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float * xs) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    float msum = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256((const __m256i *) (v + 128 * b + 32 * g));
            const __m256i lo = _mm256_and_si256(raw, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            const int c0 = 8 * b + 2 * g, c1 = c0 + 1;
            const __m256i x0 = _mm256_loadu_si256((const __m256i *) (xq + 32 * c0));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *) (xq + 32 * c1));
            const uint8_t * sm = a + 16 * b + 4 * g;
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32_u8i8(lo, x0)), _mm256_set1_ps(d * (float) sm[0] * xd[c0]), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32_u8i8(hi, x1)), _mm256_set1_ps(d * (float) sm[2] * xd[c1]), acc);
            msum += dmin * ((float) sm[1] * xs[c0] + (float) sm[3] * xs[c1]);
        }
    }
    return hsum(acc) - msum;
}

__attribute__((target("avx2,fma"))) float dot_q5kr_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float * xs) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i shuf = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmask = _mm256_set1_epi64x(0x8040201008040201LL);
    const __m256i bit16 = _mm256_set1_epi8(16);
    __m256 acc = _mm256_setzero_ps();
    float msum = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 16 * ib));
            const __m128i lo = _mm_and_si128(raw, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
            const __m256i q4 = _mm256_set_m128i(hi, lo);
            uint32_t qh;
            std::memcpy(&qh, a + 8 * ib, 4);
            const __m256i qhv = _mm256_shuffle_epi8(_mm256_set1_epi32((int) qh), shuf);
            const __m256i hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, bmask), bmask), bit16);
            const __m256i q5 = _mm256_or_si256(q4, hb);
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * ib));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32_u8i8(q5, xv)), _mm256_set1_ps(d * (float) a[8 * ib + 4] * xd[ib]), acc);
            msum += dmin * (float) a[8 * ib + 5] * xs[ib];
        }
    }
    return hsum(acc) - msum;
}

__attribute__((target("avx2,fma"))) float dot_q6kr_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float *) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const int8_t * a = (const int8_t *) (w.aux + row * w.aux_row_bytes);
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 2 * b);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            const __m256i wv = _mm256_loadu_si256((const __m256i *) (v + 32 * ib));
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * ib));
            const __m256 f = _mm256_cvtepi32_ps(dot32(wv, xv));
            const float s0 = d * (float) a[2 * ib] * xd[ib];
            const float s1 = d * (float) a[2 * ib + 1] * xd[ib];
            acc = _mm256_fmadd_ps(f, _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0)), acc);
        }
    }
    return hsum(acc);
}

using DotFn = float (*)(const W &, size_t, int, const int8_t *, const float *);
DotFn pick(uint32_t ktype, bool avx2) {
    if (ktype == q::NVFP4R) return avx2 ? dot_nvfp4_avx2 : dot_nvfp4_scalar;
    if (ktype == q::Q8_0R) return avx2 ? dot_q8_avx2 : dot_q8_scalar;
    throw std::runtime_error("cpu experts: unsupported format");
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
inline float hsum512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
float dot_q4kr_avx512(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float * xs) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    float msum = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int h = 0; h < 2; ++h) {
            const int g0 = 2 * h;
            const __m512i raw = _mm512_loadu_si512((const void *) (v + 128 * b + 64 * h));
            const __m512i lo = _mm512_and_si512(raw, m4);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
            const int c0 = 8 * b + 2 * g0, c1 = c0 + 1, c2 = c0 + 2, c3 = c0 + 3;
            const __m256i x0 = _mm256_loadu_si256((const __m256i *) (xq + 32 * c0));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *) (xq + 32 * c1));
            const __m256i x2 = _mm256_loadu_si256((const __m256i *) (xq + 32 * c2));
            const __m256i x3 = _mm256_loadu_si256((const __m256i *) (xq + 32 * c3));
            const __m512i x02 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x2, 1);
            const __m512i x13 = _mm512_inserti64x4(_mm512_castsi256_si512(x1), x3, 1);
            const __m512i d02 = _mm512_dpbusd_epi32(zero, lo, x02);
            const __m512i d13 = _mm512_dpbusd_epi32(zero, hi, x13);
            const uint8_t * sm = a + 16 * b + 4 * g0;
            const __m512 s02 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d * (float) sm[0] * xd[c0])),
                                                  _mm256_set1_ps(d * (float) sm[4] * xd[c2]), 1);
            const __m512 s13 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d * (float) sm[2] * xd[c1])),
                                                  _mm256_set1_ps(d * (float) sm[6] * xd[c3]), 1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d02), s02, acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d13), s13, acc);
            msum += dmin * ((float) sm[1] * xs[c0] + (float) sm[3] * xs[c1] + (float) sm[5] * xs[c2] + (float) sm[7] * xs[c3]);
        }
    }
    return hsum512(acc) - msum;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
float dot_q5kr_avx512(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float * xs) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    float msum = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int p = 0; p < 4; ++p) {
            const int ib0 = 8 * b + 2 * p, ib1 = ib0 + 1;
            const __m128i r0 = _mm_loadu_si128((const __m128i *) (v + 16 * ib0));
            const __m128i r1 = _mm_loadu_si128((const __m128i *) (v + 16 * ib1));
            const __m256i q4_0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m4), _mm_and_si128(r0, m4));
            const __m256i q4_1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m4), _mm_and_si128(r1, m4));
            const __m512i q4 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_0), q4_1, 1);
            uint32_t qh0, qh1;
            std::memcpy(&qh0, a + 8 * ib0, 4);
            std::memcpy(&qh1, a + 8 * ib1, 4);
            const __mmask64 km = (__mmask64) ((uint64_t) qh0 | ((uint64_t) qh1 << 32));
            const __m512i q5 = _mm512_or_si512(q4, _mm512_maskz_set1_epi8(km, 16));
            const __m512i xv = _mm512_loadu_si512((const void *) (xq + 32 * ib0));
            const __m512i dp = _mm512_dpbusd_epi32(zero, q5, xv);
            const __m512 sc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d * (float) a[8 * ib0 + 4] * xd[ib0])),
                                                 _mm256_set1_ps(d * (float) a[8 * ib1 + 4] * xd[ib1]), 1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sc, acc);
            msum += dmin * ((float) a[8 * ib0 + 5] * xs[ib0] + (float) a[8 * ib1 + 5] * xs[ib1]);
        }
    }
    return hsum512(acc) - msum;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
float dot_q6kr_avx512(const W & w, size_t row, int cols, const int8_t * xq, const float * xd, const float *) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const int8_t * a = (const int8_t *) (w.aux + row * w.aux_row_bytes);
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 2 * b);
        for (int p = 0; p < 4; ++p) {
            const int ib0 = 8 * b + 2 * p, ib1 = ib0 + 1;
            const __m512i wv = _mm512_loadu_si512((const void *) (v + 32 * ib0));
            const __m512i xv = _mm512_loadu_si512((const void *) (xq + 32 * ib0));
            const __mmask64 neg = _mm512_cmplt_epi8_mask(wv, zero);
            const __m512i wu = _mm512_abs_epi8(wv);
            const __m512i xs_adj = _mm512_mask_sub_epi8(xv, neg, zero, xv);
            const __m512i dp = _mm512_dpbusd_epi32(zero, wu, xs_adj);
            const __m128 sc0 = _mm_set1_ps(d * (float) a[2 * ib0] * xd[ib0]);
            const __m128 sc1 = _mm_set1_ps(d * (float) a[2 * ib0 + 1] * xd[ib0]);
            const __m128 sc2 = _mm_set1_ps(d * (float) a[2 * ib1] * xd[ib1]);
            const __m128 sc3 = _mm_set1_ps(d * (float) a[2 * ib1 + 1] * xd[ib1]);
            const __m512 sc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set_m128(sc1, sc0)),
                                                 _mm256_set_m128(sc3, sc2), 1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sc, acc);
        }
    }
    return hsum512(acc);
}

using DotSumFn = float (*)(const W &, size_t, int, const int8_t *, const float *, const float *);
DotSumFn pick_swiglu(uint32_t ktype, bool avx2, bool avx512_vnni) {
    if (avx512_vnni) {
        if (ktype == q::Q4_KR) return dot_q4kr_avx512;
        if (ktype == q::Q5_KR) return dot_q5kr_avx512;
        if (ktype == q::Q6_KR) return dot_q6kr_avx512;
    }
    if (ktype == q::Q4_KR) return avx2 ? dot_q4kr_avx2 : dot_q4kr_scalar;
    if (ktype == q::Q5_KR) return avx2 ? dot_q5kr_avx2 : dot_q5kr_scalar;
    if (ktype == q::Q6_KR) return avx2 ? dot_q6kr_avx2 : dot_q6kr_scalar;
    if (ktype == q::Q8_0R) return avx2 ? dot_q8_avx2_s : dot_q8_scalar_s;
    throw std::runtime_error("cpu experts swiglu: unsupported format " + std::to_string(ktype));
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

bool CpuExperts::supports(uint32_t ktype) { return ktype == q::NVFP4R || ktype == q::Q8_0R; }
bool CpuExperts::supports_swiglu(uint32_t ktype) {
    return ktype == q::Q4_KR || ktype == q::Q5_KR || ktype == q::Q6_KR || ktype == q::Q8_0R;
}

CpuExperts::CpuExperts(int threads) {
    avx2_ = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    avx512_vnni_ = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                   __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
                   __builtin_cpu_supports("avx512vnni");
    if (const char * e = getenv("ARCANE_CPU_AVX512"); e && atoi(e) == 0) avx512_vnni_ = false;
    if (threads <= 0) {
        if (const char * e = getenv("ARCANGEL_CPU_THREADS")) threads = atoi(e);
        if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);  // physical cores
    }
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuExperts::~CpuExperts() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto & t : workers_) t.join();
}

void CpuExperts::worker() {
    uint32_t seen = 0;  // the generation at construction: no job can have been posted before the workers exist
    while (true) {
        // spin briefly (the next job usually comes within a few ms during decode), then sleep
        int spins = 0;
        while (gen_.load(std::memory_order_acquire) == seen) {
            if (++spins < 20000) _mm_pause();
            else gen_.wait(seen);
        }
        seen = gen_.load();
        if (stop_) return;
        for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuExperts::parallel(int n, const std::function<void(int, int)> & fn) {
    job_ = fn;
    job_n_ = n;
    job_chunk_ = std::max(1, n / (threads() * 8));
    next_ = 0;
    done_ = 0;
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void CpuExperts::run(const W & gu, const float * gscale, const W & dn, const float * dscale, const float * x,
                     const int32_t * ids, const float * wts, int nu, int nff, int D, float beta, float lb, float * y) {
    const DotFn gdot = pick(gu.ktype, avx2_), ddot = pick(dn.ktype, avx2_);
    const int gcols = (int) gu.ne[0], rows_e = (int) gu.ne[1], dcols = (int) dn.ne[0];
    xq_.resize(gcols);
    xd_.resize(gcols / 32);
    quantize(x, gcols, xq_.data(), xd_.data());
    act_.resize((size_t) nu * nff);
    // gate-up with SITU: (expert k, row i) pairs
    parallel(nu * nff, [&](int b, int e) {
        for (int r = b; r < e; ++r) {
            const int k = r / nff, i = r % nff, ex = ids[k];
            if (ex < 0) {  // computed on the GPU (hot-expert cache)
                act_[r] = 0.0f;
                continue;
            }
            const float s = gscale ? gscale[ex] : 1.0f;
            const size_t r0 = (size_t) ex * rows_e;
            const float gg = gdot(gu, r0 + i, gcols, xq_.data(), xd_.data()) * s;
            const float uu = gdot(gu, r0 + nff + i, gcols, xq_.data(), xd_.data()) * s;
            const float g = beta * std::tanh(gg / beta) * sigmoid(gg);
            act_[r] = g * (lb > 0.0f ? lb * std::tanh(uu / lb) : uu);
        }
    });
    aq_.resize((size_t) nu * dcols);
    ad_.resize((size_t) nu * dcols / 32);
    for (int k = 0; k < nu; ++k) quantize(act_.data() + (size_t) k * nff, dcols, aq_.data() + (size_t) k * dcols, ad_.data() + (size_t) k * dcols / 32);
    // down: each output row sums the chosen experts
    parallel(D, [&](int b, int e) {
        for (int i = b; i < e; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < nu; ++k) {
                const int ex = ids[k];
                if (ex < 0) continue;
                acc += ddot(dn, (size_t) ex * D + i, dcols, aq_.data() + (size_t) k * dcols, ad_.data() + (size_t) k * dcols / 32) *
                       wts[k] * (dscale ? dscale[ex] : 1.0f);
            }
            y[i] = acc;
        }
    });
}

void CpuExperts::run_swiglu(const W & gu, const W & dn, const float * x, const int32_t * ids, const float * wts,
                            int nu, int nff, int D, float * y) {
    const DotSumFn gdot = pick_swiglu(gu.ktype, avx2_, avx512_vnni_);
    const DotSumFn ddot = pick_swiglu(dn.ktype, avx2_, avx512_vnni_);
    const int gcols = (int) gu.ne[0], rows_e = (int) gu.ne[1], dcols = (int) dn.ne[0];
    xq_.resize(gcols);
    xd_.resize(gcols / 32);
    xs_.resize(gcols / 32);
    quantize_with_sum(x, gcols, xq_.data(), xd_.data(), xs_.data());
    act_.resize((size_t) nu * nff);
    // Stream contiguous gate rows then contiguous up rows per chunk (avoids 720 KB stride thrashing)
    parallel(nu * nff, [&](int b, int e) {
        int r = b;
        while (r < e) {
            const int k = r / nff;
            const int ex = ids[k];
            const int seg_end = std::min(e, (k + 1) * nff);
            if (ex < 0) {
                for (int j = r; j < seg_end; ++j) act_[j] = 0.0f;
                r = seg_end;
                continue;
            }
            const size_t r0 = (size_t) ex * rows_e;
            for (int j = r; j < seg_end; ++j) {
                const int i = j - k * nff;
                const float gg = gdot(gu, r0 + i, gcols, xq_.data(), xd_.data(), xs_.data());
                act_[j] = gg * sigmoid(gg);
            }
            for (int j = r; j < seg_end; ++j) {
                const int i = j - k * nff;
                act_[j] *= gdot(gu, r0 + nff + i, gcols, xq_.data(), xd_.data(), xs_.data());
            }
            r = seg_end;
        }
    });
    aq_.resize((size_t) nu * dcols);
    ad_.resize((size_t) nu * dcols / 32);
    as_.resize((size_t) nu * dcols / 32);
    for (int k = 0; k < nu; ++k)
        quantize_with_sum(act_.data() + (size_t) k * nff, dcols, aq_.data() + (size_t) k * dcols,
                          ad_.data() + (size_t) k * dcols / 32, as_.data() + (size_t) k * dcols / 32);
    // Stream one expert contiguously across [b, e) before moving to next expert (100% L1/L2 prefetch friendly!)
    parallel(D, [&](int b, int e) {
        for (int i = b; i < e; ++i) y[i] = 0.0f;
        for (int k = 0; k < nu; ++k) {
            const int ex = ids[k];
            if (ex < 0) continue;
            const float w = wts[k];
            const int8_t * aq = aq_.data() + (size_t) k * dcols;
            const float * ad = ad_.data() + (size_t) k * dcols / 32;
            const float * as = as_.data() + (size_t) k * dcols / 32;
            const size_t base = (size_t) ex * D;
            for (int i = b; i < e; ++i) y[i] += ddot(dn, base + i, dcols, aq, ad, as) * w;
        }
    });
}

}  // namespace ink

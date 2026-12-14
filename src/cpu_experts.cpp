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

// ---------------------------------------------------------------------------------------------------
// Pure-integer Q8_K activation quantization + compact raw GGUF Q4_K / Q5_K / Q6_K CPU kernels.
// 1 float scale per 256 values + 16 int16 sub-block sums -> 1 float FMA per 256 weights, 1 contiguous
// memory stream per weight row (no 3-plane aux split, -16.5% DDR5 traffic, -2.24 GiB host RAM!).

struct alignas(64) BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
void quantize_q8_K_avx512(const float * x, int n, BlockQ8K * out) {
    const int nb = n / 256;
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + 256 * b;
        __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps();
        for (int j = 0; j < 16; j += 2) {
            m0 = _mm512_max_ps(m0, _mm512_and_ps(_mm512_loadu_ps(xb + 16 * j), vabs));
            m1 = _mm512_max_ps(m1, _mm512_and_ps(_mm512_loadu_ps(xb + 16 * (j + 1)), vabs));
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        const float d = amax / 127.0f;
        const float iscale = d > 0.0f ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        const __m512 vs = _mm512_set1_ps(iscale);
        for (int j = 0; j < 16; ++j) {
            const __m512i qi = _mm512_min_epi32(vmax, _mm512_max_epi32(vmin, _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + 16 * j), vs))));
            out[b].bsums[j] = (int16_t) _mm512_reduce_add_epi32(qi);
            _mm_storeu_si128((__m128i *) (out[b].qs + 16 * j), _mm512_cvtepi32_epi8(qi));
        }
    }
}

void quantize_q8_K(const float * x, int n, BlockQ8K * out, bool avx512) {
    if (avx512) {
        quantize_q8_K_avx512(x, n, out);
        return;
    }
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + 256 * b;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float iscale = d > 0.0f ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) {
                const int idx = 16 * j + k;
                const int q = std::clamp((int) std::lrint(xb[idx] * iscale), -127, 127);
                out[b].qs[idx] = (int8_t) q;
                sum += q;
            }
            out[b].bsums[j] = (int16_t) sum;
        }
    }
}

inline void unpack_k4_scales(const uint8_t * s, uint8_t sc[8], uint8_t m[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = s[j] & 63;
        m[j] = s[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (uint8_t) ((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4));
        m[j] = (uint8_t) ((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

// ---- Scalar fallback for raw Q4_K / Q5_K / Q6_K x Q8_K
float dot_q4k_q8k_scalar(const uint8_t * row, int nb, const BlockQ8K * xk) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 144;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        uint8_t sc[8], m[8];
        unpack_k4_scales(blk + 4, sc, m);
        int32_t msum = 0;
        for (int j = 0; j < 8; ++j) msum += (int32_t) m[j] * ((int32_t) xk[b].bsums[2 * j] + (int32_t) xk[b].bsums[2 * j + 1]);
        int32_t sumi = 0;
        const uint8_t * qs = blk + 16;
        for (int g = 0; g < 4; ++g) {
            int32_t s0 = 0, s1 = 0;
            const uint8_t * qg = qs + 32 * g;
            const int8_t * x0 = xk[b].qs + 64 * g;
            const int8_t * x1 = x0 + 32;
            for (int l = 0; l < 32; ++l) {
                s0 += (int) (qg[l] & 0x0F) * (int) x0[l];
                s1 += (int) (qg[l] >> 4) * (int) x1[l];
            }
            sumi += s0 * (int32_t) sc[2 * g] + s1 * (int32_t) sc[2 * g + 1];
        }
        sumf += xk[b].d * (d * (float) sumi - dmin * (float) msum);
    }
    return sumf;
}

float dot_q5k_q8k_scalar(const uint8_t * row, int nb, const BlockQ8K * xk) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 176;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        uint8_t sc[8], m[8];
        unpack_k4_scales(blk + 4, sc, m);
        int32_t msum = 0;
        for (int j = 0; j < 8; ++j) msum += (int32_t) m[j] * ((int32_t) xk[b].bsums[2 * j] + (int32_t) xk[b].bsums[2 * j + 1]);
        int32_t sumi = 0;
        const uint8_t * qh = blk + 16;
        const uint8_t * qs = blk + 48;
        for (int g = 0; g < 4; ++g) {
            int32_t s0 = 0, s1 = 0;
            const uint8_t * qg = qs + 32 * g;
            const int8_t * x0 = xk[b].qs + 64 * g;
            const int8_t * x1 = x0 + 32;
            const uint8_t u0 = (uint8_t) (1u << (2 * g));
            const uint8_t u1 = (uint8_t) (1u << (2 * g + 1));
            for (int l = 0; l < 32; ++l) {
                s0 += ((int) (qg[l] & 0x0F) + ((qh[l] & u0) ? 16 : 0)) * (int) x0[l];
                s1 += ((int) (qg[l] >> 4) + ((qh[l] & u1) ? 16 : 0)) * (int) x1[l];
            }
            sumi += s0 * (int32_t) sc[2 * g] + s1 * (int32_t) sc[2 * g + 1];
        }
        sumf += xk[b].d * (d * (float) sumi - dmin * (float) msum);
    }
    return sumf;
}

float dot_q6k_q8k_scalar(const uint8_t * row, int nb, const BlockQ8K * xk) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 210;
        const uint8_t * ql0 = blk;
        const uint8_t * qh0 = blk + 128;
        const int8_t * sc0 = (const int8_t *) (blk + 192);
        const float d = h2f(blk + 208);
        int32_t msum = 0;
        for (int j = 0; j < 16; ++j) msum += (int32_t) sc0[j] * (int32_t) xk[b].bsums[j];
        int32_t sumi = 0;
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql = ql0 + 64 * half;
            const uint8_t * qh = qh0 + 32 * half;
            const int8_t * sc = sc0 + 8 * half;
            const int8_t * x = xk[b].qs + 128 * half;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q0 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
                const int q1 = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                const int q2 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                const int q3 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                sumi += sc[is + 0] * q0 * x[l + 0] + sc[is + 2] * q1 * x[l + 32] +
                        sc[is + 4] * q2 * x[l + 64] + sc[is + 6] * q3 * x[l + 96];
            }
        }
        sumf += (d * xk[b].d) * (float) (sumi - 32 * msum);
    }
    return sumf;
}

// ---- AVX2 pure-integer Q8_K kernels (portable fallback for CPUs without AVX-512 VNNI)
__attribute__((target("avx2,fma")))
inline int32_t hsum_i32_256(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
float dot_q4k_q8k_avx2(const uint8_t * row, int nb, const BlockQ8K * xk) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 144;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        uint8_t sc[8], m[8];
        unpack_k4_scales(blk + 4, sc, m);
        int32_t msum = 0;
        for (int j = 0; j < 8; ++j) msum += (int32_t) m[j] * ((int32_t) xk[b].bsums[2 * j] + (int32_t) xk[b].bsums[2 * j + 1]);
        __m256i sumi = _mm256_setzero_si256();
        const uint8_t * qs = blk + 16;
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i lo = _mm256_and_si256(raw, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            const __m256i x0 = _mm256_loadu_si256((const __m256i *) (xk[b].qs + 64 * g));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *) (xk[b].qs + 64 * g + 32));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot32_u8i8(lo, x0), _mm256_set1_epi32(sc[2 * g])));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot32_u8i8(hi, x1), _mm256_set1_epi32(sc[2 * g + 1])));
        }
        sumf += xk[b].d * (d * (float) hsum_i32_256(sumi) - dmin * (float) msum);
    }
    return sumf;
}

__attribute__((target("avx2,fma")))
float dot_q5k_q8k_avx2(const uint8_t * row, int nb, const BlockQ8K * xk) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(16);
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 176;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        uint8_t sc[8], m[8];
        unpack_k4_scales(blk + 4, sc, m);
        int32_t msum = 0;
        for (int j = 0; j < 8; ++j) msum += (int32_t) m[j] * ((int32_t) xk[b].bsums[2 * j] + (int32_t) xk[b].bsums[2 * j + 1]);
        const __m256i qh = _mm256_loadu_si256((const __m256i *) (blk + 16));
        const uint8_t * qs = blk + 48;
        __m256i sumi = _mm256_setzero_si256();
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i u0 = _mm256_set1_epi8((char) (1u << (2 * g)));
            const __m256i u1 = _mm256_set1_epi8((char) (1u << (2 * g + 1)));
            const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, u0), u0), bit16);
            const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, u1), u1), bit16);
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(raw, m4), h0);
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), h1);
            const __m256i x0 = _mm256_loadu_si256((const __m256i *) (xk[b].qs + 64 * g));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *) (xk[b].qs + 64 * g + 32));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot32_u8i8(q0, x0), _mm256_set1_epi32(sc[2 * g])));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot32_u8i8(q1, x1), _mm256_set1_epi32(sc[2 * g + 1])));
        }
        sumf += xk[b].d * (d * (float) hsum_i32_256(sumi) - dmin * (float) msum);
    }
    return sumf;
}

__attribute__((target("avx2,fma")))
inline __m256i mul_sc2_avx2(__m256i dp, int8_t s0, int8_t s1) {
    const __m256i sv = _mm256_set_m128i(_mm_set1_epi32(s1), _mm_set1_epi32(s0));
    return _mm256_mullo_epi32(dp, sv);
}

__attribute__((target("avx2,fma")))
float dot_q6k_q8k_avx2(const uint8_t * row, int nb, const BlockQ8K * xk) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 210;
        const uint8_t * ql0 = blk;
        const uint8_t * qh0 = blk + 128;
        const int8_t * sc0 = (const int8_t *) (blk + 192);
        const float d = h2f(blk + 208);
        int32_t msum = 0;
        for (int j = 0; j < 16; ++j) msum += (int32_t) sc0[j] * (int32_t) xk[b].bsums[j];
        __m256i sumi = _mm256_setzero_si256();
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql = ql0 + 64 * half;
            const uint8_t * qh = qh0 + 32 * half;
            const int8_t * sc = sc0 + 8 * half;
            const int8_t * x = xk[b].qs + 128 * half;
            const __m256i ql_a = _mm256_loadu_si256((const __m256i *) ql);
            const __m256i ql_b = _mm256_loadu_si256((const __m256i *) (ql + 32));
            const __m256i qhv = _mm256_loadu_si256((const __m256i *) qh);
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql_a, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql_b, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_a, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_b, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
            sumi = _mm256_add_epi32(sumi, mul_sc2_avx2(dot32_u8i8(q0, _mm256_loadu_si256((const __m256i *) x)), sc[0], sc[1]));
            sumi = _mm256_add_epi32(sumi, mul_sc2_avx2(dot32_u8i8(q1, _mm256_loadu_si256((const __m256i *) (x + 32))), sc[2], sc[3]));
            sumi = _mm256_add_epi32(sumi, mul_sc2_avx2(dot32_u8i8(q2, _mm256_loadu_si256((const __m256i *) (x + 64))), sc[4], sc[5]));
            sumi = _mm256_add_epi32(sumi, mul_sc2_avx2(dot32_u8i8(q3, _mm256_loadu_si256((const __m256i *) (x + 96))), sc[6], sc[7]));
        }
        sumf += (d * xk[b].d) * (float) (hsum_i32_256(sumi) - 32 * msum);
    }
    return sumf;
}

// ---- AVX-512 VNNI pure-integer Q8_K kernels (1 float FMA per 256 weights, 4 dpbusd/superblock!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
inline float dot_q4k_q8k_avx512(const uint8_t * row, int nb, const BlockQ8K * xk) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 144;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        uint8_t sc[8], m[8];
        unpack_k4_scales(blk + 4, sc, m);
        int32_t msum = 0;
        for (int j = 0; j < 8; ++j) msum += (int32_t) m[j] * ((int32_t) xk[b].bsums[2 * j] + (int32_t) xk[b].bsums[2 * j + 1]);
        __m512i sumi = zero;
        const uint8_t * qs = blk + 16;
        for (int h = 0; h < 2; ++h) {
            const __m512i raw = _mm512_loadu_si512((const void *) (qs + 64 * h));
            const __m512i lo = _mm512_and_si512(raw, m4);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
            const int8_t * xb = xk[b].qs + 128 * h;
            const __m256i x0 = _mm256_loadu_si256((const __m256i *) (xb + 0));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *) (xb + 32));
            const __m256i x2 = _mm256_loadu_si256((const __m256i *) (xb + 64));
            const __m256i x3 = _mm256_loadu_si256((const __m256i *) (xb + 96));
            const __m512i x02 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x2, 1);
            const __m512i x13 = _mm512_inserti64x4(_mm512_castsi256_si512(x1), x3, 1);
            const __m512i d02 = _mm512_dpbusd_epi32(zero, lo, x02);
            const __m512i d13 = _mm512_dpbusd_epi32(zero, hi, x13);
            const __m512i s02 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[4 * h + 0])),
                                                   _mm256_set1_epi32(sc[4 * h + 2]), 1);
            const __m512i s13 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[4 * h + 1])),
                                                   _mm256_set1_epi32(sc[4 * h + 3]), 1);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(d02, s02));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(d13, s13));
        }
        sumf += xk[b].d * (d * (float) _mm512_reduce_add_epi32(sumi) - dmin * (float) msum);
    }
    return sumf;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
inline float dot_q5k_q8k_avx512(const uint8_t * row, int nb, const BlockQ8K * xk) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 176;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        uint8_t sc[8], m[8];
        unpack_k4_scales(blk + 4, sc, m);
        int32_t msum = 0;
        for (int j = 0; j < 8; ++j) msum += (int32_t) m[j] * ((int32_t) xk[b].bsums[2 * j] + (int32_t) xk[b].bsums[2 * j + 1]);
        const __m256i qh = _mm256_loadu_si256((const __m256i *) (blk + 16));
        const uint8_t * qs = blk + 48;
        __m512i sumi = zero;
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __mmask32 m0 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char) (1u << (2 * g))));
            const __mmask32 m1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char) (1u << (2 * g + 1))));
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(raw, m4), _mm256_maskz_set1_epi8(m0, 16));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), _mm256_maskz_set1_epi8(m1, 16));
            const __m512i q5 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            const __m512i xv = _mm512_loadu_si512((const void *) (xk[b].qs + 64 * g));
            const __m512i dp = _mm512_dpbusd_epi32(zero, q5, xv);
            const __m512i sv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * g])),
                                                  _mm256_set1_epi32(sc[2 * g + 1]), 1);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, sv));
        }
        sumf += xk[b].d * (d * (float) _mm512_reduce_add_epi32(sumi) - dmin * (float) msum);
    }
    return sumf;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
inline float dot_q6k_q8k_avx512(const uint8_t * row, int nb, const BlockQ8K * xk) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sc_perm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * 210;
        const uint8_t * ql0 = blk;
        const uint8_t * qh0 = blk + 128;
        const int8_t * sc0 = (const int8_t *) (blk + 192);
        const float d = h2f(blk + 208);
        // Vectorized 16 x (sc[j] * bsums[j])
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) sc0));
        const __m256i bs16 = _mm256_loadu_si256((const __m256i *) xk[b].bsums);
        const int32_t msum = hsum_i32_256(_mm256_madd_epi16(sc16, bs16));
        __m512i sumi = zero;
        for (int half = 0; half < 2; ++half) {
            const __m512i ql = _mm512_loadu_si512((const void *) (ql0 + 64 * half));
            const __m256i qh = _mm256_loadu_si256((const __m256i *) (qh0 + 32 * half));
            const __m512i h01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qh, m2)),
                                                   _mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 1);
            const __m512i h23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2)),
                                                   _mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 1);
            const __m512i q01 = _mm512_or_si512(_mm512_and_si512(ql, m4), _mm512_slli_epi16(h01, 4));
            const __m512i q23 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), m4), _mm512_slli_epi16(h23, 4));
            const int8_t * x = xk[b].qs + 128 * half;
            const __m512i dp01 = _mm512_dpbusd_epi32(zero, q01, _mm512_loadu_si512((const void *) x));
            const __m512i dp23 = _mm512_dpbusd_epi32(zero, q23, _mm512_loadu_si512((const void *) (x + 64)));
            uint32_t s01_u, s23_u;
            std::memcpy(&s01_u, sc0 + 8 * half, 4);
            std::memcpy(&s23_u, sc0 + 8 * half + 4, 4);
            const __m512i sv01 = _mm512_permutexvar_epi32(sc_perm, _mm512_broadcast_i32x4(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int) s01_u))));
            const __m512i sv23 = _mm512_permutexvar_epi32(sc_perm, _mm512_broadcast_i32x4(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int) s23_u))));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp01, sv01));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp23, sv23));
        }
        sumf += (d * xk[b].d) * (float) (_mm512_reduce_add_epi32(sumi) - 32 * msum);
    }
    return sumf;
}

// Templated inlined row-range runners (zero indirect function-pointer calls + hardware-prefetch friendly!)
template <uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
void gate_up_range_q8k_avx512(const uint8_t * base_p, size_t rb, int nb, int rows_e, int nff,
                              const int32_t * ids, const BlockQ8K * xk, float * act, int b, int e) {
    int r = b;
    while (r < e) {
        const int k = r / nff;
        const int ex = ids[k];
        const int seg_end = std::min(e, (k + 1) * nff);
        if (ex < 0) {
            for (int j = r; j < seg_end; ++j) act[j] = 0.0f;
            r = seg_end;
            continue;
        }
        const size_t r0 = (size_t) ex * rows_e;
        const uint8_t * gp = base_p + (r0 + (r - k * nff)) * rb;
        const uint8_t * up = base_p + (r0 + nff + (r - k * nff)) * rb;
        for (int j = r; j < seg_end; ++j, gp += rb) {
            _mm_prefetch((const char *) (gp + 2 * rb), _MM_HINT_T0);
            float gg;
            if constexpr (T == q::Q4_K) gg = dot_q4k_q8k_avx512(gp, nb, xk);
            else if constexpr (T == q::Q5_K) gg = dot_q5k_q8k_avx512(gp, nb, xk);
            else gg = dot_q6k_q8k_avx512(gp, nb, xk);
            act[j] = gg * sigmoid(gg);
        }
        for (int j = r; j < seg_end; ++j, up += rb) {
            _mm_prefetch((const char *) (up + 2 * rb), _MM_HINT_T0);
            float uu;
            if constexpr (T == q::Q4_K) uu = dot_q4k_q8k_avx512(up, nb, xk);
            else if constexpr (T == q::Q5_K) uu = dot_q5k_q8k_avx512(up, nb, xk);
            else uu = dot_q6k_q8k_avx512(up, nb, xk);
            act[j] *= uu;
        }
        r = seg_end;
    }
}

template <uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
void gate_silu_range_q8k_avx512(const uint8_t * base_p, size_t rb, int nb, int nff,
                                const int32_t * ids, const BlockQ8K * xk, float * act, int b, int e) {
    int r = b;
    while (r < e) {
        const int k = r / nff, ex = ids[k], seg_end = std::min(e, (k + 1) * nff);
        if (ex < 0) {
            for (int j = r; j < seg_end; ++j) act[j] = 0.0f;
            r = seg_end;
            continue;
        }
        const size_t r0 = (size_t) ex * nff;
        const uint8_t * gp = base_p + (r0 + (r - k * nff)) * rb;
        for (int j = r; j < seg_end; ++j, gp += rb) {
            _mm_prefetch((const char *) (gp + 2 * rb), _MM_HINT_T0);
            float gg;
            if constexpr (T == q::Q4_K) gg = dot_q4k_q8k_avx512(gp, nb, xk);
            else if constexpr (T == q::Q5_K) gg = dot_q5k_q8k_avx512(gp, nb, xk);
            else gg = dot_q6k_q8k_avx512(gp, nb, xk);
            act[j] = gg * sigmoid(gg);
        }
        r = seg_end;
    }
}

template <uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
void up_mul_range_q8k_avx512(const uint8_t * base_p, size_t rb, int nb, int nff,
                             const int32_t * ids, const BlockQ8K * xk, float * act, int b, int e) {
    int r = b;
    while (r < e) {
        const int k = r / nff, ex = ids[k], seg_end = std::min(e, (k + 1) * nff);
        if (ex < 0) {
            r = seg_end;
            continue;
        }
        const size_t r0 = (size_t) ex * nff;
        const uint8_t * up = base_p + (r0 + (r - k * nff)) * rb;
        for (int j = r; j < seg_end; ++j, up += rb) {
            _mm_prefetch((const char *) (up + 2 * rb), _MM_HINT_T0);
            float uu;
            if constexpr (T == q::Q4_K) uu = dot_q4k_q8k_avx512(up, nb, xk);
            else if constexpr (T == q::Q5_K) uu = dot_q5k_q8k_avx512(up, nb, xk);
            else uu = dot_q6k_q8k_avx512(up, nb, xk);
            act[j] *= uu;
        }
        r = seg_end;
    }
}

template <uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
void down_range_q8k_avx512(const uint8_t * base_p, size_t rb, int nb, int nu, int D,
                           const int32_t * ids, const float * wts, const BlockQ8K * ak, float * y, int b, int e) {
    for (int i = b; i < e; ++i) y[i] = 0.0f;
    for (int k = 0; k < nu; ++k) {
        const int ex = ids[k];
        if (ex < 0) continue;
        const float w = wts[k];
        const BlockQ8K * akk = ak + (size_t) k * nb;
        const uint8_t * dp = base_p + ((size_t) ex * D + b) * rb;
        for (int i = b; i < e; ++i, dp += rb) {
            _mm_prefetch((const char *) (dp + 2 * rb), _MM_HINT_T0);
            float d;
            if constexpr (T == q::Q4_K) d = dot_q4k_q8k_avx512(dp, nb, akk);
            else if constexpr (T == q::Q5_K) d = dot_q5k_q8k_avx512(dp, nb, akk);
            else d = dot_q6k_q8k_avx512(dp, nb, akk);
            y[i] += d * w;
        }
    }
}

using DotQ8KFn = float (*)(const uint8_t *, int, const BlockQ8K *);
DotQ8KFn pick_q8k_fallback(uint32_t ktype, bool avx2) {
    if (ktype == q::Q4_K) return avx2 ? dot_q4k_q8k_avx2 : dot_q4k_q8k_scalar;
    if (ktype == q::Q5_K) return avx2 ? dot_q5k_q8k_avx2 : dot_q5k_q8k_scalar;
    if (ktype == q::Q6_K) return avx2 ? dot_q6k_q8k_avx2 : dot_q6k_q8k_scalar;
    throw std::runtime_error("cpu experts q8k: unsupported format " + std::to_string(ktype));
}

bool is_raw_kquant(uint32_t ktype) {
    return ktype == q::Q4_K || ktype == q::Q5_K || ktype == q::Q6_K;
}

}  // namespace

bool CpuExperts::supports(uint32_t ktype) { return ktype == q::NVFP4R || ktype == q::Q8_0R; }
bool CpuExperts::supports_swiglu(uint32_t ktype) {
    return ktype == q::Q4_KR || ktype == q::Q5_KR || ktype == q::Q6_KR || ktype == q::Q8_0R || is_raw_kquant(ktype);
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

void CpuExperts::parallel(int n, const std::function<void(int, int)> & fn, int chunk) {
    job_ = fn;
    job_n_ = n;
    job_chunk_ = chunk > 0 ? chunk : std::max(1, n / (threads() * 8));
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
    const int gcols = (int) gu.ne[0], rows_e = (int) gu.ne[1], dcols = (int) dn.ne[0];
    if (is_raw_kquant(gu.ktype) && is_raw_kquant(dn.ktype)) {
        const int gnb = gcols / 256, dnb = dcols / 256;
        xk_buf_.resize((size_t) gnb * sizeof(BlockQ8K));
        BlockQ8K * xk = reinterpret_cast<BlockQ8K *>(xk_buf_.data());
        quantize_q8_K(x, gcols, xk, avx512_vnni_);
        act_.resize((size_t) nu * nff);

        const int gu_chunk = std::max(32, (nu * nff) / (threads() * 4));
        if (avx512_vnni_) {
            parallel(nu * nff, [&](int b, int e) {
                if (gu.ktype == q::Q4_K) gate_up_range_q8k_avx512<q::Q4_K>(gu.p, gu.row_bytes, gnb, rows_e, nff, ids, xk, act_.data(), b, e);
                else if (gu.ktype == q::Q5_K) gate_up_range_q8k_avx512<q::Q5_K>(gu.p, gu.row_bytes, gnb, rows_e, nff, ids, xk, act_.data(), b, e);
                else gate_up_range_q8k_avx512<q::Q6_K>(gu.p, gu.row_bytes, gnb, rows_e, nff, ids, xk, act_.data(), b, e);
            }, gu_chunk);
        } else {
            const DotQ8KFn gdot = pick_q8k_fallback(gu.ktype, avx2_);
            parallel(nu * nff, [&](int b, int e) {
                int r = b;
                while (r < e) {
                    const int k = r / nff, ex = ids[k], seg_end = std::min(e, (k + 1) * nff);
                    if (ex < 0) {
                        for (int j = r; j < seg_end; ++j) act_[j] = 0.0f;
                        r = seg_end;
                        continue;
                    }
                    const size_t r0 = (size_t) ex * rows_e;
                    for (int j = r; j < seg_end; ++j) {
                        const float gg = gdot(gu.p + (r0 + (j - k * nff)) * gu.row_bytes, gnb, xk);
                        act_[j] = gg * sigmoid(gg);
                    }
                    for (int j = r; j < seg_end; ++j) {
                        act_[j] *= gdot(gu.p + (r0 + nff + (j - k * nff)) * gu.row_bytes, gnb, xk);
                    }
                    r = seg_end;
                }
            }, gu_chunk);
        }

        ak_buf_.resize((size_t) nu * dnb * sizeof(BlockQ8K));
        BlockQ8K * ak = reinterpret_cast<BlockQ8K *>(ak_buf_.data());
        for (int k = 0; k < nu; ++k) quantize_q8_K(act_.data() + (size_t) k * nff, dcols, ak + (size_t) k * dnb, avx512_vnni_);

        const int dn_chunk = std::max(32, D / (threads() * 2));
        if (avx512_vnni_) {
            parallel(D, [&](int b, int e) {
                if (dn.ktype == q::Q4_K) down_range_q8k_avx512<q::Q4_K>(dn.p, dn.row_bytes, dnb, nu, D, ids, wts, ak, y, b, e);
                else if (dn.ktype == q::Q5_K) down_range_q8k_avx512<q::Q5_K>(dn.p, dn.row_bytes, dnb, nu, D, ids, wts, ak, y, b, e);
                else down_range_q8k_avx512<q::Q6_K>(dn.p, dn.row_bytes, dnb, nu, D, ids, wts, ak, y, b, e);
            }, dn_chunk);
        } else {
            const DotQ8KFn ddot = pick_q8k_fallback(dn.ktype, avx2_);
            parallel(D, [&](int b, int e) {
                for (int i = b; i < e; ++i) y[i] = 0.0f;
                for (int k = 0; k < nu; ++k) {
                    const int ex = ids[k];
                    if (ex < 0) continue;
                    const float w = wts[k];
                    const BlockQ8K * akk = ak + (size_t) k * dnb;
                    const size_t base = (size_t) ex * D;
                    for (int i = b; i < e; ++i) y[i] += ddot(dn.p + (base + i) * dn.row_bytes, dnb, akk) * w;
                }
            }, dn_chunk);
        }
        return;
    }

    const DotSumFn gdot = pick_swiglu(gu.ktype, avx2_, avx512_vnni_);
    const DotSumFn ddot = pick_swiglu(dn.ktype, avx2_, avx512_vnni_);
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

void CpuExperts::run_swiglu_split(const W & gate, const W & up, const W & dn, const float * x, const int32_t * ids,
                                  const float * wts, int nu, int nff, int D, float * y) {
    const int gcols = (int) gate.ne[0], dcols = (int) dn.ne[0];
    if (is_raw_kquant(gate.ktype) && is_raw_kquant(up.ktype) && is_raw_kquant(dn.ktype)) {
        const int gnb = gcols / 256, dnb = dcols / 256;
        xk_buf_.resize((size_t) gnb * sizeof(BlockQ8K));
        BlockQ8K * xk = reinterpret_cast<BlockQ8K *>(xk_buf_.data());
        quantize_q8_K(x, gcols, xk, avx512_vnni_);
        act_.resize((size_t) nu * nff);

        const int gu_chunk = std::max(32, (nu * nff) / (threads() * 4));
        if (avx512_vnni_) {
            parallel(nu * nff, [&](int b, int e) {
                if (gate.ktype == q::Q4_K) gate_silu_range_q8k_avx512<q::Q4_K>(gate.p, gate.row_bytes, gnb, nff, ids, xk, act_.data(), b, e);
                else if (gate.ktype == q::Q5_K) gate_silu_range_q8k_avx512<q::Q5_K>(gate.p, gate.row_bytes, gnb, nff, ids, xk, act_.data(), b, e);
                else gate_silu_range_q8k_avx512<q::Q6_K>(gate.p, gate.row_bytes, gnb, nff, ids, xk, act_.data(), b, e);

                if (up.ktype == q::Q4_K) up_mul_range_q8k_avx512<q::Q4_K>(up.p, up.row_bytes, gnb, nff, ids, xk, act_.data(), b, e);
                else if (up.ktype == q::Q5_K) up_mul_range_q8k_avx512<q::Q5_K>(up.p, up.row_bytes, gnb, nff, ids, xk, act_.data(), b, e);
                else up_mul_range_q8k_avx512<q::Q6_K>(up.p, up.row_bytes, gnb, nff, ids, xk, act_.data(), b, e);
            }, gu_chunk);
        } else {
            const DotQ8KFn gdot = pick_q8k_fallback(gate.ktype, avx2_);
            const DotQ8KFn udot = pick_q8k_fallback(up.ktype, avx2_);
            parallel(nu * nff, [&](int b, int e) {
                int r = b;
                while (r < e) {
                    const int k = r / nff, ex = ids[k], seg_end = std::min(e, (k + 1) * nff);
                    if (ex < 0) {
                        for (int j = r; j < seg_end; ++j) act_[j] = 0.0f;
                        r = seg_end;
                        continue;
                    }
                    const size_t r0 = (size_t) ex * nff;
                    for (int j = r; j < seg_end; ++j) {
                        const float gg = gdot(gate.p + (r0 + (j - k * nff)) * gate.row_bytes, gnb, xk);
                        act_[j] = gg * sigmoid(gg);
                    }
                    for (int j = r; j < seg_end; ++j) {
                        act_[j] *= udot(up.p + (r0 + (j - k * nff)) * up.row_bytes, gnb, xk);
                    }
                    r = seg_end;
                }
            }, gu_chunk);
        }

        ak_buf_.resize((size_t) nu * dnb * sizeof(BlockQ8K));
        BlockQ8K * ak = reinterpret_cast<BlockQ8K *>(ak_buf_.data());
        for (int k = 0; k < nu; ++k) quantize_q8_K(act_.data() + (size_t) k * nff, dcols, ak + (size_t) k * dnb, avx512_vnni_);

        const int dn_chunk = std::max(32, D / (threads() * 2));
        if (avx512_vnni_) {
            parallel(D, [&](int b, int e) {
                if (dn.ktype == q::Q4_K) down_range_q8k_avx512<q::Q4_K>(dn.p, dn.row_bytes, dnb, nu, D, ids, wts, ak, y, b, e);
                else if (dn.ktype == q::Q5_K) down_range_q8k_avx512<q::Q5_K>(dn.p, dn.row_bytes, dnb, nu, D, ids, wts, ak, y, b, e);
                else down_range_q8k_avx512<q::Q6_K>(dn.p, dn.row_bytes, dnb, nu, D, ids, wts, ak, y, b, e);
            }, dn_chunk);
        } else {
            const DotQ8KFn ddot = pick_q8k_fallback(dn.ktype, avx2_);
            parallel(D, [&](int b, int e) {
                for (int i = b; i < e; ++i) y[i] = 0.0f;
                for (int k = 0; k < nu; ++k) {
                    const int ex = ids[k];
                    if (ex < 0) continue;
                    const float w = wts[k];
                    const BlockQ8K * akk = ak + (size_t) k * dnb;
                    const size_t base = (size_t) ex * D;
                    for (int i = b; i < e; ++i) y[i] += ddot(dn.p + (base + i) * dn.row_bytes, dnb, akk) * w;
                }
            }, dn_chunk);
        }
        return;
    }

    const DotSumFn gdot = pick_swiglu(gate.ktype, avx2_, avx512_vnni_);
    const DotSumFn udot = pick_swiglu(up.ktype, avx2_, avx512_vnni_);
    const DotSumFn ddot = pick_swiglu(dn.ktype, avx2_, avx512_vnni_);
    xq_.resize(gcols);
    xd_.resize(gcols / 32);
    xs_.resize(gcols / 32);
    quantize_with_sum(x, gcols, xq_.data(), xd_.data(), xs_.data());
    act_.resize((size_t) nu * nff);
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
            const size_t r0 = (size_t) ex * nff;
            for (int j = r; j < seg_end; ++j) {
                const int i = j - k * nff;
                const float gg = gdot(gate, r0 + i, gcols, xq_.data(), xd_.data(), xs_.data());
                act_[j] = gg * sigmoid(gg);
            }
            for (int j = r; j < seg_end; ++j) {
                const int i = j - k * nff;
                act_[j] *= udot(up, r0 + i, gcols, xq_.data(), xd_.data(), xs_.data());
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

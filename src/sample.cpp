// Sampling on the GPU (temperature, full vocabulary, no top-p / top-k): a decode step that returns a sampled token,
// and a speculative check that accepts a point-mass draft token d with probability p(d) and, at the first
// rejection, samples from p with d removed (the exact residual, so speculation stays lossless); only token ids
// reach the host.
//
// Uses Philox-4x32-10 (Salmon et al. 2011) with disjoint 3-domain counter spaces (ordinary sampling, draft
// acceptance, residual resampling), strictly-open exact 23-bit uniforms in [2^-24, 1 - 2^-24], deterministic
// IEEE-754 polynomial log (immune to fast-math log(1-eps)=0 blowups and bit-identical between CPU & GPU),
// and deterministic lowest-index tie-breaking.
#include "fast.h"
#include "kernels.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ink {

namespace {

constexpr uint32_t kCtrSample = 0x00000000u;
constexpr uint32_t kCtrAccept = 0x40000000u;
constexpr uint32_t kCtrResidual = 0x80000000u;

struct Uint4 {
    uint32_t x, y, z, w;
};

// Standard Philox-4x32-10 counter-based PRNG (BigCrush-passing, 4 independent uint32 outputs per call).
inline Uint4 philox4x32_10(uint64_t seed, uint32_t c0, uint32_t c1, uint32_t c2) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t ctr0 = c0, ctr1 = c1, ctr2 = c2, ctr3 = 0u;
    uint32_t key0 = (uint32_t) seed;
    uint32_t key1 = (uint32_t) (seed >> 32);

    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) kM0 * ctr0;
        const uint64_t p1 = (uint64_t) kM1 * ctr2;
        const uint32_t hi0 = (uint32_t) (p0 >> 32), lo0 = (uint32_t) p0;
        const uint32_t hi1 = (uint32_t) (p1 >> 32), lo1 = (uint32_t) p1;
        ctr0 = hi1 ^ ctr1 ^ key0;
        ctr1 = lo1;
        ctr2 = hi0 ^ ctr3 ^ key1;
        ctr3 = lo0;
        key0 += kW0;
        key1 += kW1;
    }
    return {ctr0, ctr1, ctr2, ctr3};
}

// Strictly-open exact IEEE-754 binary32 uniform in [2^-24, 1 - 2^-24]: never 0.0f and never 1.0f.
inline float u32_to_open01(uint32_t r) {
    return (float) (((r >> 9) << 1) | 1u) * (1.0f / 16777216.0f);
}

// Deterministic IEEE-754 natural logarithm for positive normal floats (< 1 ULP across all finite inputs,
// exact near 1.0f so log(1 - 2^-24) never collapses to 0.0f under fast-math, bit-identical on CPU & GPU).
inline float det_logf(float x) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    int e = (int) ((bits >> 23) & 0xFFu) - 127;
    uint32_t mbits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = sycl::bit_cast<float>(mbits);
    if (mbits >= 0x3FB504F3u) {  // m >= sqrt(2) -> reduce into [sqrt(0.5), sqrt(2))
        m *= 0.5f;
        e += 1;
    }
    const float s = (m - 1.0f) / (m + 1.0f);
    const float s2 = s * s;
    // Odd series for log((1+s)/(1-s)) / (2s) = 1 + s^2/3 + s^4/5 + s^6/7 + s^8/9 on |s| <= 0.171573
    float poly = 1.0f / 9.0f;
    poly = poly * s2 + (1.0f / 7.0f);
    poly = poly * s2 + (1.0f / 5.0f);
    poly = poly * s2 + (1.0f / 3.0f);
    poly = poly * s2 + 1.0f;
    const float ln_m = 2.0f * s * poly;
    // Split ln(2) = hi + lo for clean accumulation across the exponent range.
    return (float) e * 0.6931471824645996f + ((float) e * -1.904654299957768e-09f + ln_m);
}

// Gumbel(0, 1) variate: -log(-log(u)) with u in [2^-24, 1 - 2^-24].
inline float det_gumbel(uint32_t r) {
    const float u = u32_to_open01(r);
    const float e = -det_logf(u);
    return -det_logf(e > 1e-30f ? e : 1e-30f);
}

inline float philox_accept_u(uint64_t seed, uint32_t row) {
    return u32_to_open01(philox4x32_10(seed, row, 0u, kCtrAccept).x);
}

// log-sum-exp of logits / T for rows [0, n)
void k_lse(sycl::queue & q, const float * logits, int V, int n, float inv_t, float * lse) {
    constexpr int W = 1024;
    q.parallel_for(sycl::nd_range<1>((size_t) n * W, W), [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int r = (int) it.get_group(0), t = (int) it.get_local_id(0);
        const float * l = logits + (size_t) r * V;
        float m = -INFINITY, s = 0.0f;
        for (int i = t; i < V; i += W) {
            const float x = l[i] * inv_t;
            if (x > m) {
                s = s * sycl::exp(m - x) + 1.0f;
                m = x;
            } else {
                s += sycl::exp(x - m);
            }
        }
        const float M = sycl::reduce_over_group(grp, m, sycl::maximum<float>());
        const float S = sycl::reduce_over_group(grp, m == -INFINITY ? 0.0f : s * sycl::exp(m - M), sycl::plus<float>());
        if (t == 0) lse[r] = M + det_logf(S);
    });
}

// the accept walk: row i checks draft tokens[i + 1]; *row_out = the first rejected row (or n - 1 if all accepted)
void k_accept(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const float * lse, float inv_t,
              uint64_t seed, int32_t * row_out) {
    q.single_task([=] {
        int a = n - 1;
        for (int i = 0; i + 1 < n; ++i) {
            const int d = toks[i + 1];
            const float p = sycl::exp(logits[(size_t) i * V + d] * inv_t - lse[i]);
            if (!(philox_accept_u(seed, (uint32_t) i) < p)) {
                a = i;
                break;
            }
        }
        *row_out = a;
    });
}

// Gumbel-max sample of row *rowp (excluding token toks[row + 1] when row < n - 1: the rejected draft).
// Amortizes one Philox-4x32-10 call across 4 consecutive vocab tokens.
void k_gumbel(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const int32_t * rowp, float inv_t,
              uint64_t seed, uint32_t domain, float * tmp_v, int32_t * tmp_i, int32_t * out) {
    constexpr int NG = WG;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int row = *rowp;
            const int excl = toks && row + 1 < n ? toks[row + 1] : -1;
            const float * l = logits + (size_t) row * V;
            const int nblk = (V + 3) / 4;
            float bv = -INFINITY;
            int32_t bi = 1 << 30;
            auto consider = [&](int32_t idx, float logit, uint32_t r) {
                if (idx == excl) return;
                const float v = logit * inv_t + det_gumbel(r);
                if (v > bv || (v == bv && idx < bi)) {
                    bv = v;
                    bi = idx;
                }
            };
            for (int b = (int) it.get_global_id(0); b < nblk; b += NG * WG) {
                const int base = 4 * b;
                const Uint4 rv = philox4x32_10(seed, (uint32_t) b, (uint32_t) row, domain);
                if (base + 3 < V) {
                    const float l0 = l[base + 0], l1 = l[base + 1], l2 = l[base + 2], l3 = l[base + 3];
                    consider(base + 0, l0, rv.x);
                    consider(base + 1, l1, rv.y);
                    consider(base + 2, l2, rv.z);
                    consider(base + 3, l3, rv.w);
                } else {
                    if (base + 0 < V) consider(base + 0, l[base + 0], rv.x);
                    if (base + 1 < V) consider(base + 1, l[base + 1], rv.y);
                    if (base + 2 < V) consider(base + 2, l[base + 2], rv.z);
                }
            }
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (it.get_local_id(0) == 0) {
                tmp_v[it.get_group(0)] = bv;
                tmp_i[it.get_group(0)] = bi;
            }
        });
    });
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int l = (int) it.get_local_id(0);
            float bv = tmp_v[l];
            int32_t bi = tmp_i[l];
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (l == 0) *out = bi;
        });
    });
}

}  // namespace

void FastEngine::ensure_sampler() {
    if (smp_lse_) return;
    auto al = [&](size_t bytes) {
        void * p = sycl::malloc_device(bytes, q_);
        if (!p) throw std::runtime_error("sampler: device allocation failed");
        allocs_.push_back(p);
        return p;
    };
    smp_lse_ = (float *) al(VMAX * sizeof(float));
    smp_tv_ = (float *) al(WG * sizeof(float));
    smp_ti_ = (int32_t *) al(WG * sizeof(int32_t));
    smp_io_ = (int32_t *) al(4 * sizeof(int32_t));  // [0] row, [1] token
}

int FastEngine::step_sample(int token, int pos, float temp, uint64_t seed) {
    ensure_sampler();
    run_step(token, pos);
    q_.fill(smp_io_, (int32_t) 0, 1);
    k_gumbel(q_, logits_dev_, hp_.n_vocab, 1, nullptr, smp_io_, 1.0f / temp, seed, kCtrSample, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t t = 0;
    q_.memcpy(&t, smp_io_ + 1, sizeof(int32_t)).wait();
    return t;
}

std::array<int, 2> FastEngine::verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) {
    const int n = (int) tokens.size();
    const int V = hp_.n_vocab;
    const float inv_t = 1.0f / temp;
    if (!can_fast_verify(n)) {  // the prompt path: the exact same Philox + det_gumbel rule on the host
        const auto & vl = verify_prefill(tokens, pos0);
        auto lse = [&](int r) {
            const float * l = vl.data() + (size_t) r * V;
            double m = -1e30, s = 0;
            for (int i = 0; i < V; ++i) m = std::max(m, (double) l[i] * inv_t);
            for (int i = 0; i < V; ++i) s += std::exp(l[i] * inv_t - m);
            return m + std::log(s);
        };
        int a = n - 1;
        for (int i = 0; i + 1 < n; ++i)
            if (!(philox_accept_u(seed, (uint32_t) i) < std::exp(vl[(size_t) i * V + tokens[i + 1]] * inv_t - lse(i)))) {
                a = i;
                break;
            }
        const int excl = a + 1 < n ? tokens[a + 1] : -1;
        const float * l = vl.data() + (size_t) a * V;
        const int nblk = (V + 3) / 4;
        float bv = -INFINITY;
        int32_t bi = 1 << 30;
        auto consider = [&](int32_t idx, uint32_t r) {
            if (idx == excl) return;
            const float v = l[idx] * inv_t + det_gumbel(r);
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        };
        for (int b = 0; b < nblk; ++b) {
            const int base = 4 * b;
            const Uint4 rv = philox4x32_10(seed, (uint32_t) b, (uint32_t) a, kCtrResidual);
            if (base + 0 < V) consider(base + 0, rv.x);
            if (base + 1 < V) consider(base + 1, rv.y);
            if (base + 2 < V) consider(base + 2, rv.z);
            if (base + 3 < V) consider(base + 3, rv.w);
        }
        return {a, bi};
    }
    ensure_sampler();
    run_fast_verify(tokens, pos0);
    k_lse(q_, vlogits_, V, n, inv_t, smp_lse_);
    k_accept(q_, vlogits_, V, n, vtok_, smp_lse_, inv_t, seed, smp_io_);
    k_gumbel(q_, vlogits_, V, n, vtok_, smp_io_, inv_t, seed, kCtrResidual, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t r[2];
    q_.memcpy(r, smp_io_, sizeof(r)).wait();
    return {r[0], r[1]};
}

}  // namespace ink

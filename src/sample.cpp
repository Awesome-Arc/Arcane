// Sampling on the GPU (temperature, full vocabulary, no top-p / top-k): a decode step that returns a sampled token,
// and a speculative check that accepts a point-mass draft token d with probability p(d) and, at the first
// rejection, samples from p with d removed (the exact residual, so speculation stays lossless); only token ids
// reach the host. Gumbel-max with a counter-based hash: token = argmax(logit / T - log(-log u)).
#include "fast.h"
#include "kernels.h"

#include <cmath>
#include <stdexcept>

namespace ink {

namespace {

inline float rng_u(uint64_t seed, uint32_t row, uint32_t v) {  // uniform in (0, 1)
    uint64_t x = seed ^ ((uint64_t) row * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) v * 0xD1B54A32D192ED03ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return ((float) (x >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

// Gumbel noise -log(E), E = -log(u) ~ Exp(1). Computed as E = -log1p(-w) with w = 1 - u uniform: the plain -log(u)
// loses all precision for u near 1 (the fast-math log returns 0 there, the noise becomes +inf and a random token of
// the 200k wins: junk in ~1 of 100 sampled tokens, 2026-11-28).
inline float gumbel(float w) {
    const float e = sycl::fmax(-sycl::log1p(-w), 1e-30f);
    return -sycl::log(e);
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
        if (t == 0) lse[r] = M + sycl::log(S);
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
            if (!(rng_u(seed, (uint32_t) i, 0xFFFFFFFFu) < p)) {
                a = i;
                break;
            }
        }
        *row_out = a;
    });
}

// Gumbel-max sample of row *rowp (excluding token toks[row + 1] when row < n - 1: the rejected draft)
void k_gumbel(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const int32_t * rowp, float inv_t,
              uint64_t seed, float * tmp_v, int32_t * tmp_i, int32_t * out) {
    constexpr int NG = WG;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int row = *rowp;
            const int excl = toks && row + 1 < n ? toks[row + 1] : -1;
            const float * l = logits + (size_t) row * V;
            float bv = -INFINITY;
            int32_t bi = 1 << 30;
            for (int i = (int) it.get_global_id(0); i < V; i += NG * WG) {
                if (i == excl) continue;
                const float v = l[i] * inv_t + gumbel(rng_u(seed, (uint32_t) row, (uint32_t) i));
                if (v > bv) {
                    bv = v;
                    bi = i;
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
    k_gumbel(q_, logits_dev_, hp_.n_vocab, 1, nullptr, smp_io_, 1.0f / temp, seed, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t t = 0;
    q_.memcpy(&t, smp_io_ + 1, sizeof(int32_t)).wait();
    return t;
}

std::array<int, 2> FastEngine::verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) {
    const int n = (int) tokens.size();
    const int V = hp_.n_vocab;
    const float inv_t = 1.0f / temp;
    if (!can_fast_verify(n)) {  // the prompt path: the same rule on the host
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
            if (!(rng_u(seed, (uint32_t) i, 0xFFFFFFFFu) < std::exp(vl[(size_t) i * V + tokens[i + 1]] * inv_t - lse(i)))) {
                a = i;
                break;
            }
        const int excl = a + 1 < n ? tokens[a + 1] : -1;
        float bv = -INFINITY;
        int bi = 0;
        for (int i = 0; i < V; ++i) {
            if (i == excl) continue;
            const float v = vl[(size_t) a * V + i] * inv_t - std::log(std::max(-std::log1p(-rng_u(seed, (uint32_t) a, (uint32_t) i)), 1e-30f));
            if (v > bv) bv = v, bi = i;
        }
        return {a, bi};
    }
    ensure_sampler();
    run_fast_verify(tokens, pos0);
    k_lse(q_, vlogits_, V, n, inv_t, smp_lse_);
    k_accept(q_, vlogits_, V, n, vtok_, smp_lse_, inv_t, seed, smp_io_);
    k_gumbel(q_, vlogits_, V, n, vtok_, smp_io_, inv_t, seed, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t r[2];
    q_.memcpy(r, smp_io_, sizeof(r)).wait();
    return {r[0], r[1]};
}

}  // namespace ink

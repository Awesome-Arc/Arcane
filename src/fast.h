// The fast decode path: ~10 fused kernels per layer visit (~17 on loop passes > 0), expert routing on
// the GPU, and the whole token recorded once as a SYCL command graph and replayed every token.
// Numerics follow the reference engine (engine.h); tests compare the two and both against llama.cpp.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <array>
#include <vector>

#include "bcs_queue.h"
#include "cpu_experts.h"
#include "model.h"
#include "vmm_kv.h"

namespace ink {

struct MvJob;     // one matrix-vector job (kernels.h)
struct BJob;      // one batched matrix-vector job (kernels.h)
struct VMvJob;    // one batched-decode matrix-vector job (kernels.h)
struct VMvGroup;  // format-grouped VMvJobs (kernels.h)

// Jobs of one weight format, launched as one format-specialised kernel.
struct MvGroup {
    uint32_t type = 0;
    MvJob * jobs = nullptr;
    int n = 0;     // jobs
    int rows = 0;  // total rows
};

class FastEngine {
public:
    // use_graph = false submits kernels directly (debugging, and the per-visit hook)
    // prompt_chunk: tokens per prompt chunk (bigger = fewer expert-weight decodes per token, more memory)
    // kv_bits: 16 (fp16 lossless), 8 (int8), or 4 (q4_0-style) K/V cache; env INK_KV overrides
    FastEngine(sycl::queue & q, const Model & m, int n_ctx, bool use_graph = true, int prompt_chunk = 256, int kv_bits = 8);
    ~FastEngine();
    FastEngine(const FastEngine &) = delete;
    FastEngine & operator=(const FastEngine &) = delete;

    const std::vector<float> & step(int token, int pos);
    int step_argmax(int token, int pos);

    // The prompt: tokens at positions pos0, pos0 + 1, ... processed in chunks of up to prefill_chunk() tokens.
    // Returns the logits after the last token; decoding continues with step(next, pos0 + tokens.size()).
    const std::vector<float> & prefill(const std::vector<int> & tokens, int pos0);
    int prefill_chunk() const { return TB_; }

    // Speculative decoding: run tokens[0..n) (n <= VMAX) at positions pos0.. in one batch and return the logits
    // after every one of them ([n][vocab]). The K/V cache is written for all n; the convolution history is not
    // advanced until commit(keep), which keeps the first `keep` tokens (decoding then continues at pos0 + keep;
    // the cache entries past it are overwritten later).
    // Early exit (self-drafting measurement): the logits after `token` at `pos` with only `n_pass` loop passes
    // (prelude, n_pass passes, coda). Leaves the state as it was: the convolution history is restored, and the
    // cache entries it wrote at `pos` are overwritten by the full step(token, pos) that follows.
    const std::vector<float> & draft(int token, int pos, int n_pass);
    static constexpr int VMAX = 16;
    static constexpr int VFAST = 8;
    const std::vector<float> & verify(const std::vector<int> & tokens, int pos0);
    std::vector<int32_t> verify_argmax(const std::vector<int> & tokens, int pos0);

    // GPU sampling at temperature temp over the full vocabulary (sample.cpp). step_sample: a decode step, then a
    // sampled next token. verify_sample: check tokens[1..n) as point-mass drafts, return {accepted, next token}:
    // draft d kept with probability p(d); at the first rejection the next token comes from p without d.
    int step_sample(int token, int pos, float temp, uint64_t seed);
    std::array<int, 2> verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed);
    void commit(int keep);

    // Optional target hidden-state taps for native DSpark speculative decoding:
    // tap-major layout [4][tap_cap()][D] storing visits 5, 23, 41 inputs + final output_norm output (48).
    // end: where this prompt read stops (pos0 of the last chunk + its n); a drafter with a sliding window can skip
    // chunks that end before its window of the first decode position
    using TapCallback = std::function<void(const float * feats_dev, int cap, int n, int pos0, int end)>;
    void enable_taps(TapCallback prefill_cb = nullptr);
    const float * tap_feats() const { return tgt_feats_; }
    int tap_cap() const { return tap_cap_; }
    bool taps_enabled() const { return tgt_feats_ != nullptr; }
    const Model & model() const { return m_; }
    sycl::queue & queue() const { return q_; }
    int n_ctx() const { return n_ctx_; }

    bool use_xmx = true;
    bool gate_up_r = true;  // multi-row codebook gate-up (A/B switch, env INK_GUR=0)
    bool down_q8 = true;  // expert down with int8 activations (DP4A) for NVFP4 / Q2_0 (A/B switch, env INK_DOWNQ8=0)  // prompt matrix multiplies on the XMX units (A/B switch)

    // Prompt-cache snapshot: the state that is not positional (convolution histories) plus the sliding-window
    // rings, copied to host memory. Full-attention KV stays valid below the snapshot's position, so restoring a
    // snapshot taken at position p lets a prompt that shares the first p tokens continue from p.
    struct Snapshot {
        int pos = -1;
        std::vector<float> hist;
        std::vector<uint8_t> swa;   // every sliding-window slot's ring (see kv_copy), in slot order
        std::vector<uint8_t> full;  // optional: the full-attention slots' cache for positions [0, pos)
    };
    void save(Snapshot & s, int pos);
    void restore(const Snapshot & s);
    // dst = src plus the full-attention KV of positions [0, src.pos) as the engine holds it now (a whole
    // conversation, so another request can use the engine and this one can come back later)
    void stash(Snapshot & dst, const Snapshot & src);
    bool is_swa_slot(int slot) const;
    int kv_bits() const { return kv16_ ? 16 : (kv4_ ? 4 : 8); }

    // Called after each visit of a prompt chunk with "l_out-<slot>", the device array [n][n_embd] and n.
    std::function<void(const std::string & name, const float * dev, int n)> bhook;

    const Hparams & hp() const { return hp_; }
    uint64_t weight_bytes() const { return m_.weight_bytes; }
    bool graph_active() const { return !graphs_.empty(); }
    int cpu_expert_layers() const;  // offloaded layers whose experts the CPU computes during decode

    // Kernel timing by label (needs a queue from make_queue(true) and no graph); print_profile() reports
    // milliseconds per token for each label.
    bool profile = false;
    void reset_profile();
    void print_profile() const;

    // Stage codebook tables in work-group local memory (A/B switch; set before the first step).
    // keys per attention work-group on sliding-window layers (64, 128 or 256; A/B switch, set before the first step)
    int swa_chunk = 64;  // measured best at 30k context (SWA attention 3.8 -> 1.7 ms vs 256)
    bool stage_tabs = false;  // measured: no gain on the B580 (the cache already serves the tables)

    // Called after each visit with "l_out-<slot>" and "ffn_ids-<visit>" (the n_used int32 expert ids; only without the graph).
    std::function<void(const std::string & name, const float * dev, int64_t n)> hook;

private:
    void record();            // submit one whole token's kernels to q_
    void run_step(int token, int pos);  // execute one decode step into logits_dev_
    void prepare_jobs();      // build every job table once, submitting nothing
    void build_graph();       // record one token as a command graph
    void visit(const Visit & v);
    void bvisit(const Visit & v, int n, int pos0);  // a prompt chunk of n tokens
    void bvisit_pre_moe(const Visit & v, int n, int pos0);
    bool prefill_macro(const std::vector<int> & tokens, int pos0);
    void run_bmm(const char * label, const std::vector<BJob> & js, int ntok);
    MvJob * jobs(const std::vector<MvJob> & js);  // the next job table (built once, then reused in order)
    std::vector<MvGroup> plan_mv(const std::vector<MvJob> & js);  // group by format, build tables
    void run_mv(const char * label, const std::vector<MvGroup> & plan);

    sycl::queue & q_;
    const Model & m_;
    const Hparams & hp_;
    int n_ctx_;
    std::vector<void *> allocs_;
    template <typename T> T * dev(size_t n);
    void ensure_sampler();
    float * smp_lse_ = nullptr, * smp_tv_ = nullptr;
    int32_t * smp_ti_ = nullptr, * smp_io_ = nullptr;

    // dynamic inputs of a token
    int32_t * token_ = nullptr;
    int32_t * pos_ = nullptr;

    // caches per slot: full-attention slots hold n_ctx positions, sliding-window slots a ring of n_swa
    // K and V cache: fp16 (kv16), int8 (kv8), or 4-bit (kv4) with one f16 scale per 32 values (unused for kv16)
    bool kv4_ = false;   // 4-bit cache values
    bool kv16_ = false;  // 16-bit lossless fp16 cache values
    size_t kv_val_bytes(size_t nvals) const { return kv16_ ? nvals * sizeof(sycl::half) : (kv4_ ? nvals / 2 : nvals); }
    size_t kv_scale_elems(size_t nvals) const { return kv16_ ? 0 : nvals / 32; }
    size_t kv_bytes_(size_t ntok, size_t kvw) const;  // one slot's snapshot bytes for ntok tokens
    std::vector<int8_t *> kc_, vc_;
    std::vector<sycl::half *> ks_, vs_;
    VmmKvPool vmm_kv_;
    void kv_copy(int slot, size_t tok0, size_t ntok, uint8_t * host, bool to_host);  // K, K scales, V, V scales
    std::vector<float *> hist_;
    std::vector<int> kv_len_;

    // activations
    float * xa_ = nullptr, * xb_ = nullptr, * prelude_ = nullptr, * store_ = nullptr;  // store_: normalised blocks
    float * in_ = nullptr, * inn_ = nullptr, * msg_ = nullptr, * msgn_ = nullptr, * ctl_ = nullptr, * nin_ = nullptr;
    float * g_ = nullptr, * proj_ = nullptr, * qf_ = nullptr, * rf_ = nullptr, * part_ = nullptr, * att_ = nullptr;
    float * f_ = nullptr, * fraw_ = nullptr, * fn_ = nullptr, * act_ = nullptr, * logits_dev_ = nullptr, * wts_ = nullptr;
    int32_t * ids_ = nullptr;
    int8_t * fq_ = nullptr;           // the FFN input quantised to int8 (codebook experts)
    int8_t * aq_ = nullptr;           // the experts' activations quantised to int8 (DP4A down)
    float * aqd_ = nullptr, * aqs_ = nullptr;
    float * fqd_ = nullptr, * fqs_ = nullptr;
    int max_chunks_ = 0;
    std::vector<MvJob *> job_cache_;
    size_t job_next_ = 0;
    bool jobs_only_ = false;
    const Schedule * sched_ = nullptr;  // the schedule record() follows (default: the model's)
    std::map<int, std::pair<Schedule, std::vector<MvJob *>>> drafts_;  // n_pass -> schedule, its job tables
    float * hsave_ = nullptr;           // convolution histories saved around a draft
    float * router_logits_ = nullptr;
    float * argmax_val_ = nullptr;
    int32_t * argmax_idx_ = nullptr;

    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    using ModGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
    // decode graph, split into segments at the layers whose experts the CPU computes (expert offloading): replay
    // segment i, then the CPU experts of cpu_seq_[i], then segment i + 1
    std::vector<std::unique_ptr<ExecGraph>> graphs_;
    std::unique_ptr<ModGraph> rec_;  // the segment being recorded
    std::vector<int> cpu_seq_;       // physical layer of each split, in decode order
    void split(int ip);              // end the current segment (graph) or run the CPU experts now (direct)
    void cpu_experts(int ip);
    std::unique_ptr<class CpuExperts> cpu_;
    std::vector<bool> cpu_layer_;    // per physical layer: experts on the CPU during decode
    std::vector<std::vector<float>> cpu_gs_, cpu_ds_;  // per layer: the experts' gate-up / down scales (host)
    float * hx_ = nullptr;           // pinned: FFN input (D), then ids (as int32) and weights of the chosen experts
    float * hy_ = nullptr;           // pinned: the CPU's expert sum (D)
    // hot-expert cache (offload): per CPU-expert layer, the most-used experts copied to VRAM; per token the GPU
    // computes the chosen experts that are cached while the CPU computes the rest (ARCANGEL_EXPERT_CACHE_MB)
    struct ExpertCache {
        W gu, dn;                    // the cached experts' rows, same layouts as the layer's tensors
        std::vector<int> slot_e;     // slot -> expert (-1: empty)
        std::vector<double> count;   // routing counts (decayed) per expert
    };
    std::vector<ExpertCache> ecache_;  // per physical layer (empty for others)
    int cache_slots_ = 0;
    int32_t * cmap_ = nullptr;       // device [n_layer][n_expert]: expert -> slot (-1)
    int32_t * gslot_ = nullptr;      // device [8]: slot of each chosen expert (-1: on the CPU)
    float * gcoef_ = nullptr, * gsc_ = nullptr;  // device [8]: routing weight x down scale, gate-up scale
    float * ygpu_ = nullptr;         // device [D]: the cached experts' sum
    std::vector<char> seg_cache_;    // per graph segment: 1 = the cached-experts segment (runs during the CPU)
    void split_cache();
    W stage(const W & w, int ip);   // prompt path: offloaded expert tensor streamed into stage_pool_
    W stage_cap(const W & w, int ip, size_t cap);
    void reload_cache();            // after staging overwrote the cache: copy its experts back
    uint8_t * stage_pool_ = nullptr;  // = the hot-expert cache's memory (one allocation)
    size_t stage_bytes_ = 0;
    bool staged_ = false;
    std::unique_ptr<BcsQueue> bcs_;
    sycl::event ev_wg_free_, ev_wd_free_;
    bool has_wg_free_ = false, has_wd_free_ = false;
    size_t prev_gu_end_ = 0, prev_wd_off_ = 0;
    sycl::event ev_slot_free_[2];
    bool has_slot_free_[2] = {false, false};
    void bcs_reset();
    void refresh_cache();
    int tokens_since_refresh_ = 0;
    bool cache_warm_ = false;
public:
    int expert_cache_slots() const { return cache_slots_; }
private:
    std::vector<float> logits_;

    // prompt chunks: token-major [TB_][...] arrays (prefill.cpp)
    int TB_ = 256;
    int32_t * btok_ = nullptr, * bids_ = nullptr, * bpairs_ = nullptr, * btiles_ = nullptr, * btile_off_ = nullptr;
    float * bxa_ = nullptr, * bxb_ = nullptr, * bprelude_ = nullptr;
    sycl::half * bstore_ = nullptr;  // prompt path: the depth-mix states, f16
    float * bin_ = nullptr, * binn_ = nullptr, * bnin_ = nullptr, * bctl_ = nullptr, * bmsg_ = nullptr, * bmsgn_ = nullptr;
    float * bgain_ = nullptr, * bforget_ = nullptr, * bg_ = nullptr, * bproj_ = nullptr, * bq_ = nullptr, * br_ = nullptr;
    float * batt_ = nullptr, * bo_ = nullptr, * bf_ = nullptr, * bfraw_ = nullptr, * bfn_ = nullptr;
    float * blogits_ = nullptr, * bwts_ = nullptr;
    sycl::half * bact_ = nullptr;  // expert activations [pair][n_ff], f16 (the down GEMM reads f16 anyway)
    void P(const char * label, sycl::event e);
    // convolution-history update after a prompt chunk (verify mode: saves the chunk's inputs for commit instead)
    void bhist(const char * label, const float * raw, size_t rs, int slot, int off, int channels, int n);
    bool verify_ = false;
    int vn_ = 0;
    float * vraw_ = nullptr;     // [slot][VMAX][conv channels]: verify chunk inputs per slot
    float * vlogits_ = nullptr;  // [VMAX][vocab]
    float ** vhist_ = nullptr;   // device copy of hist_ (the per-slot pointers), for commit
    void embed(int n);           // embedding rows of btok_[0..n) into bxa_
    std::vector<float> vlogits_host_;

    // batched-decode verify path (VB in {2, 4, 8}, verify.cpp)
    void ensure_vraw();
    void init_verify();
    VMvJob * vjobs(const std::vector<VMvJob> & js);
    std::vector<VMvGroup> plan_vmv(const std::vector<VMvJob> & js);
    template <int VB> void run_vmv(const char * label, const std::vector<VMvGroup> & plan);
    template <int VB> void vvisit(const Visit & v);
    template <int VB> void vrecord();
    template <int VB> void build_vgraph(int bi);
    bool can_fast_verify(int n) const;
    int run_fast_verify(const std::vector<int> & tokens, int pos0);
    const std::vector<float> & verify_prefill(const std::vector<int> & tokens, int pos0);

    bool vuse_graph_ = true;
    bool vready_ = false;
    int max_vchunks_ = 0;
    int32_t * vtok_ = nullptr, * vpos0_ = nullptr, * vntok_ = nullptr;
    float * vxa_ = nullptr, * vxb_ = nullptr, * vprelude_ = nullptr, * vstore_ = nullptr;
    float * vin_ = nullptr, * vinn_ = nullptr, * vmsg_ = nullptr, * vmsgn_ = nullptr, * vctl_ = nullptr, * vnin_ = nullptr;
    float * vg_ = nullptr, * vproj_ = nullptr, * vqf_ = nullptr, * vrf_ = nullptr, * vatt_ = nullptr;
    float * vf_ = nullptr, * vfraw_ = nullptr, * vfn_ = nullptr, * vo_ = nullptr;
    int8_t * vfq_ = nullptr, * vaq_ = nullptr;
    float * vfqd_ = nullptr, * vfqs_ = nullptr, * vaqd_ = nullptr, * vaqs_ = nullptr;
    int8_t * vmxq_[3] = {};
    float * vmxqd_[3] = {}, * vmxqs_[3] = {};
    float * vact_ = nullptr, * vrouter_ = nullptr, * vwts_ = nullptr;
    int32_t * vids_ = nullptr, * vpairs_ = nullptr, * vtiles_ = nullptr;
    float * vpart_ = nullptr;
    float * vargmax_val_ = nullptr;
    int32_t * vargmax_idx_ = nullptr, * vargmax_out_ = nullptr;
    std::vector<VMvJob *> vjob_cache_;
    size_t vjob_next_ = 0;
    bool vjobs_only_ = false;
    std::unique_ptr<ExecGraph> vgraphs_[3];

    float * tgt_feats_ = nullptr;  // [4][tap_cap_][D] when taps are enabled
    int tap_cap_ = 0;
    TapCallback tap_cb_;

    std::vector<std::pair<const char *, sycl::event>> prof_events_;
    std::vector<std::pair<std::string, double>> prof_ms_;  // label -> total ms
    int prof_tokens_ = 0;
    void collect_profile();
};

}  // namespace ink

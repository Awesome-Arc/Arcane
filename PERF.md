# Performance notes

Measured on the Arc B580 (20 Xe2 cores, 128 KB shared local memory per core, SIMD16 sub-groups, ~456 GB/s),
oneAPI 2026.0, Unsloth UD-Q2_K_XL. Run-to-run noise is about ±10% on short runs: use >= 32 decode tokens or
>= 2k prompt tokens and repeat before trusting a difference. Correctness gate for every change:
`test-forward MODEL ref/p1 prefill` (and `graph` for decode) must report MATCH with KL in the 0.001-0.002 range.

## Where things stand (2026-11-29, Arc B580)

Through the server, temperature 1, 96k context, 4-bit KV. "Default" is the full-VRAM setup as installed: copy
drafting + the DFlash2 draft model (see [DFlash2 drafter](#dflash2-drafter-2026-11-28)).

| | llama.cpp Vulkan + DSpark | full VRAM (Q2_K_XL), default | full VRAM, speculative decoding off | offload (Q4_K_XL) |
|---|---|---|---|---|
| six coding requests x 2 seeds | | 103 tok/s | 65 tok/s | |
| generation, short context (new code) | 33-38 tok/s | 90 | 67 | 44 |
| generation at 4k / 12k / 30k / 90k (new code) | ~18 at 30k | 75 / 74 / 71 / 52 | 65 / 63 / 58 / 46 | 41 at 30k |
| file rewrites (copy-heavy edits) | | ~140 | 65 | |
| prompt 4k / 16k / 32k / 90k | ~225 at 4k | 984 / 943 / 883 / 705 | (same) | 609 / 590 at 4k / 16k |
| context | 32k (drafter) / 64k | 96k | 96k | 96k |

Other GPUs (contributor reports): Arc Pro B60 51 tok/s full VRAM (Q4_K_XL, 256k), 35 tok/s offload (1M);
Arc 140V (Lunar Lake) 21 tok/s, 226 tok/s prompt (Q4_K_M, 32k). See the README.

## Arc Pro B60: 128k coding-agent baseline

Measured at revision `ceb2403` with oneAPI 2026.2 (`bmg_g21` AOT), Inkling-2-Mini UD-Q4_K_XL, full-VRAM weights, and 8-bit KV.
The engine used 2,346 MiB for KV and 281 MiB for prompt buffers with 1,024-token chunks in a 131,072-token context.
One run of `bench/code_context.py`, restoring the empty engine snapshot after warmup, gave these rates (only engine time):

- Cold prefill, 130,048 tokens: **449.2 tok/s**.
- Uncached append, 1,024 tokens after a 129,024-token prefix: **309.6 tok/s**.
- Graph decode, 128 fixed source-code tokens after that prompt: **34.93 tok/s**.

The prompt corpus was the first 35 tracked `src/*.cpp` files from the llama.cpp checkout at `afe77e18fadc2e673c6a6299495a443e17378ce4`, wrapped as source reads.
Use the serving tokenizer verified by `server/tokenizer.sha256`.
The corpus SHA-256 was `494b1c2af5999b544ebaf1b2154ff81255b8dca137acd9b04ff88a448a06f652`.

```fish
set llama ~/llama.cpp
set rev afe77e18fadc2e673c6a6299495a443e17378ce4
begin
    printf 'Review the following source files and propose a focused change with tests.\n'
    for path in (git -C $llama ls-tree -r --name-only -z $rev src | string split0 | string match 'src/*.cpp' | head -n 35)
        printf '\n--- tool: read_file %s ---\n' "$path"
        git -C $llama show "$rev:$path"
    end
end > code-corpus.txt
```

### Packed XMX prefill

Stage `Kᵀ` and `V` in packed XMX operand layout and skip score masking only on full-attention tiles that need neither a causal mask nor relative bias.
KV dequantization still multiplies in float before casting to half, and neither the stored KV layout nor the decode kernel changes.

At 128k, the two-run medians were:

- Cold prefill: **449.2 → 488.0 tok/s (+8.6%)**.
- Uncached append: **309.8 → 347.1 tok/s (+12.1%)**.
- Graph decode: **34.91 → 34.92 tok/s (flat)**.

The repeat also copied out logits after the prefix, append, and final decode token; all three top-1 tokens matched the baseline engine and KL divergence was at most 0.00042.
Both versions used the same amount of VRAM.

On the same corpus with a 4,096-token prompt in an 8,192-token context, the two-run medians were 783.6 → 789.2 tok/s cold prefill, 757.0 → 764.7 tok/s for the append, and 57.78 → 57.82 tok/s graph decode.
Against llama.cpp CPU, the baseline and packed path both matched top-1 at all three checked steps in each of two short runs for each KV precision.
With 8-bit KV, the observed KL range was 0.0053–0.0513 before and 0.0065–0.0468 after.

### Decode bottleneck at 128k

In a separate synthetic profile at position 130,048, full attention took 11.57 ms/token, about 41% of summed kernel time.
Batching the per-head softmax reductions cut full attention to 11.31 ms/token but moved synthetic decode only from 28.88 to 29.07 tok/s; changing the work-group size and moving query quantization out of the attention kernel were slower.
These trials were not kept.

### Register-owned decode at 128k

The full-attention KV8 path for three query heads per KV head loads each V value once per chunk and accumulates all three heads in FP32 registers before reducing eight partials, avoiding local float atomics.
Sliding-window attention, KV4, and other query-to-KV head ratios keep the previous path.

On the same populated 130,048-token coding prompt in a 131,072-token context, graph decode improved from **34.85 to 40.00 tok/s (+14.8%)** over packed XMX prefill alone.
The new rate is the median of three 128-token decode runs restored from the same populated cache (39.99, 40.01, and 40.00 tok/s); the paired control ran once.
Cold prefill stayed at 488.0 tok/s, append at about 347 tok/s, and VRAM usage was unchanged.
At a 4,096-token prompt, the two-run decode median rose from 57.32 to 58.29 tok/s (+1.7%), with prefill and append within 0.1%.
Top-1 matched the control at the prefix, append, and final decode checkpoints at both depths, with KL at most 0.00076.
Against llama.cpp CPU, both KV8 builds matched all three top-1 checks in each of two short graph runs; with KV4 both builds had the same two matches and one mismatch.

In a synthetic kernel profile at 130,048 tokens, full attention dropped from 11.57 to 7.93 ms/token (-31.5%).
Prototypes for blocking K in the cache or scoring Q.K with XMX did not bring full-attention time down further and were not kept.

Prompt-lookup speculation was not enabled: the existing prompt-path verifier took 499 ms for a nine-token batch on a populated 128k-context cache, versus about 274 ms for nine serial steps.
Replaying proposals on one 512-token greedy coding completion indicated that this batch would need to verify in about 94 ms for a 20% overall gain after accounting for misses and rejected proposals.

## Lessons

1. **On this GPU the prompt kernels were limited by shared local memory (SLM), not by arithmetic.** The
   expert kernel decoded only ~85 G values/s (~16 GB/s of weights, ~5 TFLOPS of XMX) regardless of format.
   Switching off decode and XMX (`INK_EXP_SKIP=3`) still left 45% of the time: the plumbing was the cost.
2. **SLM bank conflicts.** Any staging loop where consecutive threads write addresses a multiple of 256 bytes
   apart serialises. Map consecutive threads to consecutive addresses in the *destination* layout:
   - K transposed into SLM for the attention XMX: consecutive threads take consecutive keys. Attention at a
     16k prompt went 9.7 s -> 5.0 s.
   - Weight decode into the XMX B tile (`sB[k][row]`): consecutive threads take consecutive rows
     (`n = item % GR`), not consecutive steps of one row. Projections 1.45 -> 0.89 s, down experts 1.27 ->
     0.97 s at 4k.
3. **SLM occupancy.** 128 KB per Xe-core is shared by the resident work-groups. 56 KB per group means two
   groups per core, too few to hide memory latency. Fixes that paid off:
   - Alias the accumulator buffer onto the weight tile after the k loop (expert kernel 56 -> 40 KB). 2k prompt
     391 -> 462 tok/s.
   - Attention: keep the output accumulators and the Q fragments in registers (`joint_matrix_apply` with
     row/col coordinates rescales the accumulators in place); SLM 64 -> 29 KB.
4. **Do not zero tiles that get overwritten**, and stage activations with vector loads (float4 -> half8).
   Expert gate_up 3.38 -> 2.01 s at 2k.
5. **Give every thread work.** IQ1_S decodes 128 values per step; 128 rows x 1 step left half of the 256
   threads idle. Decoding per 32-value sub-block (`iq1s_part`) gives 512 items: gate_up 2.64 -> 2.04 s at 4k.
6. **Expert tiles should match the tokens per expert.** At 512-token chunks an expert gets ~32 (token,
   expert) pairs on average; 64-pair tiles (GT=64) decode each expert's weights once per chunk instead of
   twice: 713 -> 800 tok/s at 4k even though SLM per group grows to 48 KB.
7. Bigger prompt chunks amortise weight decode: 256 -> 512 is +10-15%, 512 -> 1024 another +7%, but 1024 does
   not fit beside a 64k cache (prompt buffers ~1.9 GB).

8. **Decode experts: the activations, not the weights, were the traffic.** With a sub-group per expert row,
   every (row, expert) re-read the whole activation vector: ~2 GB per token for gate_up against 0.57 GB of
   weights. Fixes, in order of effect (2026-11-24, short-context decode 52.5 -> 62 tok/s):
   - `k_gate_up_r`: 4 rows per sub-group, lanes 0-7 gate / 8-15 up (same activation block), each activation
     block loaded once for the 4 rows. 56 -> 60 tok/s. 2 or 8 rows were slower.
   - `k_down_q8`: down with int8 activations and DP4A (Q2_0: 2-bit fields with activations stored in a matching
     permuted order; NVFP4: SWAR nibble -> int8, no tables), 2 rows per sub-group. -> 61.5 tok/s. 1 or 4 rows
     slower.
   - Balance lanes: split rows into 32-value units (`unit_q8`), so an IQ1_S row (18 steps) no longer leaves
     14 of 16 lanes waiting on 2.
9. **Decode attention:** load V 4 bytes per thread (8 key groups in parallel) instead of 1 byte, K in 16-byte
   loads: 30k decode 42.8 -> 45.9 tok/s. Still ~5 ms per token at 30k for ~0.5 GB, so there is room left.
10. Prompt buffers: gate-up and SITU fused (f16 activations straight from the XMX epilogue) and the expert sum
   done with float atomics into the output: buffers 142k -> 119k floats per token, same speed, slightly lower
   KL. The engine picks the largest prompt chunk that fits (1024 / 512 / 256 / 128) at start-up.

11. **Long-context decode attention (2026-11-25, 90k depth: 30 -> 42.6 tok/s, full attention 14.4 -> 7.7 ms).**
    Measured by switching phases off (`INK_ATT_DBG`: 1 skip scores, 2 skip P.V, 4 skip the partial sums).
    - Scores with DP4A: the query quantised to int8 once per work-group (for the 4-bit cache in [even | odd]
      order per 8 values, matching the nibbles of a K word); 96 DP4A per key instead of 384 FMAs with scalar
      local-memory query loads.
    - Head-major cache layout `[head][token][128]`: a work-group's keys are one contiguous run (was a 64-byte
      row every 512 bytes). 33.2 -> 35.0 tok/s.
    - The combine kernel ran 24 work-groups looping over ~350 chunks: now 8 chunk groups x 128 dims per head.
      1.4 -> 0.1 ms.
    - The P.V partials: per-key-group SLM rows (24-32 KB) cut occupancy, a tree reduction (12 KB + barriers) was
      slower still; local float atomics into one ratio x 128 buffer won, and fewest collisions came from a
      sub-group per (query head, key group): 10.5 -> 7.7 ms.
    - 128-thread work-groups for the sliding-window layers (1.97 -> 1.2 ms), 256 for full attention.
12. **4-bit KV cache** (`--kv-bits 4`, q4_0-style, f16 scale per 32 values, low nibble = even dim): KL vs
    llama.cpp 0.006-0.016 on the hardest step (8-bit: 0.001-0.002), top-1 unchanged; needles at 10/55/95% of
    90k and 4/4 facts of a 60k multi-needle test found. 96k context needs less VRAM than 8-bit at 64k.
14. Depth mix (`k_mix`): runs on only 1-3 work-groups, so its n back-to-back work-group reductions were pure
    latency; all n scores now in one pass (sub-group sums, one local-memory exchange, one barrier): attn/ffn mix
    0.5 -> 0.4 ms per token. The remaining small kernels (~2.5 ms/token over 48 visits) are launch/latency
    bound: kernel fusion is the next lever there.
16. **Decode P.V at depth was latency-bound, not bandwidth-bound** (2026-11-24): at 90k the full-attention
    P.V read V at ~74 GB/s (scores read the same bytes at ~170). A lane read 4 bytes (8 dims) of one key per
    step. Now a sub-group step covers 4 consecutive keys, a lane per (key, 32 dims): 16-byte loads, 256
    contiguous bytes per load instruction, partial sums folded with two sub-group shuffles. Decode 42.3 ->
    45.7 tok/s at 90k, 53.7 -> 56.0 at 30k, +1.7% at 2k.
15. **Prompt attention was limited by the relative-position bias, not by the matrix units** (2026-11-25, EU
    stall sampling): the softmax step read 16 bias values per (row, key) from global memory with distance-
    dependent addresses, and the sliding-window layers bias every key. Each K tile now stages the ~47 distances
    it needs into local memory with coalesced loads: attention -15% (16k: 4.16 -> 3.53 s), 16k prompt
    20.2 -> 19.1 s. Tried and slower: 32-query blocks with 512-thread work-groups (no register cost, but the
    K/V staging was not the limit and bigger groups wait longer at barriers: 4.41 s), 64-key tiles (5.13 s),
    the bias as a small XMX product per tile (3.69 s, and f16 bias), the row's bias weights in a register
    array (spilled: ~10 s). The prompt GEMMs (`k_xmm`, `k_gxmm`) show the decode kernels' pattern: 63-67%
    active, 27-42% of instructions are moves (weights unpacked into the XMX layout).
13. **Prompt buffers 119k -> 72k floats per token**: one pool for buffers with disjoint lifetimes within a
    layer visit (controller temporaries / attention buffers / FFN inputs and expert activations / second
    output), and the depth-mix states in f16. 96k + 4-bit + 1024-token chunks = 1303 MiB; the engine picks
    1024 whenever free VRAM allows (needs ~1.82 GB free after the weights), else 512.

## Tried and rejected

| Change | Result |
|---|---|
| Dense XMX tiles XT=128 (XMT=4) | slower than XT=32 for the projections |
| Transposed expert kernel (weights as the A operand, contiguous 16-byte decode stores) | gate_up -4%, down much slower |
| Expert row tiles GR=64 (more groups per core) | slower than GR=128 |
| Decode attention v2 (sub-group per key), v3 (flash-decoding) | slower than v1 (thread per key, shared GQA heads) |
| `k_down8` decode kernel | no gain (left in) |
| Decode down, float activations, flattened 4 experts per sub-group | slower than k_down8 |
| Decode down q8 split over 2/4 sub-groups per row, or 2 units in flight per lane | slower |
| Staging codebook tables in SLM (`INK_STAGE=1`) | no difference |
| Multi-row dense matrix-vector (Q8_0R/Q6_KR, generic step decoder or specialised) | slower or equal: dense rows are ~365 GB/s already |
| Prompt chunk 1024 at 64k (8-bit KV) | +7% but did not fit before the buffer pool (fits at 96k with 4-bit KV now) |
| Decode attention: 512 / 1024 keys per work-group (several keys per thread) | slower at every depth |
| Decode attention: P.V unrolled 2-4 keys, or 2 keys per sub-group with 16 dims per lane | equal or slower |
| Decode attention: tree reduction of the P.V partials | slower than local atomics |
| SWA decode chunk 128 (vs 64) | slower at every depth |
| SWA decode work-group 64 threads | slower, and broke the output (it writes one dim per thread: now a static_assert) |
| Decode P.V: one sub-group per key group for all 3 query heads (V read once) | equal (the repeats hit the cache) |
| Decode P.V: two 4-key steps in flight per lane | slower (registers) |
| Decode gate-up (IQ2_S, 187 GB/s): codebook lookups replaced by arithmetic (timing only) | no change: not lookup-bound |
| Decode gate-up work-group 64 / 128 / 512 threads (256 default) | no change |
| Speculative decoding on the prompt path (`verify`, kept, off) | 115-150 ms per verify of 1-16 tokens (7-9 decode steps): every expert's weights are decoded; needs small-batch expert kernels |
| llama.cpp SYCL backend, Strata 0.2.19/0.2.20, arcint | slower than llama.cpp Vulkan or cannot run the formats |

## Decode expert kernels: compute-bound, not memory-bound (2026-11-24, unitrace EU stall sampling)

`unitrace --stall-sampling` (intel/pti-gpu, built from source; needs `sysctl dev.xe.observation_paranoid=0`):

| Kernel | Active | Send / scoreboard stalls |
|---|---|---|
| gate-up IQ2_S (`k_gate_up_r`) | 65% (+12% pipe) | 17% |
| down NVFP4 (`k_down_q8`) | 78% | 9% |
| dense Q8_0 matrix-vector (`k_mv`) | 32% | 61% |

So the experts are limited by instruction throughput, the dense layers by memory. In the gate-up kernel the
dot products (dp4a) are ~3% of the instructions: moves (27-31%), 64-bit per-lane address arithmetic, and the
shifts/masks that build codebook indices are the rest. (An earlier "arithmetic only" experiment read 0.43 ms
because the compiler folded the 4 identical rows into one: misleading.) Kept: codebook entries read as two
32-bit words and scalar 32/16-bit weight loads instead of uint2 / byte-wise loads (interleaved results cost
strided moves): experts 6.25 -> 5.98 ms per token (IQ1_S gate-up 0.63 -> 0.48). Tried and no better: full
unroll, hand-pipelined loads, codebook in SLM, work-group 64-512, and a row per lane with the activations as
uniform loads (`k_gate_up_l`: IQ2_S 1.48 -> 2.04 ms, slower for every format). What is left is the decode
itself: a lossless re-encoding of the codebook formats into something cheaper to expand (e.g. a 4-bit
sign+level code, ~1.6x the bytes) would trade memory for instructions; not tried.

## Speculative decoding: first estimates (2026-11-24, before batched verification; superseded below)

Copy drafting (prompt lookup) on 37 traced opencode requests (16k generated tokens, `ARCANGEL_TRACE` +
`bench/draft_sim.py`): 1.90 / 2.08 / 2.18 tokens per step with 4 / 8 / 16 drafted tokens; tool calls that
repeat code reach 2.5-7.

Why that is not a 2x: in a MoE only the experts the batched tokens share are read once. Distinct experts per
offloaded layer among T consecutive tokens (opencode routing): T=2 82%, 3 73%, 4 66%, 8 51% of the reads of
T separate steps. Only the dense layers and the head (~1/5 of a step) are shared fully. With those costs
(`bench/spec_sim.py`, B580):

| Drafting policy | offload setup | full VRAM |
|---|---|---|
| draft 4 whenever any 2-token match | 0.96x | 0.98x |
| draft 4 when the last 8+ tokens match | 1.16x | 1.17x |
| draft 8 when the last 8+ tokens match | 1.18x | 1.17x |

The gain is on copying stretches (file rewrites, quoted code: ~1.5-2x there), nothing elsewhere. Deferred in
favour of the decode expert kernels (every token). What exists: `FastEngine::verify` + `commit` (batch through
the prompt path, rollback of the convolution history; `test-verify` checks both), but the prompt path costs
7-9 decode steps per verify (XMX tiles; the non-XMX fallback is slower still, 168 ms for 1 token). Building it
needs a batched decode path: per-token buffers and positions, sequential convolution with rollback, expert
kernels grouped by expert (shared experts read once), a batched CPU-expert path, a graph per batch size, and
the drafting / acceptance loop in the server.

### Early-exit self-drafting (2026-11-25, after 2DSD)

2DSD (Kim et al. 2026, "Two-Dimensional Speculative Decoding for Looped Language Models") drafts with a
looped model's own early loop passes plus a trained drafter, and reports 4-5x on Ouro on an H100. Its trained
parts (drafter, shared-KV fine-tune) do not exist for Inkling. The untrained part was measured
(`FastEngine::draft` / `ink_draft`, `bench/early_exit.py`; 6 traced opencode requests, 1.5k tokens):

| Draft | top-1 = full model | acceptance (sampling, p_full of the draft) |
|---|---|---|
| prelude + 1 of 3 loop passes + coda (24 of 48 visits) | 61-75% (75% overall) | 72% |
| prelude + 2 passes + coda (36 visits) | 68-77% (76%) | 72% |

High for a model never trained to exit early, and a second pass adds almost nothing. But with this MoE's
batch costs (shared experts only, see above) a draft-then-verify cycle barely pays: full VRAM 1.18x at best
(one draft token, verify reusing the draft's prelude and first pass), offload 1.0x (the CPU-expert layers are
all in the prelude and coda, so the draft carries their full cost). Plain verify is slower in both setups.
Not built.

## DFlash2 drafter (2026-11-28)

[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) is a block-diffusion drafter
trained for Inkling 2 Mini: 5 sliding-window layers over the target taps [5, 23, 41, 48], grouped dynamic convs
around attention and the MLP, the target's embedding and LM head, and a rank-256 selector that walks one path through
the top-16 candidates of 7 slots (SGLang's `DFlash2DraftModel`). `src/dflash2.cpp` runs it natively, from the BF16
`model.safetensors` rounded to Q4 blocks at load (266 MiB; ~45 MiB of state).

**Method.** `tests/dump_taps` saves a token sequence's taps; a NumPy reference of SGLang's forward pass measured
acceptance on recorded temperature-1 traces (a greedy draft d is kept with p(d), the chance the trace sampled d);
`tools/bench_spec` replays traces through the engine the way the server runs it and reports tok/s. The engine
reproduces the reference (2.88 vs 2.89 tokens per check, new-code trace); a Q4 drafter costs 1-2% acceptance.

**The policy is what makes it pay.** Checks are dear on this card (8 tokens = 3.4 decode steps at 2k, 4.0 at 80k:
batched tokens share only some experts), so checking every draft loses on most text. But the selector's
probability of its pick predicts acceptance well (0.98 at >= 0.99, 0.82 at 0.95-0.99, 0.21 at 0.2-0.4; fitting on
three traces and testing on the other three gave the same speed). Each draft checks 0, 1, 3 or 7 tokens, whichever
gives the most expected tokens per ms, from running averages of the measured step, check and draft costs per context
range. On top: the rest of a draft is reused when the tokens since its anchor all matched it (~15-20% of drafts),
and after a draft not worth checking the next 1, 2, 4 drafts are skipped.

| B580, UD-Q2_K_XL, 4-bit KV | plain | DFlash2, check every draft (7) | DFlash2 + policy |
|---|---|---|---|
| replay, 6 traces (11.9k tokens) | 67.6 | 63 | 84.5 tok/s (+25%), every trace faster |
| server, 6 requests x 2 seeds, 96k context, vs production (copy) 71.6 | | | 87.7 (+22%) with copy matches first |
| server, 87k-token prompt, 300 tokens, vs production 44.9 | | | 45.7 |

Per request type (server, vs copy-only production): new code +27%, explanations +20%, refactors +20%, edits
+31% (copy matches first, DFlash2 otherwise: 126 tok/s), TypeScript +31%, a prose-heavy answer +15%.

**GPU sampling** (`src/sample.cpp`, also for copy drafting and plain decoding): the server copied every checked
position's logits (200k floats) to Python and ran a NumPy softmax per position, up to ~8 ms per check of 8. Now
Gumbel-max over the full vocabulary on the device, acceptance with p(d) and the residual without d (lossless for
point-mass drafts); only token ids cross. Checked statistically (3,000 samples: frequencies within noise of the
softmax, acceptance 1.10% vs p(d) 1.19%, tokens with p < 1e-5 sampled 328 times against 340 expected). Requests
with top_p < 1 or top_k keep the Python path. Lesson: the Gumbel noise must be -log(-log1p(-w)), not
-log(-log(u)): the fast-math log returns 0 for u near 1, the noise becomes +inf, and a random vocabulary token
wins (junk in ~1 of 100 tokens in the first version; caught by reading the answers, not by the top-token test).
Fixing it also raised the server result from 83.8 to 87.7 tok/s (junk tokens derailed drafts).

**Draft cost: ~6 ms** (7 rows): LM head 2.3 ms, the drafter matmuls 1.5, attention 0.6, gate/up 0.6. Findings:
- the first gate/up kernel kept its 8-token accumulators in private memory (1,536 bytes per thread): 466 -> 118 us
  once the weight block is unpacked once per block and the token loop is small enough to unroll
- DSpark's LM-head kernel loads each 32-byte Q4_KR group per 32-block and uses half: a lane per 64-value group
  is 2x less traffic; the head is bound by re-reading the 7 activation rows (~4 GB of cache traffic per draft),
  so a lane per output row (activations broadcast to the sub-group) took it from 2.73 to 2.27 ms
- the same row-per-lane layout for the drafter's own matmuls is 5x slower (strided weight rows defeat coalescing)
- top-16 over 200k: 7 work-groups (0.55 ms) -> two stages over the whole card (0.17 ms)
- prompt chunks that end before the drafter's 2,048-token window are not injected (an 87k prompt reads as fast)

**Rejected:** fp16 XMX for the checks' dense layers (the idea: 8 tokens in one XMX tile instead of 8x the DP4A
work): 52.6 -> 80.9 ms for a check of 8. Converting the 2-8-bit weights to fp16 in local memory costs more than
the DP4A multiply-adds it replaces; tiny matrices (router, loop controls) also spread over 1-2 of 20 cores. Only
int8 XMX (weights stay int8, scales applied per 32-block) could pay.

**Caveat (all speculative modes):** a batched check computes the same model with a different summation order
(KL <= ~0.01 against single steps), so at temperature 0 a near-tie can come out the other way: greedy output with
copy drafting already differs from no speculation within the first few dozen tokens, and DFlash2 checks more often.

On by default for full-VRAM setups (the installer downloads it, pinned by revision and SHA-256; `run.sh` uses it
when the folder is there; `ARCANGEL_DFLASH2=off`, `install.sh --no-dflash2` or `--no-spec-dflash2` turn it off).
The server leaves ~330 MiB free for it while the engine sizes its prompt buffers, and serves without it if it
still does not fit. Measured on the B580 only; the policy measures each card's costs, so on other cards it
should at worst draft rarely.

**Checks at depth (later the same day).** A profile of a check at 80k: full attention 21.2 ms for 2 tokens and
33.8 ms for 8, against 5.8 ms in a decode step. The check's P.V gave each token its own sub-groups with 1-4
dims per lane (1-byte loads); striped by key with a lane per 8 dims (coalesced rows, read once for all query rows)
a check of 1 / 2 / 4 at 80k went from 1.87 / 2.11 / 2.77 to 1.35 / 1.63 / 2.36 decode steps, logits within the old
kernel's own run-to-run spread. The cost averages also got steadier (10% per sample, samples clamped to 0.5-1.5x
the estimate; 25% unclamped let single slow calls steer the policy). Final, server, temperature 1: six coding
requests 88.3 tok/s (copy drafting alone 71.6, plain ~65); generation at depth on a file-heavy new-code task,
default against speculative decoding off: short 79 / 67, 4k 67 / 65, 12k 64 / 63, 30k 63 / 58, 90k 48 / 46.

### Final benchmarks (2026-11-28, B580, server, temperature 1)

**Six coding requests**, two seeds each (`bench/requests`-style prompts at temperature 1: new code ~1,200 tokens,
an edit returning a 150-line file with one function renamed, a B-tree explanation with a class and tests, a
TypeScript LRU cache with tests, a refactor returning a whole file, mutex vs semaphore with C examples; all
contexts under ~2k tokens). Token-weighted over the 12 runs:

| tok/s | new code | edit | B-tree | TypeScript | refactor | explain | all |
|---|---|---|---|---|---|---|---|
| plain decoding | ~65 | ~65 | ~65 | ~65 | ~65 | ~65 | 65 |
| copy drafting only (the previous default) | 65.0 | 96.3 | 64.1 | 67.7 | 70.5 | 64.4 | 71.6 |
| copy + DFlash2 (default) | 86.8 | 119.9 | 75.0 | 92.2 | 85.7 | 75.8 | 88.3 |

The mix is short-context and two of six are copy-heavy rewrites, so 88 is a short-request figure, not a long
agent session's. **At depth** (a context of source files read as tool output, 4k-90k tokens, then a request for
new code: the hardest case for drafting), two seeds each, 500 tokens:

| tok/s | short | 4k | 12k | 30k | 90k |
|---|---|---|---|---|---|
| speculative decoding off | 67.0 | 65.1 | 62.7 | 58.2 | 46.3 |
| default, before the check-attention fix | 76.1 | 64.8 | 69.0 | 56.9 | 45.8 |
| default, final | 78.8 | 66.6 | 64.1 | 62.5 | 47.9 |

Runs vary by ~5% (the sampled text differs): the 4k and 12k gains are within that. Acceptance falls with a
file-heavy context (60-75% of drafted tokens kept, against ~78% on the six requests), and checks cost more.
Prompt reading is the same with and without the drafter (it only takes the last 2,048 tokens of a prompt).

**Prompt reading** (`bench-prefill`, chunks of 1024, two runs each, within 1%): 984 / 943 / 883 / 705 tok/s at
4k / 16k / 32k / 90k, against 918 / - / 835 / 682 before alpha2beta's packed XMX B-tile staging (PR #7: the
GEMM weight tiles staged in the XMX packed layout; logits identical on Q4_K_XL, MATCH on Q2_K_XL).

**HumanEval** (EvalPlus HumanEval+, 164 tasks, EvalPlus's chat instruction, greedy, reasoning effort low, up to
4,096 tokens, through the server; the generated code run in a bubblewrap sandbox without network):

| | HumanEval | HumanEval+ | generation | truncated |
|---|---|---|---|---|
| default (copy + DFlash2) | 94.5% (155) | 90.2% (148) | 92.1 tok/s (128.6k tokens in 23.3 min) | 5 |
| speculative decoding off | 93.3% (153) | 89.6% (147) | 67.2 tok/s (130.9k tokens in 32.5 min) | 7 |

+37% on a standard benchmark, scores equal within the greedy near-tie noise (a batched check sums in another order,
so a few answers differ; neither is more right on average).

**Acceptance study** (NumPy reference of SGLang's DFlash2 on recorded traces, greedy draft scored against the
temperature-1 samples), tokens per check with 7 drafted, full precision / 4-bit drafter:

| trace | DFlash2 | copy drafting (server settings) | copy first, else DFlash2 |
|---|---|---|---|
| new code | 2.92 / 2.89 | 1.03 | 2.91 / 2.89 |
| file edit | 4.50 / 4.42 | 2.56 | 6.22 / 6.19 |
| explanation + code | 3.17 / 3.13 | 1.04 | 3.15 / 3.10 |
| all | 3.56 / 3.50 | 1.39 | 3.90 / 3.86 |

Cut to 1 / 3 / 5 drafted tokens: 1.70 / 2.60 / 3.14 (4-bit). The published H200 figure (4.8 on HumanEval) is for
the BF16 target; this one is a 2-bit quantization the drafter was not trained against.

**Replay** (`tools/bench_spec`, the server's loop on fixed text, six traces, 11.9k tokens): plain 67.6, every
draft checked (7) 63, policy 82.8, + draft reuse 83.5, + back-off 84.5 tok/s (~15-20% of drafts reused, every
trace faster than plain). With the final cost averages 83.9 (25% unclamped averages had dropped it to 82.7).

**Docker:** the container starts the server without run.sh, so it ran without speculative decoding; the server
now reads ARCANGEL_SPEC / ARCANGEL_DFLASH2 from its environment and the installer's Docker route puts the drafter
in the mounted model folder: 85-101 tok/s on a short coding request in the container (67 before).

**Offload setup:** speculation stays off there; a batched CPU-expert prototype showed the CPU half is nearly
compute-bound on a 6-core Zen 3 (a check of 8 = 5.8x a token): see [docs/offload_speculative.md](docs/offload_speculative.md).

**The check's attention, part 2 (2026-11-29).** Local memory sets how many attention work-groups share a core: the
striped P.V's sums allocated for the sliding-window kernel too (where the per-token layout is used) took its check
of 8 from 3.8 to 6.2 ms; now only the full-attention kernel has them, and the sliding-window kernel keeps the
per-token P.V. Checks of 1 / 4 / 8 at 80k: 28.1 / 48.3 / 82.8 ms (per-token layout everywhere: 38.9 / 57.6 / 98.0).
Staging the relative-bias rows of a chunk in local memory (as the prompt attention does) was slower for the same
reason (+2.7 ms a check of 8).

**Rejected: int8 XMX for the check's Q8_0R matmuls.** The weight rows as XMX's A operand (8 x 32 int8 straight
from the value plane), the 8 tokens as B (padded to 16, packed once per input), a dpas per 32-block plus the
per-row / per-token block scales: correct (same KL), but 138 us a call against 33-67 for DP4A, latency-bound even
split-K over 16 sub-groups with the tile staged in local memory. At 8 tokens the DP4A kernel is already near the
memory floor for int8 weights (~50 us for ~20 MB), so XMX can win at most ~25% there; the check's cost is in the
experts (47%: IQ2 decode, not the dot products), the other dense formats and the head (~28%).

**Faster draft and check head (2026-11-29).** Replay (six traces) 86.0 -> 90.6 tok/s:
- the draft, 6.0 -> 4.0 ms: the drafter's LM head with 4 rows a sub-group and coalesced row loads (2.27 -> 1.46 ms),
  its matmuls with 2 rows a sub-group (1.55 -> 1.03 ms; 1 row 1.55, 4 rows 1.1), gate/up with 2 rows (0.59 -> 0.46
  ms); replay 86.0 -> 88.5
- the check's LM head with the same 4-rows layout (2.81 -> 1.79 ms a check of 8), and Q5_K dense weights on the
  DP4A batch path instead of the float path: checks of 4 / 8 from 2.17 / 3.46 to 2.10 / 3.32 decode steps; replay
  88.5 -> 90.6

**Cheaper checks (2026-11-29).** First a ceiling test: the check's IQ2 / IQ1 expert unpacking replaced by a plain
2-bit shift-and-mask of the same bytes (no codebook lookups; wrong values, timing only) took a check of 8 from 49.4
to only 45.8 ms. The codebook decode is ~7% of a check, not the bulk, so a faster unpack (the GRIMOIRE-style
rewrite) cannot pay for itself. Per part against a decode step (check of 8 at 2k):

| | step | check of 8 | ratio | from the routing |
|---|---|---|---|---|
| expert gate-up | 3.29 ms | 14.2 | 4.3x | ~4.1x (8 tokens touch ~4.1x a step's experts) |
| expert down | 2.08 | 10.9 | 5.2x | ~4.1x |
| dense projections | 3.10 | 7.6 | 2.4x | ~1-1.3x (read once for 8 tokens) |
| attention output | 1.04 | 2.2 | 2.1x | ~1-1.3x |

Floor for a check of 8 with the step's per-expert efficiency: ~2.3 decode steps. A +40-50% target needs ~1.6,
below what the routing allows on this card. Changes (all reloads of the 8 tokens' activations):
- dense check matmuls (`k_mv_batch_q8r`) with 2 rows a sub-group (4: slower), IQ3_XXS on the int8 path (0.78 ->
  0.25 ms): Q8_0 3.92 -> 2.82, Q6_K 1.87 -> 1.54, attention output 1.89 -> 1.49
- expert gate-up and down with 4 rows a sub-group (2 / 2: 47.1 ms, 4 / 4: 44.7, 8 / 4: 46.0), the rows' blocks
  decoded first and each token's activations loaded once for all of them, up to 8 tokens an expert tile (was 4:
  a popular expert was unpacked twice): down 10.9 -> 8.1
- the loop-control update (`k_vctl_up`) with a lane per (row, token) instead of 16 sub-group reductions a row:
  0.76 -> 0.31 ms

Checks of 2 / 4 / 8: 22.3 / 31.2 / 49.4 -> 21.6 / 28.5 / 41.2 ms (1.47 / 1.93 / 2.79 decode steps); at 80k
48.3 / 82.8 -> 44.5 / 72.9 ms for 4 / 8. Replay (six traces): 90.6 -> 96.3 tok/s (86.0 at the start of the day,
+12%). Server, temperature 1, the same benchmarks as the final ones above (speculative decoding off unchanged:
the decode step did not change):

| tok/s | new code | edit | B-tree | TypeScript | refactor | explain | all |
|---|---|---|---|---|---|---|---|
| default, 2026-11-28 | 86.8 | 119.9 | 75.0 | 92.2 | 85.7 | 75.8 | 88.3 |
| default, cheaper checks | 94.5 | 143.4 | 81.9 | 106.8 | 99.1 | 94.8 | 103.3 (+17%) |

At depth (new code, two seeds, 500 tokens), short / 4k / 12k / 30k / 90k: 78.8 / 66.6 / 64.1 / 62.5 / 47.9 ->
89.8 / 75.4 / 74.3 / 70.7 / 52.0. More than the replay's +12%: some is sampling (the text differs run to run),
some is the policy checking more and longer drafts once checks are cheaper, which a fixed-text replay
understates. Routing measured on the six traces (`tests/route_stats`, `bench/route_stats.py`): a check of 2 / 4
/ 8 touches 12.8 / 19.9 / 30.1 distinct experts a visit (80 / 62 / 47% of separate steps'), half of them for one
token; per expert a check costs about what a step does, so XMX for multi-token experts could save ~10% of the
experts at most. Left alone: the mix kernels (a work-group per token and slot, latency-bound, ~0.3 ms each at most) and a
two-stage draft head (slots 4-7 only when worth it: ~0.6 ms on some drafts, loses the draft reuse).

**Next:** int8 XMX for the LM head (~1.5 ms of the draft) and the check's dense layers; the check's experts and
attention at depth (a check of 8 is still 4.2 steps at 80k); arbitration between copy matches and DFlash2
on refactors (copy proposals of code being changed are kept less often); the Docker route (the drafter folder
is not mounted in the container yet).

## Offload setup (2026-11-24, UD-Q4_K_XL on the B580)

- Placement: the 12 single-pass layers' experts (8.3 GiB) in pinned RAM: half of the expert bytes, a quarter
  of the per-token expert reads (the loop core runs 3x). GPU weights 8.1 GiB, less than Q2_K_XL's 8.5.
- GPU reading the experts over PCIe: ~6-9 GB/s, decode ~11-17 tok/s. CPU computing them (AVX2 int8): 0.53
  GB per token at ~37 GB/s (DDR4 dual channel, 6 threads; 3 threads slower, 12 no faster): 32 tok/s.
- Hot-expert cache: routing in the offloaded layers is skewed (top 8 / 16 / 32 of 128 experts per layer
  serve 29 / 44 / 64% of activations on opencode traffic; a recency cache does worse than frequency). The
  cached chosen experts run on the GPU concurrently with the CPU: CPU 13.9 -> 9.9 ms per token at 8 slots,
  36-37 tok/s. Auto size = free VRAM above 768 MiB (13 slots at 96k).
- Pitfalls found: q.memcpy between two host buffers goes through driver staging (minutes for 8 GiB: use
  memcpy); with vm.swappiness 150 the model file's page cache made the kernel swap the experts out, so the
  GPU's reads stalled (prompt reading > 5 min for 4k tokens): the loader drops copied file pages when
  offloading; a Q8_0 embedding was repacked but read in the file layout (garbage, then a GPU hang).
- Prompt reading: the GPU read each chunk's offloaded experts over PCIe (8.6 GB/s): 368-385 tok/s at 4k. Now
  each offloaded expert tensor is copied into the cache's VRAM by the copy engine (14.1 GB/s) before its
  kernel: 470 tok/s at 4k, 452 at 16k; the cache is refilled after the prompt (~60 ms).

## KV cache

Selectable: `--kv-bits 8` (int8) or `4` (default in the service, 96k context); layout head-major
`[kv head][token][128]`, one f16 scale per 32 values. The 8-bit notes:
int8 with one f16 scale per 32 values (q8_0-style), every slot. Accuracy vs llama.cpp unchanged (KL within
noise of the f16 cache); decode at 30k improved 38 -> 41 tok/s (half the bytes per key). 64k fits; 32k with an
f16 cache was the limit before. f16 source backup: `src.bak-f16kv/`.

## Decode profile (reference points, 2026-11-24)

Short context, 16 ms per token: experts ~5.9 ms (gate_up IQ2_S 1.5, NVFP4 down 1.3), projections + wo ~3.5
ms (~365 GB/s), head 1.0 ms (Q4_K, 264 GB/s), ~3 ms of small per-visit kernels (mixes, controllers, router,
norm; 48 visits each), attention 1.5 ms at 0 rising to ~6.5 ms at 30k. The whole token reads ~2.7 GB of
weights: 5.9 ms at full bandwidth. Profile with `bench-decode MODEL 32 32768 profile START` (profile timings
of small kernels are distorted; trust graph-mode wall time).

Note: `swa_chunk` / `INK_SWA_CHUNK` has no effect on graph-mode runs (the graph is recorded at construction).

## VRAM headroom

The desktop (Hyprland, quickshell, Chromium) holds ~1 GB of VRAM and it moves: after the weights load, free
VRAM has measured 1.8-2.2 GB. 64k context needs ~1.3-1.5 GB plus the 512 MiB margin, so start-up at 64k can
fail when the desktop is busy (the planner refuses rather than spill).

## Lunar Lake iGPU (Arc 140V / lnl_m) and UD-Q4_K_M optimizations (2026-11-26)

Measured on an Intel Core Ultra 7 258V (Arc 140V iGPU, 8 Xe2 cores, 128-bit LPDDR5X-8533, 30.88 GiB OS-visible UMA), oneAPI 2026.0, Unsloth `UD-Q4_K_M` (32k context). Sustained GPU read bandwidth on `Q8_0R` dense kernels is **103-106 GB/s** (`proj:Q8_0R` 9.78 ms, `head:Q8_0R` 4.64 ms, `wo:Q8_0R` 3.62 ms). `UD-Q4_K_M` reads **3.95 GB** of active weights per decoded token (~37.2 ms / 26.9 tok/s bandwidth ceiling).

All kernel/numeric changes were verified against pre-edit `libinkling.so` logits on a 16-token prefill + 8 greedy decode steps (`prefill` KL `0.000000`, decode steps KL `0.000016-0.001493`, 9/9 top-1 token matches, and `ink_step_argmax` matching `np.argmax`).

### Summary of changes

- **UMA memory handling (`src/device.cpp`, `src/model.cpp`):** On `host_unified_memory` devices, Level Zero's `ext_intel_free_memory` reports raw Linux `MemFree` (ignoring reclaimable file page cache and the TTM shrinker pool), causing `Model::check_fits` to reject loads falsely; skipping `free_memory` on UMA falls back to `total_bytes`. Enabling `g_release_on` on UMA drops mmap'd GGUF page cache (`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`) after GPU upload so unified memory does not hold a duplicate ~16 GB copy. CPU expert offloading (`INK_OFFLOAD`) is not used on UMA because CPU and GPU share the same LPDDR5X bus and package TDP.
- **`gate_up:NVFP4R` DP4A + `INK_GUR=2` (`src/fast.cpp`, `CMakeLists.txt`):** Added `q::NVFP4R` to `has_q8()` and `k_gate_up_r` using `fp4x4()` + `dot_acc` (`dp4a`) with 4-row activation reuse (`18.08 -> 12.60 ms` at `INK_GUR=4`, `-> 12.13 ms` at `INK_GUR=2`). `CMakeLists.txt` sets `-DINK_GUR=2` only when `INK_AOT_TARGETS STREQUAL "lnl_m"`, keeping `INK_GUR=4` on discrete Battlemage.
- **`down:NVFP4R` (`8.66 -> 7.51 ms`, `src/quant.h`, `src/fast.cpp`):** Replaced `sycl::ldexp` in `q::ue4m3()` with bit-identical IEEE-754 bit-cast math, simplified `fp4x4()` byte-wise negation, shared `nvfp4_q8_dot()`, and hoisted `int4` activation loads out of the row loop in `k_down_q8()`. (`INK_DR=4` tested slower at `8.75 ms`, so `INK_DR=2` was kept.)
- **`Q5_K` -> `Q5_KR` repacking + DP4A (`2.64 -> 1.43 ms`, `1.33 ms` at `INK_GUR=2`, `src/quant.h`, `src/model.cpp`, `src/kernels.h`, `src/fast.cpp`):** Added planar `Q5_KR` repacking (16 B low nibbles, 8 B `[qh u32, sc, m]`, 4 B `d`/`dmin`), `lane_dot`/`step_decode`, and `unit_q8x` DP4A; also sped up 2048-token prefill from `174.8` to `198.2 tok/s` (`chunk=256`).
- **Server latency (`14.94 -> 20.81 tok/s` live greedy, `src/fast.*`, `src/capi.cpp`, `server/inkling_server.py`):** Added 2-stage GPU `k_argmax` (`step_argmax` / `ink_step_argmax`) transferring 4 bytes instead of 804 KB of logits on greedy (`temperature <= 0`) decoding, replaced O(N^2) full-block `OutputParser._flush()` detokenization with O(1) incremental anchor-window decoding, and skipped the extra final `step()` when hitting `max_new` or `n_ctx`.

| Benchmark (`UD-Q4_K_M`, 32k ctx, Arc 140V) | Before | After |
|---|---|---|
| Decode (`graph`, 8-bit KV, pos 0) | 17.90 tok/s (55.87 ms) | **21.08 tok/s (47.44 ms)** |
| Decode (`graph`, 4-bit KV, pos 0) | 17.91 tok/s (55.84 ms) | **21.10 tok/s (47.40 ms)** |
| Decode (`graph`, 8-bit / 4-bit KV, pos 16000, `INK_GUR=4`) | 16.04 / 16.31 tok/s | **18.33 / 18.56 tok/s** |
| Prefill (2048 tokens, `chunk=256` / `512`, `INK_GUR=4`) | 174.8 tok/s (`chunk=256`) | **198.2 / 225.8 tok/s** |
| Live server (`--chunk 512 --kv-bits 8`, greedy 512 tok) | 14.94 tok/s (mean) | **20.81 tok/s** (24.61 s) |

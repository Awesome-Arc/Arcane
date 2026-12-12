# Speculative decoding for the offload setup (planned, parked)

Status, 2026-11-28: copy drafting and DFlash2 are on by default for full-VRAM setups and switched off with
`INK_OFFLOAD` (the server prints "speculative decoding: off (not supported with expert offloading)"). This note is
what it would take to turn them on for the offload recipes (UD-Q4_K_XL with the experts of some layers in RAM).

## Why it is off

1. **The fast batched check does not run with offloaded experts.** `FastEngine::can_fast_verify` is false when
   `cpu_` is set, so `verify` falls back to the prompt path: 7-9 decode steps per check, more than any drafting
   recovers.
2. **The CPU expert path takes one token.** `cpu_experts()` runs the offloaded layers' routed experts for the
   current token between GPU graph segments (`run_step`: segment, wait, CPU experts while the GPU runs the cached
   experts, next segment). A check of n tokens needs the CPU side for n tokens.
3. **VRAM.** The offload recipe gives what is left to the hot-expert cache (`ARCANGEL_EXPERT_CACHE_MB`, default:
   what is free); the drafter's ~0.3 GiB comes out of it.

## Plan

1. **Segmented check graphs.** Record the VB = 2 / 4 / 8 verify graphs (`build_vgraph`) split at the offloaded
   layers, as `record()` splits the decode graph (`split` / `split_cache`): each segment ends where an offloaded
   layer's routed experts start, and the cached-expert part runs in its own segment while the CPU works.
2. **Batched CPU experts.** `cpu_experts` for n tokens: group the (token, expert) pairs by expert (as the GPU
   `k_vgroup` does), unpack each expert's NVFP4R / Q8_0R rows once and apply them to all its tokens (AVX2 int8 dot
   products against the n quantized activations), add the weighted results per token. Distinct experts among 8
   consecutive tokens are ~51% of 8 separate steps' (opencode routing, PERF.md), so a check of 8 costs ~4x a step's
   CPU work, not 8x.
3. **Copy the hot-expert cache logic** so cached experts of offloaded layers still run on the GPU inside the check.
4. **Then nothing else changes:** `verify_sample` / `commit`, the taps (the verify path already writes them),
   DFlash2 and its policy (it measures the step / check costs per depth range and decides from those).
5. **Measure** with `tools/bench_spec` on the six traces in the offload recipe; drop the `INK_OFFLOAD` switch-off in
   the server only if every trace is at least level.

## Expected

From the offload cost model (`bench/spec_sim.py`: step ~27 ms; a check of 4 ~2.4 steps, of 8 ~3.9) the check costs
relative to a step are close to full VRAM's (2.1 / 3.4), and a 6 ms DFlash2 draft is relatively cheaper (~0.2 steps
against ~0.4). With the same acceptance, roughly +10-20% over the offload setup's 44 tok/s; an estimate until
measured. Biggest risk: the CPU side of a check (step 2) being slower than the model says (memory bandwidth of the
host RAM, not compute, bounds it).

## Prototype result (2026-11-28): parked on a 6-core Zen 3

On the branch `offload-spec-prototype`: `CpuExperts::run_batch` (tokens grouped by expert, each distinct expert's
rows read once, multi-vector AVX2 dots) and `tests/bench_cpu_experts` (real routing from `INK_ROUTE_LOG`, random activations, outputs compared: relative
difference <= 7e-8). Ryzen 5 5600X, DDR4, UD-Q4_K_XL with layers 0-5 and 18-23 in RAM, per offloaded layer:

| Tokens | distinct experts | n one-token calls (6 threads) | batched, 6 threads | batched, 12 threads |
|---|---|---|---|---|
| 1 | 100% | 1.01 ms | 0.95 | 1.05 |
| 2 | 81% | 1.95 | 2.41 | 2.05 |
| 4 | 64% | 3.93 | 4.08 | 3.43 |
| 8 | 49% | 7.92 | 6.95 | 5.77 |

The overlap is real (8 tokens touch 49% of 8 steps' experts), but one token's 1.0 ms per layer reads 36 MB,
~36 GB/s, the DDR4 limit, with the six cores' arithmetic just keeping up: the CPU side is nearly compute-bound
already, so halving the reads moves the limit to the multiply-adds (the same per token in both paths). A check of
4 would cost ~2.2-2.7 decode steps and DFlash2 averages ~2.6 tokens for it: 0.9-1.07x at best. Not built further.

Worth revisiting with a CPU that has more cores, AVX-512 VNNI (int8 dot products in one instruction) or DDR5, or
with a cheaper batched kernel (unsigned activations against the signed 4-bit weights: no per-token sign ops,
~1/3 less arithmetic; safe from int16 saturation for NVFP4's +-12 range, not for Q8_0). Re-run
`bench-cpu-experts` first: the check costs above follow directly from its table.

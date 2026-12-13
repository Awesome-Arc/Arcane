# Arcane

**Intel Arc (SYCL) inference engine.** Arcane is an amalgamation of the Awesome-Arc projects: an inference engine
written for local models and one GPU family, Intel Xe2 — the Arc B570 and B580, the Arc Pro B50, B60 and B70, and
the Arc 140V integrated in Lunar Lake laptops. It serves an OpenAI-compatible API, so [opencode](https://opencode.ai)
and other coding agents can use it directly.

Two model families are supported:

- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** — the model it was originally written
  for. On an Arc B580: 100+ tok/s on coding tasks and ~140 when rewriting files, still 52 tok/s with 90k tokens of
  context, and prompts read at 700-980 tok/s. That is about three times llama.cpp's generation speed on the same
  card, four times at 30k, and four times its prompt speed.
- **Qwen4-35B-A3B** (UD-Q4_K_XL GGUF) — MoE support with GPU-resident experts, integrated dense/expert kernels and
  GPU sampling, ~36 tok/s decode on a B580-class card at 128k context.

Also shared: speculative decoding with three drafters (copy drafting, DSpark, DFlash2), 4/8-bit K/V caches, expert
offloading, and a server that logs live prefill/decode rates per request plus llama.cpp-style timing totals.

- **Two setups per card.** Everything in VRAM for speed, or part of the model in system RAM for a better
  quantization or more context.
- **One-command install.** `./install.sh` detects the card, picks the right model, and sets up the server and
  opencode. Native or in Docker.

## Contents

- [Quick start](#quick-start)
- [Supported GPUs](#supported-gpus)
- [Performance](#performance)
- [Using Arcane](#using-arcane)
- [Docker](#docker)
- [Requirements](#requirements)
- [How it works](#how-it-works)
- [Development](#development)
- [Acknowledgements](#acknowledgements)

## Quick start

```
git clone https://github.com/Awesome-Arc/Arcane && cd Arcane
./install.sh
```

The installer asks which card you have (it detects it), which setup you want (full VRAM or offload, see
[below](#supported-gpus)) and, if Docker is available, whether to run natively or in a container. It shows
a plan, and after one "Go ahead?" it:

1. installs the compiler and GPU runtime if they are missing (asks for your password), or builds a Docker image
2. downloads the right model from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF),
   or reuses a copy already on disk, and the DFlash2 draft model for speculative decoding (full VRAM, 1 GB;
   `--no-dflash2` skips it)
3. builds the engine for your card (a few minutes)
4. sets up the `arcangel` service and, if you use opencode, adds the model to it
5. starts the server and checks that it answers

Then, in opencode, pick **Inkling 2 Mini (Arcane)**. Running the installer again is safe and is also how you
change card or setup. `./uninstall.sh` removes the service, the opencode entry and the settings (the model is
kept unless you add `--models`).

<details><summary>Options for scripted installs</summary>

`./install.sh --help` lists them all. The main ones:

| Option | Effect |
|---|---|
| `--card ID`, `--setup vram\|offload`, `-y` | install without questions (`--list-cards` shows the IDs and recipes) |
| `--docker` / `--native` | choose how it runs |
| `--model FILE` | use a GGUF you already have |
| `--ctx N`, `--kv-bits 4\|8`, `--port N` | override the recipe |
| `--no-service`, `--no-opencode`, `--no-deps` | skip a step |
| `--build-only` | only install the tools and build (no GPU needed) |

</details>

### Qwen4 by hand

Qwen4 runs through the same server with the `libarcane.so` core:

```
cmake -B build -DCMAKE_CXX_COMPILER=icpx && cmake --build build   # builds libarcane.so
python3 server/inkling_server.py \
  --lib build/libarcane.so --arch qwen4 \
  --model path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --name qwen4-35b-a3b-arcane --n-ctx 131072 --kv-bits 4 --chunk 256 \
  --reasoning-effort low --temperature 0.6
```

`--lib build/libinkling.so --arch inkling` (or `--arch auto`) serves Inkling 2 Mini the same way.
Speculative decoding with a DSpark GGUF: `--spec-dspark path/to/dspark.gguf`.

> **Naming note:** Arcane grew out of the ArcAngel project, and a few artifacts still carry the old
> name — the installer writes `~/.config/arcangel/arcangel.env`, the `arcangel` systemd service and
> the `ARCANGEL_*` environment variables. They are Arcane's; the renaming is incremental.

## Supported GPUs

Every card has two recipes ([cards.tsv](cards.tsv)), and the installer asks which one you want:

- **Full VRAM**: the whole model on the GPU. The fastest, but the GPU's memory decides the quantization and
  the context.
- **Offload**: the experts of the 12 layers that run once per token stay in pinned system RAM, and the CPU
  computes them while the GPU does the rest. That leaves room for a better quantization (B570, B580, B50) or
  far more context (B60, B70). Generation is about 1/3 slower, and it needs ~32 GB of system RAM.

| GPU | Memory | Full VRAM: model, context, K/V cache | Offload: model, context, K/V cache | Tested |
|---|---|---|---|---|
| Arc B570 | 10 GB | UD-IQ1_S, 32k, 4-bit | UD-Q4_K_XL, 32k, 4-bit | not yet |
| **Arc B580** | 12 GB | UD-Q2_K_XL, 96k, 4-bit | UD-Q4_K_XL, 96k, 4-bit | **both** |
| Arc Pro B50 | 16 GB | UD-Q2_K_XL, 256k, 8-bit | UD-Q4_K_XL, 256k, 8-bit | not yet |
| **Arc Pro B60** | 24 GB | UD-Q4_K_XL, 256k, 8-bit | UD-Q4_K_XL, 1M, 4-bit | **both** (contributor) |
| **Arc Pro B70** | 32 GB | UD-Q4_K_XL, 512k, 8-bit | UD-Q4_K_XL, 1M, 8-bit | **full VRAM** (contributor) |
| **Arc 140V** (Lunar Lake iGPU) | 32 GB shared | UD-Q4_K_M, 32k, 8-bit | UD-Q2_K_XL, 96k, 4-bit (no offload: memory is shared) | **full VRAM** (contributor) |

The untested recipes were sized from each card's memory. If one does not fit, for example because your
desktop uses more VRAM, re-run the installer with a smaller `--ctx` or with `--kv-bits 4`. If you run one of
them, please report how it went.

<details><summary>Why these quantizations</summary>

- Q8_K_XL is not offered: its experts are the same NVFP4 as Q4_K_XL's in layers 0-19, and it only widens the
  dense layers and layers 20-23 (already Q8_0 in Q4_K_XL) to BF16. So the larger cards spend their memory on
  context instead.
- Q3_K_XL, IQ3_XXS and IQ4_XS use weight formats the engine does not support yet (Q3_K, IQ3_S, IQ4_NL).
- The B570's offload recipe keeps one more looped layer in RAM, to fit in 10 GB.

</details>

## Performance

### Arc B580 (12 GB), full VRAM

UD-Q2_K_XL, 96k context, 4-bit K/V cache, the default setup (with speculative decoding). Measured 2026-11-29
through the server at temperature 1; llama.cpp (Vulkan, with its DSpark draft model) on the same card with the
same model.

| Generation | Arcane | llama.cpp |
|---|---|---|
| coding requests, short context | **103 tok/s** (~140 when rewriting files) | 33-38 tok/s |
| new code with 4k of context | **75** | |
| at 12k | **74** | 17-21 (a real opencode session) |
| at 30k | **71** | ~18 |
| at 90k | **52** | does not fit |

| Prompt reading | Arcane | llama.cpp |
|---|---|---|
| 4k tokens | **984 tok/s** | ~225 tok/s |
| 16k | **943** | |
| 32k | **883** | |
| 90k | **705** (131 s) | does not fit |

**Speculative decoding** (on by default in the full-VRAM setups) guesses several tokens ahead and checks them in
one batch: the output is the same, only faster. Copy drafting repeats text from the conversation (file rewrites,
quoted code in edits), and the [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) draft model, a
small drafter trained for Inkling 2 Mini, guesses new text; a draft is only checked as far as its own confidence
says will pay, so the gain is largest on short contexts and edits, and smaller deep in a long one. DFlash2 takes
0.3 GB of VRAM (a 1 GB download); `ARCANGEL_DFLASH2=off` or `install.sh --no-dflash2` leaves it out. All
measurements, with and without each part: [PERF.md](PERF.md#where-things-stand-2026-11-29-arc-b580).

### Arc B580, offload

UD-Q4_K_XL, 96k context, 4-bit cache, Ryzen 5 5600X with 32 GB of DDR4.

| | Offload (Q4_K_XL) | Full VRAM (Q2_K_XL), default, for comparison |
|---|---|---|
| Generation, short context | 44 tok/s | 79 tok/s |
| Generation at 30k | 41 tok/s | 63 tok/s |
| Prompt reading, 4k / 16k | 609 / 590 tok/s | 984 / 943 tok/s |
| Weights on the GPU / in RAM | 8.1 / 8.3 GiB | 8.5 / 0 GiB |

The CPU half reads the offloaded experts at what dual-channel DDR4 delivers (~37 GB/s); faster RAM (DDR5)
speeds it up directly. On replayed real opencode traffic generation is a few tok/s lower than in the
benchmark, because the cache of frequently used experts hits less often.

### Arc Pro B60 (24 GB)

Reported by [@marcellbaan](https://github.com/marcellbaan) (Debian 13, through the Docker image):

| Recipe | Result |
|---|---|
| full VRAM: Q4_K_XL, 256k, 8-bit | 51 tok/s generation, 44 at 30k, 864 tok/s prompt at 4k; long-context recall tests pass |
| offload: Q4_K_XL, 1M, 4-bit | 35 tok/s generation; a fact hidden in a 300k-token prompt found |

### Arc Pro B70 (32 GB)

Reported by [@iwillnotbecomeu](https://github.com/iwillnotbecomeu) (Ubuntu 26.04 VM with the card passed through,
oneAPI 2026.2.1), full-VRAM recipe: UD-Q4_K_XL, 512k context, 8-bit cache, at commit 3b3b202 (before the
latest kernel speed-ups):

| | Result |
|---|---|
| Load / VRAM | 18.4 s / 25.9 GiB |
| Short coding prompt | **64.9 tok/s** generation |
| 72k-token prompt | **970 tok/s** prompt reading, **50.8 tok/s** generation |

Prompts up to ~72k tokens were run; the 512k context loads but has not been filled.

### Arc 140V (Lunar Lake)

Reported by [@alpha2beta](https://github.com/alpha2beta) (Core Ultra 7 258V, 32 GB LPDDR5X-8533), UD-Q4_K_M,
32k context:

| | Arcane | llama.cpp (Vulkan + DSpark) |
|---|---|---|
| Generation, short context / at 16k | **21 / 18.5 tok/s** | ~12 tok/s |
| Prompt reading, 2k | **226 tok/s** | 46-49 tok/s |
| Code edit with DSpark (K=3) | **23.4 tok/s** (1.21x) | |
| Refactor with copy drafting, 128k context | **29.6 tok/s** (98% of drafts accepted) | |
| HumanEval (164 tasks) | 91.5% base / 88.4% plus | |

On the slower integrated GPU the DSpark draft model pays off; on discrete cards copy drafting does.
Details: [docs/arcangel_spec_decode.md](docs/arcangel_spec_decode.md).

### Accuracy

Every change is checked against llama.cpp's CPU output for the same model: the engine predicts the same top
token on every step tested, with a KL divergence of 0.001-0.002 using the 8-bit K/V cache and 0.006-0.016
using the 4-bit one. With the 4-bit cache it finds facts hidden at 10%, 55% and 95% of a 90k-token prompt,
and 4 of 4 facts in a 60k multi-fact test. Speculative decoding does not change the output distribution:
HumanEval / HumanEval+ (EvalPlus, 164 tasks, greedy, reasoning effort low, B580 with Q2_K_XL) score 94.5% /
90.2% with the default setup at 92 tok/s, and 93.3% / 89.6% with speculative decoding off at 67 tok/s.

How the speed was reached, including everything that was tried and did not work: [PERF.md](PERF.md).

## Using Arcane

```
systemctl --user start arcangel        # or, in the foreground: server/run.sh
systemctl --user stop arcangel         # frees the GPU memory
journalctl --user -u arcangel -f       # logs
```

The API is at `http://127.0.0.1:8082/v1` with the model name `inkling-2-mini`. It has no authentication, so it
listens on localhost only.

### Settings

`~/.config/arcangel/arcangel.env` (written by the installer; restart the service after editing it):

| Setting | What it does |
|---|---|
| `ARCANGEL_MODEL`, `ARCANGEL_CTX`, `ARCANGEL_KV_BITS` | the model file, context length and K/V cache precision (4 or 8) |
| `ARCANGEL_PORT` | API port (default 8082) |
| `ARCANGEL_REASONING` | default reasoning effort: `low` (the model's own default, `high`, is slow); requests can pass `reasoning_effort` |
| `ARCANGEL_OFFLOAD` | offload setup: the layers whose experts stay in RAM |
| `ARCANGEL_SPEC`, `ARCANGEL_SPEC_K` | speculative decoding: `copy` (default for full VRAM) or the path of a DSpark GGUF; guesses per step (default 3) |
| `ARCANGEL_DFLASH2` | the DFlash2 draft model's folder (default: the installer's, `~/.local/share/arcangel/dflash2`, when it is there); `off` turns it off |
| `ARCANGEL_GPU_SAMPLE` | `0` samples on the CPU (Python) instead of the GPU; the GPU is used for requests without `top_p` / `top_k` |
| `ARCANGEL_EXPERT_CACHE_MB` | offload setup: VRAM for the cache of frequently used experts (default: what is free) |
| `ARCANGEL_STASH_RAM_GB` | RAM for stashed conversations (default: a quarter of RAM) |
| `ARCANGEL_DEVICE` | which GPU to use on multi-GPU machines (default: the one with the most memory) |

### Good to know

- **Conversations are cached.** The server keeps the current conversation on the GPU and continues it without
  re-reading the prompt, and stashes up to two more in system RAM, so an agent's side requests (titles,
  summaries) do not cost a full re-read.
- **It never spills.** The engine refuses to start rather than overflow into system RAM unexpectedly. If it
  reports too little free VRAM, close other GPU programs or lower the context. A desktop on the same card uses
  0.8-1.2 GB on a B580, and that amount moves around.
- **DSpark** is an optional draft model:
  `ARCANGEL_SPEC=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf` (the current file from Unsloth's repository; the
  `_Old` one does not work). It helps on Lunar Lake and is slower than copy drafting on discrete cards.
  Speculative decoding is switched off automatically with offloading.

The installer adds this provider to `~/.config/opencode/opencode.json` (a backup is kept):

```json
"arcangel": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "Arcane",
  "options": { "baseURL": "http://127.0.0.1:8082/v1" },
  "models": {
    "inkling-2-mini": {
      "name": "Inkling 2 Mini (Arcane, Q2_K_XL, 96k)",
      "tool_call": true, "reasoning": true,
      "limit": { "context": 98304, "output": 8192 }
    }
  }
}
```

## Docker

The container route needs nothing on the host but Docker (with BuildKit and the Compose plugin), an x86-64
Linux kernel 6.12+ with the `xe` driver and GPU firmware, and an Intel Xe2 GPU. The image includes the GPU
runtime and the checksum-verified tokenizer and chat template; the model is mounted from your disk.

**With the installer:** `./install.sh --docker` (or answer "Docker" when it asks) downloads the model, creates
`.env` with `make .env` and fills in your card's recipe, builds the image, and sets up the `arcangel` service
to run `docker compose up`. For full-VRAM recipes it also puts the DFlash2 draft model next to the model (in the
folder mounted at `/models`) and turns speculative decoding on. An existing `.env` is backed up and only its
recipe keys (`MODELS_DIR`, `MODEL`, `N_CTX`, `KV_BITS`, `INK_OFFLOAD`, `INK_AOT_TARGETS`, `ARCANGEL_SPEC`,
`ARCANGEL_DFLASH2`) are changed.

**By hand:**

1. Create `.env` with your user ID, group ID and render device's group ID:

   ```
   make .env
   ```

   On a multi-GPU host, find your Arc card's render device in `/dev/dri/by-path/` and pass it:
   `make .env RENDER_NODE=/dev/dri/renderD129`. If `.env` already exists, `make` leaves it alone: edit it
   directly. (A `compose.env` from an older checkout can be renamed to `.env`.)

2. Set your card's recipe from [cards.tsv](cards.tsv) in `.env`. The defaults are the B580 full-VRAM recipe
   with `~/models/Inkling-2-Mini-UD-Q2_K_XL.gguf` and `/dev/dri/renderD128`.
   - `MODEL`: the GGUF's filename, relative to `MODELS_DIR` (download it from
     [the model repository](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and use a copy you trust)
   - `N_CTX`, `KV_BITS`: the recipe's context and cache precision
   - `INK_OFFLOAD`: for the offload recipes, the layer ranges (the template shows the B60's)
   - `INK_AOT_TARGETS`: `bmg_g21` by default (B570, B580, Pro B50, Pro B60); `bmg_g31` for a Pro B70
   - speculative decoding (full-VRAM recipes): `ARCANGEL_SPEC=copy`, and for the DFlash2 draft model put its
     `config.json` and `model.safetensors` ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
     in `MODELS_DIR/dflash2` and set `ARCANGEL_DFLASH2=/models/dflash2`

3. Build and start it:

   ```
   docker compose run --rm --build --service-ports arcangel
   ```

   Compose loads `.env`, builds the image and starts the server in the foreground, with your models directory
   mounted read-only at `/models`. Once the model has loaded, `curl -fsS http://127.0.0.1:8082/health`
   answers. Keep `HOST` unset (or `127.0.0.1`): the API does not authenticate requests. An exported shell
   variable takes precedence over `.env`.

**Diagnostics.** The optional `diagnostics` image adds `ink-probe`, `bench-decode` and `bench-prefill`, with
the same Intel runtime as the server:

```
docker build --target diagnostics -t arcangel:diagnostics .
```

Run it with `--entrypoint /opt/arcangel/build/ink-probe`, your render node passed through and the model mounted
as for the server, and the container path of the GGUF after the image name. For a Pro B70, add
`--build-arg INK_AOT_TARGETS=bmg_g31` to the build.

## Requirements

For the native route the installer checks and installs these (with sudo, after asking):

- Linux 6.12+ with the `xe` (or `i915`) driver, and an Intel Xe2 GPU
- Intel oneAPI DPC++/C++ compiler 2025.1 or newer (tested: 2026.0), Level Zero, and the Intel compute runtime
  with `ocloc`
- CMake 3.24+, Python 3.10+, and 10-20 GB of disk for the model

| Distribution | Native install |
|---|---|
| Arch, CachyOS, Omarchy, EndeavourOS | tested end to end on a B580 |
| Ubuntu 24.04, 25.10 | packages and build tested (container, no GPU); adds Intel's oneAPI repository, and on 24.04 Intel's graphics PPA |
| Fedora 43 | packages and build tested (container, no GPU); adds Intel's oneAPI repository |
| Debian 13 | no Intel GPU runtime packages: use the Docker route (the installer recommends it there) |
| others | install the list above yourself, or use Docker |

Before downloading anything, the installer checks the compiler version, the kernel, the GPU driver and that
Level Zero can see the GPU, so a missing piece shows up in seconds rather than after a 10 GB download.

## How it works

Inkling 2 Mini is a mixture-of-experts model (128 experts, 8 used per token) with looped layers: its 24
layers run as 48 layer visits. Arcane is SYCL C++ on Level Zero. `inkcore` builds Inkling 2 Mini into `build/libinkling.so`; `qwen4core` (src/qwen4_*) builds Qwen4 into `build/libarcane.so`; the server (`server/inkling_server.py`) drives either through the same C API:

- **Kernels per weight format** for the model's quantization formats (IQ1_S, IQ2_*, Q2_0, NVFP4, MXFP4,
  Q4_K-Q8_0, ...), bit-exact with ggml. Weights are repacked losslessly at load into layouts that suit the GPU.
- **Prompt reading** on the XMX matrix units: grouped expert GEMMs and flash attention.
- **Generation** as a recorded SYCL graph, with int8 (DP4A) experts and attention.
- **K/V cache** in int8 or 4-bit, which is what makes 96k fit on 12 GB.
- **Expert offloading**: pinned host memory, AVX2 CPU kernels running alongside the GPU, a VRAM cache of the
  most-used experts, and the copy engine streaming offloaded experts in for prompts.
- **Speculative decoding**: batched verification of 2-8 drafted tokens in recorded graphs, with expert kernels
  that read each shared expert once; drafts from the conversation (copy drafting) and the DFlash2 draft model
  (5 block-diffusion layers over the target's hidden states, run natively at 4 bits), with a policy that checks
  0, 1, 3 or 7 drafted tokens by the drafter's confidence and the measured costs; sampling on the GPU.

[SPEC.md](SPEC.md) walks through the forward pass; [PERF.md](PERF.md) records what made it fast and what did
not; [docs/](docs) holds the speculative-decoding design notes.

<details><summary>Repository layout</summary>

| Path | What |
|---|---|
| `install.sh`, `uninstall.sh`, `cards.tsv` | installer and the per-card recipes |
| `Dockerfile`, `compose.yaml`, `Makefile`, `.env.example` | the Docker route |
| `server/` | OpenAI-compatible server (`inkling_server.py`, `run.sh`) |
| `src/gguf_file.*`, `src/device.*` | GGUF reader, GPU selection |
| `src/quant.h`, `src/quant_tables.h` | the weight formats (tables generated by `tools/gen_tables.py`) |
| `src/model.*` | weights, the 48-visit schedule, repacking, offloading, memory checks |
| `src/engine.*` | naive reference forward pass (f32, one token at a time) |
| `src/kernels.h` | shared kernel helpers: per-format dot products and decoders |
| `src/fast.*` | `FastEngine`: generation (graph replay), K/V cache, snapshots, expert cache |
| `src/prefill.cpp` | prompt reading: XMX GEMMs, grouped experts, flash attention |
| `src/cpu_experts.*` | CPU expert kernels for offloading |
| `src/verify.cpp`, `src/dspark.*` | batched verification, the DSpark draft engine |
| `src/qwen4_model.*`, `src/qwen4_engine.*`, `src/dflash2.*` | the Qwen4 core (built as `build/libarcane.so`) |
| `src/capi.cpp` | C API for both cores |
| `tests/`, `tools/`, `bench/` | correctness tests, benchmarks, request-level and long-context tests |
| `docs/` | design notes |

</details>

## Development

```
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DINK_AOT_TARGETS=bmg_g21
cmake --build build
```

`INK_AOT_TARGETS` is `bmg_g21` (B570, B580, Pro B50, Pro B60), `bmg_g31` (Pro B70), `lnl_m` (Arc 140V), or
a comma-separated list. Stop the server before benchmarking: the GPU is usually the desktop's too.

```
M=path/to/Inkling-2-Mini-UD-Q2_K_XL.gguf
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/latest/lib:/opt/intel/oneapi/tbb/latest/lib
build/bench-prefill $M 4096 8192 profile     # prompt reading; env INK_CHUNK, INK_XMX=0
build/bench-decode $M 48 32768 graph 16000   # tokens, context, mode, start position; env INK_KV=4, INK_OFFLOAD
INK_KV=4 build/test-verify $M 2000 8192      # batched verification vs one-at-a-time, and its timings
build/test-dspark $M path/to/dspark.gguf     # DSpark draft engine checks
```

For a 128k coding-agent workload, use a fixed text corpus of source files and tool output with at least 130,176
tokens (`bench/code_context.py` needs `tokenizers`; pass `--tokenizer` if `server/tokenizer.json` is not present):

```
python3 bench/code_context.py path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf path/to/code-corpus.txt --runs 3
```

It runs full VRAM with 8-bit KV and reports, in tok/s, cold prompt reading, a 1,024-token uncached append to a
129,024-token prefix (an agent reusing a long prefix), and 128 graph decode steps against the populated cache. Decode
feeds fixed continuation tokens from the corpus, so different builds do the same work. Compare median rates with the
same model, corpus hash, tokenizer and prompt chunk size.

The correctness tests compare with llama.cpp on the CPU, so they need a llama.cpp build with Inkling 2
support. Configure with `-DINK_LLAMA_TESTS=ON -DINK_LLAMA_DIR=path/to/llama.cpp`, then:

```
build/ref-dump $M ref/p1 "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is" 2
build/test-forward $M ref/p1 prefill                   # also ref | fast | graph; expect MATCH, KL ~0.001-0.002
tests/format_test.sh build $M ~/arcangel-format-test   # Q8_0 / Q5_K expert formats
```

`ref-dump` must stay CPU-only (`devices={nullptr}`, `op_offload=false`), so it never loads a second copy of
the model onto the GPU. Server tests: `PYTHONPATH=server python -m pytest tests/test_spec_server.py`.

## Acknowledgements

Arcane was built on top of, and learned from, these inference engine projects:

- **[ArcAngel](https://github.com/itstxl/arcangel)** — the direct base: Arcane started from ArcAngel's
  Inkling 2 Mini engine, installer and per-card recipes (`git log` begins at "Import clean arcangel base").
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — the correctness bar and reference: every change is
  gated against llama.cpp's CPU output, and its Inkling 2, DFlash and DSpark model sources
  (`src/models/inkling2*.cpp`, `dflash.cpp`, `dspark.cpp`) are the ground truth for the drafter cores.
- **[SGLang](https://github.com/sgl-project/sglang)** — the DFlash2 drafter (`DFlash2DraftModel`) that
  `src/dflash2.cpp` reimplements natively for SYCL.

The models and draft models served are separate projects:
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0),
the GGUF quants from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and
the DFlash2 draft model from [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).

## License

MIT, see [LICENSE](LICENSE). The model and tokenizer are Apache-2.0 and are downloaded, not included; see
[NOTICE](NOTICE).

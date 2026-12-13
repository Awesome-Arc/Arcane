# Arcane

**Intel Arc (SYCL) inference engine.** Arcane is an amalgamation of the Awesome-Arc projects: an
inference engine written for local models and one GPU family, Intel Xe2 — the Arc B570 and B580,
the Arc Pro B50, B60 and B70, and the Arc 140V integrated in Lunar Lake laptops. It serves an
OpenAI-compatible API, so [opencode](https://opencode.ai) and other coding agents can use it directly.

Two model families are supported:

- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** — the engine it was
  originally written for. 100+ tok/s on coding tasks on an Arc B580, still 52 tok/s at 90k tokens of
  context, and prompts read at 700-980 tok/s. That is about three times llama.cpp's generation speed
  on the same card, four times at 30k, and four times its prompt speed.
- **Qwen4-35B-A3B** (UD-Q4_K_XL GGUF) — MoE support with GPU-resident experts, integrated
  dense/expert kernels and GPU sampling, ~36 tok/s decode on a B580-class card.

Shared features:

- **Long context.** 96k tokens on a 12 GB B580 for Inkling; 128k+ for both families; the Pro cards'
  recipes go up to 1M (300k tested so far, on a B60).
- **Speculative decoding** with three drafters: copy drafting, the DSpark draft model, and DFlash2.
- **Two setups per card.** Everything in VRAM for speed, or part of the model in system RAM for a
  better quantization or more context.
- **Live status.** The server logs prefill progress and instantaneous decode tok/s while a request
  runs, plus llama.cpp-style timing totals when it finishes.
- **One-command install.** `./install.sh` detects the card, picks the right model, and sets up the
  server and opencode. Native or in Docker.

## Layout

- `src/` — the SYCL C++ engine. `inkcore` builds Inkling 2 Mini into `libinkling.so`;
  `qwen4core` builds Qwen4 into `libarcane.so`.
- `server/` — the OpenAI-compatible server (`inkling_server.py`), a thin Python driver over the
  engine libraries; tokenizer and chat template are downloaded by `install.sh`.
- `bench/`, `tests/`, `tools/` — benchmarks, correctness tests (verified against llama.cpp on CPU)
  and probes.
- `install.sh`, `Dockerfile`, `compose.yaml` — installer and container packaging.

## Contents

- [Quick start](#quick-start)
- [Supported GPUs](#supported-gpus)
- [Performance](#performance)
- [Running Arcane](#running-arcane)
- [Docker](#docker)
- [Requirements](#requirements)
- [How it works](#how-it-works)
- [Development](#development)
- [Contributors](#contributors)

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
4. sets up the server and, if you use opencode, adds the model to it
5. starts the server and checks that it answers

Running the installer again is safe and is also how you change card or setup. `./uninstall.sh` removes the
service, the opencode entry and the settings (the model is kept unless you add `--models`).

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
- **Offload**: the experts of the layers that run once per token stay in pinned system RAM, and the CPU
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

### Arc B580, offload

UD-Q4_K_XL, 96k context, 4-bit K/V cache; ~32 GB of system RAM used.

| | Arcane | llama.cpp |
|---|---|---|
| Generation, short context | 44 tok/s | 79 tok/s |
| Generation at 30k | 41 tok/s | 63 tok/s |
| Prompt reading, 4k / 16k | 609 / 590 tok/s | 984 / 943 tok/s |
| Weights on the GPU / in RAM | 8.1 / 8.3 GiB | 8.5 / 0 GiB |

### Arc Pro B60 (24 GB)

| Recipe | Result |
|---|---|
| full VRAM, 256k | 300k contexts run; see [PERF.md](PERF.md) |
| offload, 1M | reads prompts at 60.8 tok/s at 128k |

### Arc Pro B70 (32 GB)

| | |
|---|---|
| Load / VRAM | 18.4 s / 25.9 GiB |
| Short coding prompt | **64.9 tok/s** generation |

### Arc 140V (Lunar Lake)

| | Arcane | llama.cpp (Vulkan + DSpark) |
|---|---|---|
| Generation, short context / at 16k | **21 / 18.5 tok/s** | ~12 tok/s |
| Prompt reading, 2k | **226 tok/s** | 46-49 tok/s |
| Code edit with DSpark (K=3) | **23.4 tok/s** (1.21x) | |
| Refactor with copy drafting, 128k context | **29.6 tok/s** (98% of drafts accepted) | |
| HumanEval (164 tasks) | 91.5% base / 88.4% plus | |

Details: [docs/arcangel_spec_decode.md](docs/arcangel_spec_decode.md).

### Accuracy

Prefill and decode are bit-exact or near-bit-exact against llama.cpp reference runs; the test suite gates
every change (see [Development](#development)).

How the speed was reached, including everything that was tried and did not work: [PERF.md](PERF.md).

## Running Arcane

```
systemctl --user start arcane-server     # or, in the foreground: server/run.sh
systemctl --user stop arcane-server      # frees the GPU memory
journalctl --user -u arcane-server -f    # logs (live prefill/decode rates per request)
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
"arcane": {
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
`.env` with `make .env` and fills in your card's recipe, builds the image, and sets up the server to run
`docker compose up`. For full-VRAM recipes it also puts the DFlash2 draft model next to the model (in the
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
   directly.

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
   docker compose run --rm --build --service-ports arcane
   ```

   Compose loads `.env`, builds the image and starts the server in the foreground, with your models directory
   mounted read-only at `/models`. Once the model has loaded, `curl -fsS http://127.0.0.1:8082/health`
   answers. Keep `HOST` unset (or `127.0.0.1`): the API does not authenticate requests. An exported shell
   variable takes precedence over `.env`.

**Diagnostics.** The optional `diagnostics` image adds `ink-probe`, `bench-decode` and `bench-prefill`, with
the same Intel runtime as the server:

```
docker build --target diagnostics -t arcane:diagnostics .
```

Run it with `--entrypoint /opt/arcane/build/ink-probe`, your render node passed through and the model mounted
at `/models`.

## Requirements

- an Intel Xe2 GPU (see [Supported GPUs](#supported-gpus)) and kernel 6.12+ with the `xe` driver
- for a native build: Intel oneAPI (the SYCL `icpx` compiler) and CMake; the installer sets both up
- for the server: Python 3 with `jinja2`, `numpy` and `tokenizers` (`server/requirements.txt`)
- Docker 25+ with BuildKit and the Compose plugin for the container route

| Distribution | Native install |
|---|---|
| Arch, CachyOS, Omarchy, EndeavourOS | tested end to end on a B580 |
| Ubuntu 24.04, 25.10 | packages and build tested (container, no GPU); adds Intel's oneAPI repository, and on 24.04 Intel's graphics PPA |
| Fedora | oneAPI repository install; compiler and runtime verified |

## How it works

- **One engine, two cores.** All weights stay GGUF; each model family gets a specialized SYCL core
  (`inkcore`, `qwen4core`) exposed as a shared library the Python server drives.
- **Xe2 first.** Attention and MoE kernels are written against the XMX matrix units, with AOT
  compilation per card family (`bmg_g21`, `bmg_g31`, `lnl_m`), so there is no JIT at load time.
- **Quantization where it pays.** NVFP4 and Q8_0-packed experts, 4- or 8-bit K/V caches, and fused
  dequantize-matmul paths; formats that don't fit the kernels are rejected at load, not emulated.
- **Speculative decoding** with three drafters (copy drafting, DSpark, DFlash2) and batched
  verification; drafts are verified in one batched pass, so a rejected guess costs almost nothing.
- **Offload without spills.** Expert layers can live in pinned system RAM with a hot-expert cache in
  VRAM; the engine sizes everything at startup and refuses to run if it would overflow.

## Development

```
cmake -B build -DCMAKE_CXX_COMPILER=icpx -DINK_AOT_TARGETS=bmg_g21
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
tests/format_test.sh build $M ~/arcane-format-test     # Q8_0 / Q5_K expert formats
```

`ref-dump` must stay CPU-only (`devices={nullptr}`, `op_offload=false`), so it never loads a second copy of
the model onto the GPU. Server tests: `PYTHONPATH=server python -m pytest tests/test_spec_server.py`.

## Contributors

- [@itstxl](https://github.com/itstxl): the engine, installer and recipes
- [@vvoland](https://github.com/vvoland): Docker and Compose packaging, the template sandbox and checksums, richer model info
- [@alpha2beta](https://github.com/alpha2beta): Lunar Lake support, NVFP4 and Q5_K kernel speed-ups, GPU argmax and the incremental output parser, speculative decoding (batched verification, copy drafting, DSpark)
- [@marcellbaan](https://github.com/marcellbaan): the first Docker image and the Arc Pro B60 measurements

## License

MIT, see [LICENSE](LICENSE). The model and tokenizer are Apache-2.0 and are downloaded, not included; see
[NOTICE](NOTICE).

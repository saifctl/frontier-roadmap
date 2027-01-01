# Inference Labs (Colab T4)

Hands-on inference and post-training labs built to run headlessly on a Google
Colab Tesla T4 (15 GiB VRAM, Turing `sm_75`) via the `colab` CLI with `--auth=adc`.

Each lab maps to Tier 1 items in [TODO.md](../TODO.md):

| Lab | Directory | Goal | Results |
|---|---|---|---|
| Lab 01 | [lab01-llamacpp/](lab01-llamacpp/) | Build/verify `llama.cpp` CUDA (`sm_75`) and benchmark tok/s across contexts (`512`, `2048`, `8192`) and KV cache types (`f16`, `q8_0`, `q4_0`) | [results/lab01-llamacpp.md](results/lab01-llamacpp.md) |
| Lab 02 | [lab02-speculative/](lab02-speculative/) | Speculative decoding (`Qwen3-4B` & `Qwen3-14B` targets + `Qwen3-0.6B` draft): acceptance rate, VRAM fit, and end-to-end tok/s on code, JSON, and prose | [results/lab02-speculative.md](results/lab02-speculative.md) |
| Lab 03 | [lab03-posttrain/](lab03-posttrain/) | Unsloth QLoRA SFT (`r=16`, 60 steps on `yahma/alpaca-cleaned`), `Q4_K_M` GGUF export, and post-tune vs. stock `llama.cpp` evaluation | [results/lab03-posttrain.md](results/lab03-posttrain.md) |
| Lab 04 | [lab04-lastkv/](lab04-lastkv/) | LastKV (`Zefan-Cai/LastKV`) Turing (`sm_75`) kernel compatibility probe, `Qwen3-0.6B` `hf_retrofit` distillation + KV/PPL/decode benchmark at 1k/4k/8k, and upstream bug reports | [results/lab04-lastkv.md](results/lab04-lastkv.md) |

## Prerequisites

1. Ensure the `colab` CLI is on `PATH` and ADC credentials are active.
2. Check for an existing `train` T4 session or create one:

```bash
colab --auth=adc sessions
colab --auth=adc new -s train --gpu T4
```

> **Colab exec & timeout notes:**
> - Client-side `colab exec` defaults to a 30s idle timeout. Long jobs should
>   either launch detached (`subprocess.Popen(..., start_new_session=True)` logging
>   to `/content/*.log`) or pass `--timeout 300`.
> - Kernel state and `/content` persist across `colab exec` calls within a live
>   session, but Colab can recycle a GPU VM if GPU utilization stays at 0% for
>   extended periods (e.g., a long CPU-bound compile).

## Lab 01 — `llama.cpp` CUDA Build & KV Cache Benchmark Matrix

1. **Option A — Source build (detached CUDA `sm_75` compile of `llama-cli`, `llama-bench`, `llama-server`):**

```bash
colab --auth=adc exec -s train --timeout 60 -f labs/lab01-llamacpp/build_llamacpp.py
colab --auth=adc exec -s train -f labs/lab01-llamacpp/poll_build.py
```

   *Note:* Upstream `ggml-cuda` compiles 234 `.cu` units; on Colab's 2-vCPU VM this takes ~45–60 min. Keep the session alive by polling every few minutes.

   **Option B — Fast-path prebuilt CUDA binaries (~50 s):** installs official `ggml-org/llama.cpp` Ubuntu CUDA 12.8 x64 release binaries into `/content/llama.cpp/build/bin` so all downstream scripts run identically:

```bash
colab --auth=adc exec -s train --timeout 180 -f labs/lab01-llamacpp/fetch_prebuilt.py
```

2. **Download (or reuse HF-cached) Qwen3-4B-Instruct-2507 Q4_K_M GGUF** (`2.33 GiB`, `token=False`):

```bash
colab --auth=adc exec -s train --timeout 180 -f labs/lab01-llamacpp/download_model.py
```

3. **Run the benchmark matrix** (`llama-bench` prefill + decode-at-depth and real `llama-cli` runs across `512/2048/8192` × `f16/q8_0/q4_0` with Flash Attention enabled):

```bash
colab --auth=adc exec -s train --timeout 300 --env BENCH_REPS=2 -f labs/lab01-llamacpp/run_benchmarks.py
```

   Override defaults with `--env KEY=VALUE` (`CONTEXTS`, `KV_TYPES`, `BENCH_REPS`, `GEN_TOKENS`, `CLI_GEN_TOKENS`).
   Remote outputs land at `/content/lab01_results.md` and `/content/lab01_results.json`:

```bash
colab --auth=adc download -s train /content/lab01_results.md labs/results/lab01-llamacpp.md
```

## Lab 02 — Speculative Decoding (`Qwen3-4B` + `Qwen3-0.6B` Draft)

Requires Lab 01's `llama.cpp` binaries and `Qwen3-4B` target GGUF.

1. **Download the Qwen3-0.6B-class draft GGUF** (`bartowski/Qwen_Qwen3-0.6B-GGUF`, `Q4_K_M`, `461.8 MiB`):

```bash
colab --auth=adc exec -s train --timeout 120 -f labs/lab02-speculative/download_draft.py
```

2. **Run baseline vs. speculative decoding** (`code`, `json`, `prose`):

```bash
colab --auth=adc exec -s train --timeout 300 -f labs/lab02-speculative/run_speculative.py
```

   `run_speculative.py` auto-detects modern `llama.cpp` (`b13893+`) speculative flags (`--spec-type draft-simple --spec-draft-n-max <K> --spec-draft-ngl 99`) and falls back to legacy `--draft-max` / `-ngld` on older builds. Override with `--env DRAFT_MAX=5` (default) or `--env DRAFT_MAX=8`, `--env GEN_TOKENS=192`, `--env CTX_SIZE=2048`.

```bash
colab --auth=adc download -s train /content/lab02_results.md labs/results/lab02-speculative.md
```

## Lab 03 — Unsloth QLoRA SFT + GGUF Export Skeleton

1. **Install Unsloth and QLoRA dependencies** (preserves Colab's preinstalled `torch+cu130`; defaults to detached install logging to `/content/unsloth_install.log`, or pass `--env DETACHED=0` to stream inline):

```bash
colab --auth=adc exec -s train --timeout 300 --env DETACHED=0 -f labs/lab03-posttrain/setup_unsloth.py
```

2. **Run the 3-step smoke check** (`unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`, LoRA `r=16`, built-in 16-example Alpaca dataset, fp16 on T4, saves LoRA adapter):

```bash
colab --auth=adc exec -s train --timeout 300 -f labs/lab03-posttrain/train_qlora_sft.py
```

3. **Full fine-tune + GGUF export** (run detached for >2 min jobs — ~17 min end-to-end on T4):

```bash
colab --auth=adc exec -s train --timeout 600 -f labs/lab03-posttrain/train_qlora_sft.py \
  --env MAX_STEPS=60 --env DATASET_NAME=yahma/alpaca-cleaned --env EXPORT_GGUF=1 --env QUANT_METHOD=q4_k_m
```

4. **Evaluate exported `Q4_K_M` GGUF vs. stock `Q4_K_M` in `llama.cpp`:**

```bash
colab --auth=adc exec -s train --timeout 300 -f labs/lab03-posttrain/eval_gguf_vs_stock.py
```

## Lab 04 — LastKV Turing (`sm_75`) Probe & Small-Donor Retrofit Benchmark

1. **Phase 2 — Kernel compatibility & feasibility probe** (`Zefan-Cai/LastKV` @ `ea44dc3`, Triton kernels, `sliding_1c` FA dispatch, Hopper paged QSA, synthetic `Qwen3.5`, and `Qwen/Qwen3-0.6B` `hf_retrofit` smoke test):

```bash
colab --auth=adc exec -s train --timeout 300 -f labs/lab04-lastkv/probe_lastkv_t4.py
```

2. **Phase 3 — Bounded `Qwen/Qwen3-0.6B` (`28L → 1L [L27]`, `C=128`, `sink=4`, `fp16`) adapter distillation** (launch detached via `subprocess.Popen(..., start_new_session=True)` logging to `/content/lab04_distill.log` — ~15.5 min on T4):

```bash
# Stage 1 (adapter-only, 300 steps on wikitext-2-raw-v1, 17.7M fp32 adapter params):
colab --auth=adc exec -s train --timeout 60 -f labs/lab04-lastkv/train_retrofit_distill.py

# Optional Stage 2 ablation (+ unfrozen self_attn via freeze_backbone_mlp=True, 150 steps):
colab --auth=adc exec -s train --timeout 60 -f labs/lab04-lastkv/train_retrofit_distill.py \
  --env UNFREEZE_ATTN=1 --env INIT_CKPT=/content/lab04_distilled_ckpt --env BATCH_SIZE=1 --env GRAD_ACCUM=4 --env MAX_STEPS=150
```

3. **Phase 3 — Benchmark KV compression (`1k/4k/8k`), held-out WikiText-2 test perplexity, side-by-side generations, and decode tok/s at depth:**

```bash
colab --auth=adc exec -s train --timeout 300 -f labs/lab04-lastkv/eval_retrofit_bench.py
```

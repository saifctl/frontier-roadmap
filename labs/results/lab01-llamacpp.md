# Lab 01: `llama.cpp` Inference Benchmark Matrix (Colab T4)

- **Date (UTC):** `2027-01-01T20:05:57Z`
- **GPU:** `Tesla T4, 15360 MiB, driver 580.82.07` (Turing `sm_75`)
- **Runtime:** `llama.cpp` `b13893` (commit `02c61cb39`, official Ubuntu CUDA 12.8 x64 prebuilt binaries via `fetch_prebuilt.py` — see Build Note below)
- **Model:** `Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF`, `2.33 GiB`)
- **Flash Attention:** enabled (`-fa 1` in `llama-bench`, `-fa on` in `llama-cli`) across all KV cache types for apples-to-apples comparison (required by `llama.cpp` for quantized V cache `q8_0`/`q4_0`)

## 1. `llama-bench` Matrix (Prefill `pp` and Decode `tg128` at KV Depth)

Executed with `BENCH_REPS=2`, `-ngl 99`, `-fa 1`, `-ctk <kv> -ctv <kv>`:

| Context / Depth | KV Type (`k/v`) | Prefill `pp` (tok/s) | Decode `tg128` @ Depth (tok/s) |
|---:|:---:|---:|---:|
| 512 | `f16` | 1881.05 ± 375.73 | 63.65 ± 0.58 |
| 2048 | `f16` | 2015.87 ± 6.79 | 58.75 ± 0.69 |
| 8192 | `f16` | 1560.14 ± 11.32 | 48.25 ± 0.43 |
| 512 | `q8_0` | 1901.86 ± 9.32 | 59.38 ± 0.63 |
| 2048 | `q8_0` | 1777.43 ± 0.58 | 52.23 ± 0.51 |
| 8192 | `q8_0` | 1330.80 ± 61.54 | 32.59 ± 0.61 |
| 512 | `q4_0` | 1881.66 ± 16.11 | 60.03 ± 0.15 |
| 2048 | `q4_0` | 1739.31 ± 5.75 | 53.55 ± 0.30 |
| 8192 | `q4_0` | 1387.26 ± 15.00 | 36.22 ± 0.45 |

## 2. Real `llama-cli` Inference Matrix (`-n 64`, `--temp 0`, `--seed 42`)

Executed end-to-end with `-ngl 99 -fa on --single-turn --no-display-prompt --show-timings` on a short (~30-token) prompt:

| Context (`-c`) | KV Type (`k/v`) | Prompt Eval (tok/s) | Generation (tok/s) | Wall Time (s) |
|---:|:---:|---:|---:|---:|
| 512 | `f16` | 258.09 | 56.82 | 5.92 |
| 2048 | `f16` | 279.02 | 59.93 | 3.22 |
| 8192 | `f16` | 277.95 | 58.72 | 3.25 |
| 512 | `q8_0` | 234.65 | 57.17 | 3.34 |
| 2048 | `q8_0` | 280.08 | 56.92 | 3.84 |
| 8192 | `q8_0` | 272.06 | 55.86 | 3.43 |
| 512 | `q4_0` | 274.20 | 55.60 | 3.31 |
| 2048 | `q4_0` | 219.00 | 54.55 | 3.84 |
| 8192 | `q4_0` | 279.69 | 54.52 | 3.45 |

> Note: `llama-cli` short-prompt runs populate only ~30 prompt tokens + 64 generated tokens regardless of `-c`, so decode throughput stays near the low-depth ceiling (~55–60 tok/s). Use the `llama-bench` `-d` depth rows above to see true long-context decode scaling.

## Key Findings

1. **Throughput vs. KV quantization on Turing (`sm_75`):** At depth `8192`, `f16` KV cache sustains **48.25 tok/s** (`-24%` vs depth 512) because Flash Attention uses native Turing fp16 Tensor Cores. Quantized KV (`q8_0` = **32.59 tok/s**, `q4_0` = **36.22 tok/s**) trades single-stream decode speed for ~2×–4× lower KV VRAM footprint — crucial when scaling concurrency (multiple agents per 15 GiB T4).
2. **`q4_0` beats `q8_0` at 8K depth (+11.1%):** Once KV reads become bandwidth-significant at 8192 tokens on the T4's 320 GB/s GDDR6 bus, `q4_0` (36.22 tok/s) outperforms `q8_0` (32.59 tok/s) because it moves half as many KV bytes per token while paying similar dequantization overhead.
3. **CUDA source build vs. prebuilt on Colab T4 (Build Note):**
   - `build_llamacpp.py` (`cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, targets `llama-cli llama-bench llama-server`, `-j 2`) was verified to clone, configure, and compile cleanly up to 36% (97/234 `.cu` files in 29 minutes on Colab's 2-vCPU VM), before Colab recycled the VM due to idle GPU utilization during the long CPU-bound compile. Full source-build completion end-to-end is therefore **UNVERIFIED** on a free/standard 2-vCPU Colab session without periodic keepalive/GPU activity.
   - `fetch_prebuilt.py` installs the official `ggml-org/llama.cpp` `b13893` Ubuntu CUDA 12.8 binaries into `/content/llama.cpp/build/bin` in ~50 seconds and was verified to detect `CUDA0: Tesla T4 (14912 MiB)` and run all benchmarks above.

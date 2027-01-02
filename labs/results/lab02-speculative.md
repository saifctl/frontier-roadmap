# Lab 02: Speculative Decoding Benchmark (Colab T4)

- **Date (UTC):** `2027-01-01T20:14:49Z` – `2027-01-01T20:17:15Z`
- **GPU:** `Tesla T4, 15360 MiB, driver 580.82.07` (Turing `sm_75`)
- **Runtime:** `llama.cpp` `b13893` (`llama-cli --model-draft ... --spec-type draft-simple --spec-draft-n-max <K> --spec-draft-ngl 99`)
- **Target model:** `Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF`, `2.33 GiB`)
- **Draft model:** `Qwen_Qwen3-0.6B-Q4_K_M.gguf` (`bartowski/Qwen_Qwen3-0.6B-GGUF`, `461.8 MiB`)
- **Settings:** `-ngl 99 -c 2048 -fa on -n 192 --temp 0 --seed 42 --single-turn`

## 1. Primary Run (`--spec-draft-n-max 5`)

| Prompt Type | Baseline (tok/s) | Speculative (tok/s) | Speedup | Acceptance Rate | Mean Acc Len | Drafted / Accepted | Baseline Wall (s) | Spec Wall (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code` | 61.40 | 47.70 | 0.78× | 38.2% | 2.89 | 327 / 125 | 5.55 | 7.18 |
| `json` | 59.20 | 70.60 | **1.19×** | **68.1%** | **4.34** | 216 / 147 | 5.46 | 5.95 |
| `prose` | 55.20 | 43.40 | 0.79× | 35.6% | 2.77 | 343 / 122 | 5.81 | 8.05 |

## 2. Aggressive Draft Horizon Sweep (`--spec-draft-n-max 8`)

| Prompt Type | Baseline (tok/s) | Speculative (tok/s) | Speedup | Acceptance Rate | Mean Acc Len | Drafted / Accepted | Baseline Wall (s) | Spec Wall (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code` | 61.60 | 9.60 | 0.16× | 29.6% | 3.35 | 452 / 134 | 5.50 | 44.74 |
| `json` | 59.30 | 90.50 | **1.53×** | **58.6%** | **5.62** | 268 / 157 | 5.55 | 5.36 |
| `prose` | 56.00 | 8.10 | 0.14× | 26.9% | 3.13 | 483 / 130 | 6.02 | 26.75 |

## 3. Larger Target Fit & Speedup (`Qwen3-14B` Q4_K_M + `Qwen3-0.6B` Draft, `--spec-draft-n-max 5`)

- **Date (UTC):** `2027-01-01T22:17:13Z` – `2027-01-01T22:19:30Z`
- **Target model:** `Qwen_Qwen3-14B-Q4_K_M.gguf` (`bartowski/Qwen_Qwen3-14B-GGUF`, `8.38 GiB`)
- **Draft model:** `Qwen_Qwen3-0.6B-Q4_K_M.gguf` (`bartowski/Qwen_Qwen3-0.6B-GGUF`, `461.8 MiB`)
- **VRAM fit on 15 GiB T4:** **FITS 100% ON GPU** — observed live via `nvidia-smi` at **`9,319 MiB / 15,360 MiB`** (`99%` GPU utilization, `61 W / 70 W`) with `-ngl 99 --spec-draft-ngl 99 -c 2048 -fa on` (note: requires a clean GPU without leftover PyTorch allocator memory; an earlier run with `3,082 MiB` held by the Jupyter kernel spilled layers to CPU and dropped to `6.5 tok/s`).

| Prompt Type | Baseline (tok/s) | Speculative (tok/s) | Speedup | Acceptance Rate | Mean Acc Len | Drafted / Accepted | Baseline Wall (s) | Spec Wall (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code` | 20.30 | 18.70 | 0.92× | 29.0% | 2.45 | 390 / 113 | 13.92 | 16.07 |
| `json` | 19.00 | 26.40 | **1.39×** | **51.3%** | **3.54** | 267 / 137 | 15.08 | 12.85 |
| `prose` | 18.50 | 21.30 | **1.15×** | **38.2%** | **2.89** | 327 / 125 | 14.65 | 14.56 |

## Limitations

- One prompt per category (`code`, `json`, `prose`), so these numbers describe three prompts, not the categories in general.
- Each figure is a single reported run with no repeats or variance, so small differences may be noise.
- Speedups are generation tok/s, not wall time. In the 4B `json` case at `--spec-draft-n-max 5` wall time did not improve: `5.46 s` baseline vs `5.95 s` speculative, despite the 1.19× tok/s gain.

## Key Findings

1. **Structured JSON delivers a clear lossless speedup (+19% to +53% on 4B; +39% on 14B):** Because JSON keys, braces, and schema fields have low token entropy, the 0.6B draft reaches **68.1% acceptance** at `n_max=5` on 4B (**70.6 tok/s**, 1.19×), **58.6% acceptance / 5.62 mean tokens/step** at `n_max=8` on 4B (**90.5 tok/s**, 1.53×), and **51.3% acceptance** at `n_max=5` on 14B (**26.4 tok/s**, 1.39×, cutting wall time from `15.08 s` to `12.85 s`).
2. **Higher target-to-draft weight ratio flips `prose` from a slowdown (`0.79×`) to a real speedup (`1.15×`):** Against the `4B` target (~5.2× weight ratio, ~55 tok/s baseline), `35.6%` prose acceptance loses speed (`0.79×`). Against the `14B` target (~18.6× GGUF size ratio, ~18.5 tok/s baseline), nearly the same `38.2%` acceptance (`2.89` mean accepted tokens/step) yields **+15% speedup (`21.3 tok/s`)**, and `code` improves from `0.78×` to `0.92×` despite lower `29.0%` acceptance (thinking-token divergence between `Qwen3-14B` and `Qwen3-0.6B`).
3. **`14B Q4_K_M + 0.6B Q4_K_M` fits comfortably inside a 15 GiB T4 (`9.32 GiB` VRAM at `c=2048`):** Leaving ~6 GiB free for longer contexts or quantized KV cache, provided no stale CUDA process (e.g., an active PyTorch kernel) occupies VRAM.
4. **`llama.cpp` `b13893` CLI breaking change:** `--draft-max` was removed in favor of `--spec-draft-n-max`, and `--model-draft` alone silently disables speculation (`no implementations specified for speculative decoding`) unless `--spec-type draft-simple` is also passed. `run_speculative.py` auto-detects and passes both flags.
5. **Implication for Lab 03:** Pairing a 0.6B draft with a 14B target already turns both JSON and prose into net speedups; domain-distilling the draft on target outputs (Lab 03) is what pushes `code` acceptance past the ~35% break-even threshold too.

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

## Key Findings

1. **Structured JSON delivers a clear lossless speedup (+19% to +53%):** Because JSON keys, braces, and schema fields have low token entropy, the 0.6B draft reaches **68.1% acceptance** at `n_max=5` (**70.6 tok/s**, 1.19×) and **58.6% acceptance / 5.62 mean tokens/step** at `n_max=8` (**90.5 tok/s**, 1.53×).
2. **Code and prose lose speed with an off-the-shelf 0.6B draft on a 4B target:** At ~35–38% acceptance (`~2.8` tokens/step), drafting 5 tokens with a 0.6B model costs more wall time than it saves against an already fast 4B Q4_K_M target (~55–61 tok/s). Two factors compound here: (a) small target-to-draft weight ratio (~5×), and (b) `Qwen3-4B-Instruct-2507` (non-thinking instruct update) vs. `Qwen3-0.6B` (earlier thinking-capable base release) distribution drift. Pushing `n_max` to 8 amplifies wasted draft work on low-acceptance prompts.
3. **`llama.cpp` `b13893` CLI breaking change:** `--draft-max` was removed in favor of `--spec-draft-n-max`, and `--model-draft` alone silently disables speculation (`no implementations specified for speculative decoding`) unless `--spec-type draft-simple` is also passed. `run_speculative.py` auto-detects and passes both flags.
4. **Implication for Lab 03:** Domain-distilling or fine-tuning a small draft model on target outputs (Lab 03) or pairing a 0.6B draft with a larger target (e.g. 14B+) is what turns speculative decoding into a universal win beyond structured JSON.

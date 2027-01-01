# Lab 03: Unsloth QLoRA SFT Smoke Check (Colab T4)

- **Date (UTC):** `2027-01-01T20:27:33Z`
- **GPU:** `Tesla T4 (14.563 GiB usable, CUDA 7.5 / Turing sm_75, Bfloat16 = FALSE)`
- **Stack:** `Python 3.13.18`, `torch 2.14.1+cu130`, `unsloth 2026.12.19`, `trl 1.21.0`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `transformers 5.24.1`, `triton 3.8.0`
- **Model:** `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`load_in_4bit=True`)
- **Adapter config:** LoRA `r=16`, `lora_alpha=16`, `lora_dropout=0`, targets `q/k/v/o/gate/up/down_proj` (`33,030,144` trainable params / `0.81%` of `4.06B` base params)
- **Dataset:** Built-in 16-example Alpaca-style systems/inference dataset (`MAX_SEQ_LEN=1024`)
- **Training config:** `MAX_STEPS=3`, `BATCH_SIZE=2`, `GRAD_ACCUM=4` (effective batch 8), `fp16=True`, `bf16=False`, `optim="adamw_8bit"`, `lr=2e-4`

## Smoke-Check Results

| Metric | Value | Status |
|:---|:---|:---:|
| Package install (`setup_unsloth.py`) | `1m14s` (preserved Colab `torch 2.14.1+cu130`) | VERIFIED |
| 4-bit model load + Unsloth Qwen3 patching | 36/36 decoder layers patched | VERIFIED |
| Step 1 training loss | `3.6061` | VERIFIED |
| Step 2 training loss | `3.5509` | VERIFIED |
| Step 3 training loss | `2.6766` | VERIFIED |
| Mean training loss (3 steps) | `3.2779` | VERIFIED |
| Training runtime (3 steps) | `17.20 s` | VERIFIED |
| Total end-to-end wall time (download + train + save) | `89.63 s` | VERIFIED |
| Peak GPU VRAM allocated | `10.19 GiB` / `14.56 GiB` | VERIFIED |
| LoRA adapter save (`/content/lab03_outputs/lora_adapter`) | Saved weights + tokenizer metadata | VERIFIED |
| Full fine-tune (`MAX_STEPS=60+`, `yahma/alpaca-cleaned`) | Not executed (smoke-check only) | **UNVERIFIED** |
| GGUF export (`EXPORT_GGUF=1`, `q4_k_m`) & post-tune `llama.cpp` eval | Not executed (smoke-check only) | **UNVERIFIED** |

## Key Findings

1. **4B QLoRA (`r=16`) fits comfortably on a 15 GiB T4:** Peak allocated VRAM was **10.19 GiB** (with Unsloth's dynamic gradient checkpointing retaining all 36 layers' activations inside a 6.26 GiB activation budget; cap with `UNSLOTH_GC_KEEP_LAYERS=0` if increasing `MAX_SEQ_LEN` to 2048+).
2. **Colab Python 3.13 + `torch+cu130` compatibility:** Installing `unsloth` and `unsloth_zoo` with `--no-deps` after installing `bitsandbytes`, `accelerate`, `peft`, `trl`, `datasets`, and `cut_cross_entropy` preserves Colab's preinstalled `torch 2.14.1+cu130` without pulling incompatible `xformers` builds.
3. **Training starts cleanly and converges immediately on the tiny Alpaca set:** Loss decreased monotonically from `3.6061` → `3.5509` → `2.6766` across 3 optimizer steps in `17.2 s`.

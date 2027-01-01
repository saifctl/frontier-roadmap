# Lab 03: Unsloth QLoRA SFT + GGUF Export & Serving Eval (Colab T4)

- **GPU:** `Tesla T4 (14.563 GiB usable, CUDA 7.5 / Turing sm_75, Bfloat16 = FALSE)`
- **Training Stack:** `Python 3.13.18`, `torch 2.14.1+cu130`, `unsloth 2026.12.19`, `unsloth_zoo 2026.12.16`, `trl 1.21.0`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `transformers 5.24.1`, `triton 3.8.0`, `gguf 0.19.0`
- **Serving Stack:** `llama.cpp` `b13893` (official Ubuntu CUDA 12.8 x64 prebuilt binaries via `fetch_prebuilt.py`)
- **Base Model:** `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`load_in_4bit=True`)
- **Adapter Config:** LoRA `r=16`, `lora_alpha=16`, `lora_dropout=0`, targets `q/k/v/o/gate/up/down_proj` (`33,030,144` trainable params / `0.81%` of `4.06B` base params; `2,539,650,560` packed 4-bit params)
- **Training Hyperparameters:** `MAX_SEQ_LEN=1024`, `BATCH_SIZE=2`, `GRAD_ACCUM=4` (effective batch 8), `fp16=True`, `bf16=False`, `optim="adamw_8bit"`, `lr=2e-4`, linear scheduler, `warmup_steps=1`

## 1. Training & GGUF Export Results (Smoke Check vs. Full 60-Step Run)

| Metric | Phase 1 Smoke Check (`2027-01-01T20:27:33Z`) | Phase 2 Full Mode (`2027-01-01T21:35:56Z`–`21:53:16Z`) | Status |
|:---|:---|:---|:---:|
| Package install (`setup_unsloth.py`) | `1m14s` (preserved `torch 2.14.1+cu130`) | `~1m10s` (preserved `torch 2.14.1+cu130`) | VERIFIED |
| 4-bit model load + Unsloth Qwen3 patching | 36/36 decoder layers patched | 36/36 decoder layers patched | VERIFIED |
| Dataset | Built-in 16-example Alpaca set | `yahma/alpaca-cleaned` (`train[:256]`, 256 examples) | VERIFIED |
| Optimizer steps / epochs | `3` steps | `60` steps (`1.875` epochs) | VERIFIED |
| Step 1 → final step loss | `3.6061` → `2.6766` (step 3) | `2.1086` → `0.8007` (step 60; min `0.6084` @ step 37) | VERIFIED |
| Mean training loss | `3.2779` | `1.0107` | VERIFIED |
| Training runtime | `17.20 s` | `119.09 s` (`1m59s`, `4.08 samples/s`, `0.51 steps/s`) | VERIFIED |
| Peak GPU VRAM allocated | `10.19 GiB` / `14.56 GiB` | `10.60 GiB` / `14.56 GiB` | VERIFIED |
| LoRA adapter save | `/content/lab03_outputs/lora_adapter` | `/content/lab03_outputs/lora_adapter` | VERIFIED |
| GGUF export (`EXPORT_GGUF=1`, `q4_k_m`) | Not executed | Exported & verified `Qwen3-4B-Instruct-2507.Q4_K_M.gguf` (`2.326 GiB`) via Unsloth prebuilt converter (`b13729-mix-8561dd4`, no source build) | VERIFIED |
| End-to-end wall time (load + train + merge + GGUF) | `89.63 s` (no export) | `1021.52 s` (`17m02s`, incl. 16-bit shard download, merge, F16 GGUF convert & `llama-quantize`) | VERIFIED |

### Full-Mode Loss Trajectory (`MAX_STEPS=60`, `yahma/alpaca-cleaned[:256]`)

| Step | 1 | 5 | 10 | 20 | 30 | 40 | 50 | 60 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Loss | `2.1086` | `1.2889` | `1.4571` | `1.1153` | `0.8488` | `1.2635` | `0.6760` | `0.8007` |

## 2. Post-Tune vs. Stock `Q4_K_M` Serving Evaluation (`llama.cpp b13893`, Tesla T4)

Evaluated via [eval_gguf_vs_stock.py](../lab03-posttrain/eval_gguf_vs_stock.py) using prebuilt `llama-bench` (`-ngl 99 -fa 1 -p 512 -n 128 -r 2`) and `llama-cli` (`-ngl 99 -c 2048 -fa on -n 128 --temp 0 --seed 42 --single-turn`):

| Model | Size (GiB) | `llama-bench` `pp512` (tok/s) | `llama-bench` `tg128` (tok/s) | `llama-cli` Alpaca `pp` / `tg` (tok/s) | `llama-cli` Technical `pp` / `tg` (tok/s) | Status |
|:---|---:|---:|---:|---:|---:|:---:|
| Stock `Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | `2.326` | `1797.26 ± 321.05` | `58.68 ± 0.16` | `335.6` / `56.8` (`6.14 s`) | `189.0` / `57.9` (`4.19 s`) | VERIFIED |
| Post-tuned `Qwen3-4B-Instruct-2507.Q4_K_M.gguf` | `2.326` | `2050.02 ± 11.87` | `55.68 ± 0.68` | `356.0` / `56.9` (`4.61 s`) | `230.5` / `56.1` (`3.85 s`) | VERIFIED |

### Sample Generation Comparison (`--temp 0 --seed 42`)

**Prompt (`alpaca_instruction`):**
> `### Instruction: Give three practical tips for organizing a small home workspace.`

- **Stock `Q4_K_M` (`56.8 tok/s`):**
  > 1. **Designate a Specific Area**: Choose a dedicated, clutter-free space for your workspace—ideally near a power source and with good natural light. This helps create a mental association between the area and productivity, reducing distractions.
  > 2. **Use Storage Solutions**: Invest in organizers like drawer dividers, cable management clips, and vertical shelves to keep supplies, tools, and documents neatly arranged and easily accessible.
  > 3. **Establish a Daily Routine**: End each day by tidying up your workspace and putting items back in their proper place. This simple habit prevents clutter from building up and keeps your environment fresh and focused.

- **Post-tuned `Q4_K_M` (`56.9 tok/s`):**
  > 1. Declutter and designate specific areas: Start by removing any unnecessary items from your workspace. Identify the areas where you will be doing your work and designate them for specific tasks, such as a desk for computer work, a shelf for supplies, or a corner for storage.
  > 2. Use storage solutions: Invest in storage solutions such as drawers, bins, and shelves to keep your workspace organized. Label each container to make it easy to find what you need.
  > 3. Keep your workspace clean and tidy: Regularly clean and tidy your workspace to keep it free of clutter and distractions. This will help you stay focused and productive.

**Prompt (`technical_plain`):**
> `Explain in 3 concise sentences why KV cache memory grows linearly with sequence length during LLM inference.`

- **Stock `Q4_K_M` (`57.9 tok/s`):**
  > KV cache memory grows linearly with sequence length because each token in the input sequence generates a corresponding key-value pair that must be stored to enable attention computations for future tokens. Since each new token adds one key and one value to the cache, the total memory required scales directly with the number of tokens processed. This linear growth ensures that the model can maintain context over long sequences, but also limits inference efficiency for very long inputs.

- **Post-tuned `Q4_K_M` (`56.1 tok/s`):**
  > KV cache memory grows linearly with sequence length because each token in the input sequence generates corresponding key and value vectors that are stored in the cache to enable efficient decoding. As the sequence length increases, the number of these key-value pairs increases proportionally, leading to a linear increase in memory usage.

## Key Findings

1. **Full post-train → merge → quantize → serve loop works end-to-end on a single 15 GiB Colab T4 in 17 minutes:** 60 steps of `r=16` QLoRA SFT took only **1m59s** (`10.60 GiB` peak VRAM); the remaining ~15 minutes were CPU/network-bound 16-bit shard download (`85 s`), LoRA merge (`~2.3 min`), F16 GGUF export (`7.50 GiB`, `~2.3 min`), and `llama-quantize` (`q4_k_m`, `~8 min` on 2 vCPUs). Running detached via `subprocess.Popen(..., start_new_session=True)` is required to avoid Colab exec RPC timeouts.
2. **Unsloth `2026.12.19` skips `llama.cpp` source compilation for GGUF export:** `save_pretrained_gguf` automatically fetches a prebuilt `llama.cpp` converter/quantizer bundle (`b13729-mix-8561dd4`) into `/root/.unsloth/llama.cpp/`, avoiding the ~45–60 min 2-vCPU compile bottleneck seen in Lab 01.
3. **Zero serving-speed or footprint tax after merging LoRA into `Q4_K_M`:** Both stock and post-tuned GGUFs are `2.326 GiB` and decode at **56–58 tok/s** in `llama-cli` on the T4 (merging folds LoRA deltas back into the base weights before quantization, so runtime graph and memory traffic are identical).
4. **Clear behavioral shift without catastrophic forgetting:** After 60 steps on `yahma/alpaca-cleaned`, the Alpaca-formatted response dropped Qwen3-Instruct's Markdown bolding (`**Designate a Specific Area**:`) in favor of `alpaca-cleaned`'s plain-text numbered style (`1. Declutter and designate specific areas:`), while retaining accurate technical reasoning on the plain prompt.

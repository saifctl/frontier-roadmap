# Lab 04: LastKV Feasibility & Turing (`sm_75`) Compatibility Probe (Colab T4)

- **Date (UTC):** `2027-01-01T21:57:45Z` – `2027-01-01T22:08:54Z`
- **GPU:** `Tesla T4` (`14.56 GiB` usable VRAM, CUDA compute capability `7.5` / Turing `sm_75`, `torch.cuda.is_bf16_supported() == False`, `including_emulation=False == False`)
- **Stack:** `Python 3.13.18`, `torch 2.14.1+cu130`, `triton 3.8.0`, `transformers 5.24.1`, `fla 0.5.1`, `flash_attn` not installed (Ampere `sm_80+` only)
- **Upstream Repo:** [`Zefan-Cai/LastKV`](https://github.com/Zefan-Cai/LastKV) @ commit `ea44dc3` (`lastkv 0.2.0`, installed via `pip install --no-deps -e /content/LastKV`)
- **Probe Script:** [probe_lastkv_t4.py](../lab04-lastkv/probe_lastkv_t4.py)

## Executive Summary

**Can LastKV's LLM path run on Turing (`sm_75` / Tesla T4)? Partially — with a sharp split between the universal HF retrofit path (WORKS) and the Qwen3.5 / Split-DAG / FP8 / FP16-paged paths (BLOCKED):**

1. **Universal HF Retrofit (`lastkv.models.hf_retrofit`) WORKS on T4 today:** `Qwen/Qwen3-0.6B` (`28L → 1L [L27]`) ran both multi-chunk `prefill_and_generate` (`2.25 s`, `1.17 GiB` peak VRAM, real measured KV compression `34.67 MiB → 8.30 MiB` = **`4.17×`** at 317 tokens; `28.0×` asymptotic) and multi-chunk training `forward + backward` (`0.79 s`, `54/54` finite adapter grads, `3.25 GiB` peak VRAM in `fp16`) across all 3 execution modes (`auto`, `chunk_major`, `layer_major`).
2. **`LastKV-Qwen3.5-4B` checkpoint is NOT published on Hugging Face yet, and its CUDA path (`lastkv.models.qwen3_5`) is HARD-BLOCKED on `sm_75`:** Live HF API queries returned zero `LastKV-Qwen3.5` repos under `ZefanCai` or globally; running `retrofit_qwen3_5` on a synthetic Qwen3.5 config on T4 crashes unconditionally in both `fp16` and `bf16` (with or without `fla`) at `lastkv/ops/sliding_1c_kernels.py:687` with `RuntimeError: FlashAttention only supports Ampere GPUs or newer.`
3. **Hopper Paged QSA Triton kernels (`lastkv.ops.paged.qwen4_qsa_triton`) compile & run on T4 in `bf16` (slow software fallback) but HARD-FAIL in `fp16`** because line 2221 assumes any non-`bfloat16` KV cache is FP8 (`is_fp8 = own_k_cache.dtype != torch.bfloat16`).
4. **FP8 quantization Triton kernel (`quant_fp8_per_tensor_triton`) is HARD-BLOCKED on `sm_75`** at Triton compile time (`type fp8e4nv not supported in this architecture`).

---

## 1. Hugging Face Checkpoint & CLI Audit

### Published `ZefanCai` Checkpoints (Live HF Hub Query, `token=False`)

| Query / Repo | Found? | Notes for 15 GiB T4 |
|:---|:---:|:---|
| `search="LastKV-Qwen3.5"` (global & `author="ZefanCai"`) | **No (`[]`)** | `LastKV-Qwen3.5-4B` / `LastKV-Qwen3.5-4B-Preview` is referenced in repo docs/scripts, not yet uploaded to HF Hub |
| `ZefanCai/LastKV-Qwen4-Preview` | Yes | 35B MoE (`~70 GB` BF16 GPU weights, `113.8 GB` disk) — exceeds 15 GiB T4 VRAM |
| `ZefanCai/LastKV-H3` | Yes | 33.1B Video DiT — exceeds 15 GiB T4 VRAM |
| `ZefanCai/LastKV-NVS-DL3DV` / `Objaverse` | Yes | 184.8M 3D NVS (`24L → 1L`, non-LLM) |
| `Qwen/Qwen3.5-4B` (stock donor) | Yes | Inspected via `lastkv retrofit --inspect` (`qwen3_5_text`, 32L = 24 GDN + 8 Full `[3,7,11,15,19,23,27,31]`) |

### `lastkv` CLI & Upstream `pytest` Results on T4

| Command / Test Suite | Result | Details |
|:---|:---:|:---|
| `pip install --no-deps -e /content/LastKV` | **PASS** | Installed `lastkv 0.2.0` cleanly without modifying `torch 2.14.1+cu130` |
| `lastkv retrofit --model Qwen/Qwen3-0.6B --inspect --json` | **PASS** | `28L → 1L [L27]`, `114,688 B → 4,096 B` BF16/tok (`28.0×` asymptotic) |
| `lastkv retrofit --model Qwen/Qwen3-4B-Instruct-2507 --inspect --json` | **PASS** | `36L → 1L [L35]` |
| `lastkv retrofit --model Qwen/Qwen3.5-4B --inspect --json` | **PASS** | Hybrid `qwen3_5_text`, `8L → 1L [L31]`, `head_dim=256, rotary_dim=64` |
| `lastkv retrofit --model Qwen/Qwen3-0.6B --out-dir /content/lab04_retrofit_cli_out` | **FAIL** | Upstream CLI bug at `lastkv/cli.py:264`: `TypeError: LastKVRetrofittedCausalLM.export_lastkv_checkpoint() got an unexpected keyword argument 'tokenizer'` |
| `pytest tests/test_retrofit_cli.py` | **PASS** (`1/1`, `0.03 s`) | Topology & CLI unit check |
| `pytest tests/test_triton_hip_portability.py` | **PASS** (`1/1`, `0.23 s`) | Static/portability check |
| `pytest tests/test_qwen3_5_lastkv.py` | **PASS** (`6/6`, `24.95 s`) | Uses short-sequence / CPU-safe paths (`S < 16` or CPU) so it does not trigger the `S >= 16` CUDA FA path |
| `pytest tests/test_lastkv_unified.py` | **PASS** (`40/40`, `14.60 s`) | **CPU-only** (`0` CUDA references in file) |

---

## 2. Direct Triton & CUDA Kernel Compatibility Matrix (Tesla T4, `sm_75`)

Every operator below was executed directly on `cuda:0` (`Tesla T4`, `sm_75`, `triton 3.8.0`):

| Operator / Module | `fp16` on `sm_75` | `bf16` on `sm_75` | Exact Error / Hardware Requirement |
|:---|:---:|:---:|:---|
| `lse_merge.merge_lse_2way` (`use_triton=True`) | **PASS** (`1.55 ms`) | **PASS** (`1.00 ms`) | Works natively |
| `lse_merge.merge_lse_3way` (`use_triton=True`) | **PASS** (`2.22 ms`) | **PASS** (`1.60 ms`) | Works natively |
| `sliding_1c_kernels.merge_lse_2way_tiled_diff` (fwd+bwd) | **PASS** (`5.55 ms`) | **PASS** (`2.03 ms`) | Works natively |
| `elementwise.{fused_centered_rmsnorm, fused_rmsnorm, fused_silu_mul, fused_sigmoid_mul}` | **PASS** (`1.64 ms`) | **PASS** (`1.08 ms`) | Works natively |
| `rope_gain.triton_regain_k_rope_bhsd` | **PASS** (`0.62 ms`) | **PASS** (`0.63 ms`) | Works natively |
| `multi_zone_attn.sliding_2zone_attn` (fwd+bwd) | **PASS** (`4.66 ms`) | **PASS** (`3.31 ms`) | Gracefully falls back to PyTorch SDPA when `flash_attn` is absent |
| `l2_persistent_lastkv.l2_persistent_shared_kv_decode` | **PASS** (`2514 ms`* ) | **PASS** (`3366 ms`*) | Compiles & runs; `get_max_persisting_l2_bytes(0) == 0 B` on Turing (L2 persistence requires Ampere `sm_80+`) |
| `fla.ops.gated_delta_rule` (`chunk` + `recurrent`) | **PASS*** (`finite=False` on unnorm rand) | **PASS** (`finite=True`) | Compiles & executes on `sm_75`; `fp16` sensitive to unnormalized `q/k` overflow |
| `paged.qsa_lastkv_multimode_paged_attention` | **FAIL** (`AssertionError`) | **PASS** (`1.71 ms` cached) | Line 2221 (`is_fp8 = own_k_cache.dtype != torch.bfloat16`) misclassifies `fp16` as FP8 and asserts `k_scale/v_scale`; `bf16` compiles on Triton 3.8.0 without Hopper WGMMA/PDL |
| `paged.qsa_lastkv_xhdual_multimode_paged_attention` | **FAIL** (`AssertionError`) | **PASS** (`50.38 s` JIT) | Same `fp16`-as-FP8 bug + `_pack_xhdual_1kv_weights` line 1394 hardcodes `dt = torch.bfloat16` |
| `sliding_1c_kernels.sliding_2zone_attn_v2` (fwd+bwd) | **FAIL** | **FAIL** | `RuntimeError: FlashAttention only supports Ampere GPUs or newer.` (`sliding_1c_kernels.py:687`, `torch.ops.aten._scaled_dot_product_flash_attention`) |
| `sliding_1c_kernels.sliding_1c_fullseq_attn` (fwd+bwd) | **FAIL** | **FAIL** | Same: `RuntimeError: FlashAttention only supports Ampere GPUs or newer.` (`sliding_1c_kernels.py:687`) |
| `elementwise.quant_fp8_per_tensor_triton` | **FAIL** | **FAIL** | `triton.compiler.errors.CompilationError: ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")` (requires Ada `sm_89+`) |

*\*Includes cold Triton JIT compilation time on first invocation.*

---

## 3. End-to-End LLM Retrofit Runs on T4 (`sm_75`)

### A. Universal HF Retrofit (`lastkv.models.hf_retrofit`) on `Qwen/Qwen3-0.6B` (`28L → 1L [L27]`)

Executed with `LastKVRetrofitConfig(chunk_size=64, sink_tokens=4, donor_layers=(27,))`, `54` trainable adapter tensors (`7,077,888` params):

| Operation | `fp16` | `bf16` | Notes |
|:---|:---|:---|:---|
| `prefill_and_generate` (`301` prompt + `16` gen tok) | **PASS** (`2.25 s`, `1.17 GiB` peak) | **PASS** (`2.83 s`, `2.71 GiB` peak) | Real measured KV cache: `36,356,096 B` (`34.67 MiB`) → `8,708,096 B` (`8.30 MiB`), **`4.17×`** compression at `317` tok (`28.0×` asymptotic) |
| Multi-chunk training `fwd + bwd` (`S=140 > 2C`, `auto`) | **PASS** (`0.79 s`, `loss=8.4529`, `54/54` finite grads, `3.25 GiB` peak) | **PASS** (`0.79 s`, `loss=8.4775`, `54/54` finite grads, `1.84 GiB` peak) | All 3 execution modes (`auto`, `chunk_major`, `layer_major`) passed identically (`loss=8.6785` on test prompt) |
| Zero-shot output quality (before distillation) | Gibberish (`'极速onautnad discouragediards...'`) | Gibberish (`' 字ণ tek재 tek 재štREV...'`) | Empirically confirms LastKV is **not** zero-shot: cross-chunk adapter distillation is mandatory |

### B. `Qwen3.5` Hybrid Retrofit (`lastkv.models.qwen3_5.retrofit_qwen3_5`) on Synthetic 8L Model (`CUDA`)

| Config (`S=96`, `chunk_size=32`, `donor_layers=(7,)`) | Result | Exact Error |
|:---|:---:|:---|
| `fp16`, `use_fla_gdn=True` | **FAIL** | `RuntimeError: FlashAttention only supports Ampere GPUs or newer.` (`retrofit_qwen3_5.py:436` → `sliding_1c_kernels.py:687`) |
| `fp16`, `use_fla_gdn=False` | **FAIL** | Exact same error (`sliding_1c_kernels.py:687`) |
| `bf16`, `use_fla_gdn=True` | **FAIL** | Exact same error (`sliding_1c_kernels.py:687`) |
| `bf16`, `use_fla_gdn=False` | **FAIL** | Exact same error (`sliding_1c_kernels.py:687`) |

---

## 4. Exact Blockers & What a Small-Donor Retrofit on T4 Requires

### Exact Blockers Identified on Turing (`sm_75`)

1. **Ampere-only FlashAttention dispatch (`sliding_1c_kernels.py:687` & `retrofit_qwen3_5.py:436`):** `_AtenFlashAttnWithLSEFn` calls `torch.ops.aten._scaled_dot_product_flash_attention` without checking `torch.cuda.get_device_capability()[0] >= 8`, hard-blocking `sliding_2zone_attn_v2`, `sliding_1c_fullseq_attn`, and the entire `Qwen3.5` CUDA path (`S >= 16`) on Turing.
2. **FP8 E4M3FN architecture requirement (`elementwise.py`):** `quant_fp8_per_tensor_triton` emits `fp8e4nv`, which Triton rejects on `sm_75` (needs Ada `sm_89+`).
3. **BF16 hardcoding in Paged QSA (`qwen4_qsa_triton.py:1394, 2221`):** Treats `fp16` KV caches as FP8 and hardcodes `torch.bfloat16` weight packing. While Triton 3.8.0 compiles the `bf16` kernel on `sm_75`, Turing lacks native BF16 Tensor Cores (emulated/FP32 fallback, slower + higher memory).
4. **CLI export bug (`lastkv/cli.py:264`):** `lastkv retrofit --out-dir ...` passes `tokenizer=tok` to `export_lastkv_checkpoint()`, which does not accept `tokenizer`.
5. **Missing public 4B checkpoint:** `ZefanCai/LastKV-Qwen3.5-4B` is not yet published on HF Hub; only 35B/33B LLM/Video and 185M 3D-NVS checkpoints are public.

### What a Small-Donor Retrofit on Colab T4 Needs (Tier 1 #1 Path Forward)

Because `lastkv.models.hf_retrofit` (`Qwen/Qwen3-0.6B` or `Qwen/Qwen2.5-0.5B` / `1.5B`) **already passes inference, KV compression, and multi-chunk autograd on T4 in `fp16`**, a real T4 small-donor LastKV benchmark is **unblocked right now** without waiting on `LastKV-Qwen3.5-4B` or Hopper hardware, provided we:

1. **Use `lastkv.models.hf_retrofit` directly in Python (bypassing `lastkv/cli.py:264`)** on a standard GQA donor such as `Qwen/Qwen3-0.6B` (`28L → 1L`, `1.2 GiB` fp16 weights, fits comfortably in 15 GiB VRAM alongside a frozen full-KV teacher or Same-Weight `DeepChunkKLDistillLoss` + `OPD-RL` from `examples/posttrain_llm_retrofit.py`).
2. **Stay in `fp16` with `multi_zone_attn` / SDPA (`hf_retrofit` default)** — avoid `sliding_1c_kernels.py` (`_AtenFlashAttnWithLSEFn`), FP8 (`quant_fp8_per_tensor_triton`), and `qwen4_qsa_triton` (`fp16` blocked).
3. **If targeting `Qwen/Qwen3.5-4B` on T4 later:** patch `retrofit_qwen3_5.py:436` and `sliding_1c_kernels.py:687` to gate `_scaled_dot_product_flash_attention` on `torch.cuda.get_device_capability()[0] >= 8` and fall back to `torch.ops.aten._scaled_dot_product_efficient_attention` (which returns LSE and supports Turing `sm_75` in `fp16`) or `multi_zone_attn.sdpa_with_lse`, plus 4-bit/LoRA or gradient-checkpointed adapter training to stay under 15 GiB VRAM (`Qwen3.5-4B` fp16 weights alone are ~8 GiB).
4. **Long-context distillation budget:** Train `DualSubspaceAdapter` (`7.1M` params on Qwen3-0.6B) on sequences `S >= 3 * C` (e.g., `C=256` or `512`, `S=1024..2048`) with `DeepChunkKLDistillLoss` (Same-Weight Full-KV teacher → 1-KV student), then measure real KV bytes/token before vs. after and WikiText/long-context perplexity delta on T4.

---

## 5. Phase 3 Retrofit Benchmark (`Qwen/Qwen3-0.6B`, `hf_retrofit`, `fp16` on Tesla T4)

- **Date (UTC):** `2027-01-01T22:33:03Z` – `2027-01-01T23:13:38Z`
- **Scripts:** [train_retrofit_distill.py](../lab04-lastkv/train_retrofit_distill.py) & [eval_retrofit_bench.py](../lab04-lastkv/eval_retrofit_bench.py)
- **Donor Model:** `Qwen/Qwen3-0.6B` (`596,049,920` params, `28L`, `16` Q heads, `8` KV heads, `head_dim=128`, `fp16` backbone)
- **Retrofit Config:** `LastKVRetrofitConfig(donor_layers=(27,), chunk_size=128, sink_tokens=4, prev_chunk_mode="sliding_1c", use_dual_subspace=True, cross_head=False, dyn_rank=32, gated_dyn=True, execution_mode="auto")`
- **Distillation Corpus & Loss:** `Salesforce/wikitext` (`wikitext-2-raw-v1`, `token=False`), shuffled unique `S=512` (`4 × C`) sequences, `DeepChunkKLDistillLoss(temperature=1.0, kl_weight=1.0, ce_weight=0.25, chunk_size=128, deep_chunk_weight=4.0)`.
- **Checkpoint Round-Trip:** Exported via `export_lastkv_checkpoint()` and reloaded cleanly via upstream `load_lastkv_retrofitted()` (`lastkv_alphas.safetensors` + relative `config.json`).

### 5.1 Bounded Distillation Runs (Stage 1 Adapter-Only vs. Stage 2 Attention-Unfrozen Ablation)

To separate **adapter-only** capacity from **donor/consumer attention adaptation**, we ran two bounded passes on the T4:

| Stage | Trainable Parameters | Training Budget | Runtime / Speed | Peak VRAM | Val KL (`step 0 → end`) | Val PPL (`S=512`, stock `20.47`) | Deep-Chunk Val PPL (`pos >= 256`, stock `16.39`) | Status |
|:---|:---|:---|:---|---:|---:|---:|---:|:---:|
| **Stage 1: Adapter-only** (frozen `fp16` backbone) | `17,694,720` (`2.97%`, `216` fp32 tensors: `M_k, M_v` + gated SwiGLU `dyn_rank=32`) | `300` steps, `B=2`, `GA=2` (`614,400` unique tok), AdamW `lr=3e-3 → 1e-4` | `932.05 s` (`15m32s`, `3.11 s/step`, `659.2 tok/s`) | `10.45 GiB` | `12.2346 → 3.2858` | `197,822.16 → 222.61` | `9,560,503.52 → 405.08` | **VERIFIED** |
| **Stage 2: + Unfrozen `self_attn`** (`freeze_backbone_mlp=True`, warm-started from Stage 1, separate frozen stock `fp16` teacher) | `193,862,656` (`32.53%`: `17.69M` adapters + `176.17M` `self_attn` across `28L`, MLPs/embeds frozen) | `150` steps, `B=1`, `GA=4` (`307,200` tok), `AdamW8bit` `adapter_lr=1e-3`, `attn_lr=2e-4`, `autocast(fp16)` | `944.49 s` (`15m44s`, `6.30 s/step`, `325.3 tok/s`) | `8.46 GiB` | `3.2859 → 2.2447` | `222.62 → 96.83` | `405.11 → 128.26` | **VERIFIED** (val); `test` eval **UNVERIFIED**\* |

*\*Colab recycled the `train` T4 VM immediately after Stage 2 finished exporting `/content/lab04_distilled_attn_ckpt` and downloading its training/validation JSON; therefore Stage 2's held-out `test`-split PPL and sample generations did not run (**UNVERIFIED**). All numbers in Sections 5.2–5.4 below were measured on the Stage 1 distilled checkpoint.*

#### Validation Loss & Perplexity Trajectories (`wikitext-2-raw-v1` `validation`, `12 × 512` tok)

| Stage / Step | `val_kl` | `val_ce` | Overall `val_ppl` (stock `20.468`) | Deep-Chunk `pos >= 256` PPL (stock `16.394`) |
|:---|---:|---:|---:|---:|
| Stage 1 — Step `0` (Zero-shot) | `12.2346` | `14.5237` | `197,822.155` | `9,560,503.516` |
| Stage 1 — Step `50` | `4.7652` | `7.1925` | `710.325` | `2,029.261` |
| Stage 1 — Step `100` | `3.9274` | `6.4040` | `381.325` | `826.150` |
| Stage 1 — Step `150` | `3.5605` | `6.0261` | `276.125` | `546.122` |
| Stage 1 — Step `200` | `3.4022` | `5.8630` | `241.326` | `455.057` |
| Stage 1 — Step `250` | `3.2989` | `5.7762` | `224.870` | `412.612` |
| Stage 1 — Step `300` (Plateau) | `3.2858` | `5.7608` | `222.608` | `405.076` |
| Stage 2 (`+self_attn`) — Step `50` | `3.0901` | `5.5682` | `187.017` | `329.042` |
| Stage 2 (`+self_attn`) — Step `100` | `2.6593` | `5.1243` | `127.187` | `203.049` |
| Stage 2 (`+self_attn`) — Step `150` (Still dropping) | `2.2447` | `4.7393` | `96.829` | `128.260` |

### 5.2 (a) Measured KV Cache Compression at 1k / 4k / 8k Tokens (`fp16`)

Measured directly from live GPU tensors inside Stock HF `DynamicCache` (`28L × 2 × 8 × L × 128 × 2 B`) vs. `LastKVIncrementalSession` (`1` active donor layer `L27` + `27` consumer sliding windows of `C - 1 = 127` tok + `27 × 4` sink tokens = `13.82 MiB` fixed consumer overhead). Every active byte count matched `cache_memory_report()` to the exact byte:

| Prompt Depth `L` | Stock Full-KV (`MiB`) | LastKV Active (`MiB`) | Breakdown: Donor / Consumer Win / Sinks (`MiB`) | Measured Compression (`at L` / `at L+64`) | % of `28.0×` Asymptotic Claim | Live VRAM Delta Prefill (Stock → LastKV) | Peak VRAM (Stock → LastKV) | Status |
|---:|---:|---:|:---|:---:|---:|:---:|:---:|:---:|
| **`1024`** | `112.00` | `17.82` | `4.00` / `13.39` / `0.42` | **`6.29×`** / `6.59×` | `22.5%` | `260.38 → 18.37 MiB` | `1.58 → 1.24 GiB` | **VERIFIED** |
| **`4096`** | `448.00` | `29.82` | `16.00` / `13.39` / `0.42` | **`15.03×`** / `15.13×` | `53.7%` | `596.38 → 30.37 MiB` | `1.91 → 1.37 GiB` | **VERIFIED** |
| **`8192`** | `896.00` | `45.82` | `32.00` / `13.39` / `0.42` | **`19.56×`** / `19.60×` | `69.9%` | `1,044.38 → 46.37 MiB` | `2.35 → 1.54 GiB` | **VERIFIED** |
| **`∞` (Asymptotic)** | `112 KiB/tok` | `4 KiB/tok` | `L27` only (`27L` consumer overhead vanishes) | `28.00×` (theoretical) | `100.0%` | — | — | Theoretical |

*Note: `StaticLastKVCache` preallocates `L + 64` slots for the donor buffer (`+0.25 MiB` ahead of active `L`), so total allocated LastKV cache bytes at prompt `L` are `18.07 / 30.07 / 46.07 MiB` — matching active bytes at `L + 64`.*

### 5.3 (b) Quality Retention vs. Stock Donor (Held-Out Perplexity & Side-by-Side Generations)

#### Held-Out Perplexity (`Salesforce/wikitext` `wikitext-2-raw-v1` `test` split, `16` sequences per length)

| Eval Horizon & Position Zone | Tokens | Stock Full-KV PPL | Zero-Shot LastKV PPL (Step 0) | Stage 1 Adapter-Only PPL (Step 300) | ΔPPL vs. Stock (Stage 1) | Stage 2 (`+self_attn`) Test PPL | Status |
|:---|---:|---:|---:|---:|---:|:---:|:---:|
| **`S = 512` overall** (`4 × C`, matches train len) | `8,176` | `34.332` | `422,441.267` | `361.872` | `+327.540` (`10.5×`) | *UNVERIFIED (VM recycled)* | **VERIFIED** (S1) |
| **`S = 1024` overall** (`8 × C`, `2×` train len) | `16,368` | `21.519` | `4,772,549.659` | `365.325` | `+343.806` (`17.0×`) | *UNVERIFIED (VM recycled)* | **VERIFIED** (S1) |
| ↳ `chunk0_local` (`pos 1..127`, pure own KV) | `2,032` | `47.031` | `47.017` | `47.017` | `-0.014` (`1.00×`) | — | **VERIFIED** |
| ↳ `chunk1_first_donor` (`pos 128..255`) | `2,048` | `26.762` | `480,436.321` | `455.241` | `+428.479` (`17.0×`) | — | **VERIFIED** |
| ↳ `deep_2c_to_4c` (`pos 256..511`, in-dist deep) | `4,096` | `17.176` | `17,537,574.313` | `314.007` | `+296.831` (`18.3×`) | — | **VERIFIED** |
| ↳ `deep_extrap_gt4c` (`pos 512..1023`, `>4C` extrap) | `8,192` | `18.787` | `77,137,388.724` | `620.193` | `+601.406` (`33.0×`) | — | **VERIFIED** |

#### Side-by-Side Sample Generations (`max_new_tokens=96`, greedy, every prompt `> 2C = 256` tokens so 100% of generated tokens read the shared L27 donor KV)

1. **`wikitext_continuation` (`280` prompt tokens, held-out WikiText-2 test tail: `...Time reported on Rif`)**
   - **Stock Full-KV:** `enburg as a " 18 @-@ year @-@ old college football star . " Rifenburg was also a member of the University of Michigan football team in 1944 . He played in the Big Ten Conference and was a member of the 1944 Big Ten Championship game .` *(repeats sentence)*
   - **Zero-Shot LastKV (Step 0):** `ur数 MontzejLY@jsAすぎて数 anniversaryolverheetsolly teenitarian.badlogicrarianriculum一篇elihoodourneyuably总局incerely号线assistantacyersholarsullyUSегัчьnees辉煌...`
   - **Stage 1 Adapter-Only Distilled (Step 300):** ` , and the 19999999999999999999999999999999999999999999999999999999999999999999999999999999999999`

2. **`technical_recall_summary` (`465` prompt tokens, technical brief on KV cache + 3-bullet recall prompt)**
   - **Stock Full-KV:**
     ```text
     - 112 KiB
     - Layer 27
     - No mutation
     ```
     *(followed by repeated closing fences)*
   - **Zero-Shot LastKV (Step 0):** ` resources__('avanainingurchasehoodergartenloombergolveDMETHOD-resolutionunteeracyoroughDMETHOD kindsignment much prêt年来 behaturity florovenergarten的小 __理所说idenceolutionicial’s new...`
   - **Stage 1 Adapter-Only Distilled (Step 300):** ` the 10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000`

3. **`python_code_completion` (`332` prompt tokens, `ModelKVSpec` + `lastkv_active_bytes` + `def compression_ratio(...)` docstring)**
   - **Stock Full-KV:**
     ```python
         full_kv_bytes = spec.full_kv_bytes(seq_len, batch_size=1)
         lastkv_bytes = lastkv_active_bytes(
             spec,
             seq_len,
             chunk_size,
             sink_tokens,
             num_donors,
             batch_size=1,
         )
         return full_kv_bytes / lastkv_bytes
     ```
   - **Zero-Shot LastKV (Step 0):** `.fxml MiscothersAtl宫reshbesch gloss舍notesRIORITYitches查iants Pfolio角落ерьords places stages髓wij overallbler no others little Unbler ____inecraft...`
   - **Stage 1 Adapter-Only Distilled (Step 300):** ` the first process is the process, 1920000 ) is the first 1920 1 ) is the process is the first process is the process is the process is the process is the process is a 192 ) is the process .`

### 5.4 (c) Prefill & Decode Throughput at Depth (`fp16` on Tesla T4, `64` Timed Greedy Decode Tokens)

Stock `Qwen/Qwen3-0.6B` uses HuggingFace `DynamicCache` + fused PyTorch SDPA (`chunked 512-tok prefill`); Retrofitted LastKV uses `LastKVIncrementalSession` (`incremental_prefill_or_decode`, `C=128`, `sink=4`, `dyn_rank=32`):

| Depth `L` | Stock Prefill (`tok/s` / `s`) | LastKV Prefill (`tok/s` / `s`) | Stock Decode (`tok/s` / `ms/tok`) | LastKV Decode (`tok/s` / `ms/tok`) | Decode Speed Ratio (LastKV / Stock) | Status |
|---:|---:|---:|---:|---:|---:|:---:|
| **`1024`** | `6,915.2` (`0.148 s`) | `796.5` (`1.286 s`) | **`22.73`** (`44.00 ms`) | **`8.21`** (`121.84 ms`) | **`0.36×`** (`2.77×` slower) | **VERIFIED** |
| **`4096`** | `5,780.2` (`0.709 s`) | `788.5` (`5.195 s`) | **`21.62`** (`46.26 ms`) | **`7.63`** (`131.08 ms`) | **`0.35×`** (`2.83×` slower) | **VERIFIED** |
| **`8192`** | `4,457.0` (`1.838 s`) | `558.1` (`14.678 s`) | **`25.47`** (`39.26 ms`) | **`6.65`** (`150.36 ms`) | **`0.26×`** (`3.83×` slower) | **VERIFIED** |

### 5.5 Phase 3 Key Engineering Findings

1. **KV compression reproduces empirically to the exact byte:** On `Qwen/Qwen3-0.6B` (`28L → 1L [L27]`, `C=128`, `sink=4`), real GPU KV cache tensors shrink from `112.00 → 17.82 MiB` (**`6.29×`**) at 1k, `448.00 → 29.82 MiB` (**`15.03×`**) at 4k, and `896.00 → 45.82 MiB` (**`19.56×`**) at 8k, reducing live 8k prefill VRAM delta by `22.5×` (`1,044 MiB → 46.4 MiB`) and converging cleanly toward the `28.0×` asymptotic bound as `L >> 27 × 131`.
2. **Adapter-only distillation (`2.97%` params, frozen donor) plateaus under this budget:** 300 steps (`614k` tokens, `15.5 min` on T4) cut held-out `S=1024` PPL by **`13,064×`** (`4.77M → 365.3`) and deep-chunk PPL by **`55,850×–124,376×`**, eliminating multilingual gibberish — **yet plateaued around `val_ppl ~223` (`test_ppl ~365`) with degenerate greedy repetition loops**. This is not evidence of a hard representational ceiling: the learning rate decayed `3e-3 → 1e-4` over the same 300 steps, so the flattening may partly or wholly reflect the schedule, and no longer or constant-LR adapter-only run was done to separate the two. One plausible, untested contributor is that frozen layer `27`'s `k_proj/v_proj` were never trained to retain early-layer lexical/syntactic features for layers `0–26`.
3. **Unfreezing attention projections (`freeze_backbone_mlp=True`) moves past the Stage 1 plateau:** Warm-starting from Stage 1 and unfreezing `self_attn` (`32.5%` params, `AdamW8bit`, `8.46 GiB` peak VRAM) cut `val_ppl` from `222.6 → 96.8` and deep-chunk `val_ppl` from `405.1 → 128.3` (`3.16×` improvement) in just 150 steps (`307k` tokens) while still descending steeply. Stage 2 also restarted the learning rate (`adapter_lr=1e-3`, `attn_lr=2e-4`) and added training tokens, so the gain cannot be attributed to unfreezing alone. Recovering near-stock `~20` PPL on a `28L → 1L` full-retrofit likely needs a much larger post-training budget; that was not tested.
4. **Without fused kernels, universal `hf_retrofit` trades decode latency (`0.26×–0.36×` speed) for `19.6×` KV compression:** Every consumer decode step in `lastkv/models/hf_retrofit/retrofit.py:747–837` runs eager Python masks, two separate `sdpa_with_lse` calls (materializing FP32 attention score matrices in `multi_zone_attn.py:93`), `DualSubspaceAdapter` BMMs, and `torch.cat(...).contiguous()` window shifts across 27 layers, versus stock HF's fused SDPA. Realizing *both* `~20×` KV compression *and* decode speedup on commodity GPUs requires a fused shared-KV attention kernel (e.g., fixing the `fp16` paged Triton bug below or implementing the `llama.cpp` shared-KV engine spec).

---

## 6. Upstream Issues Report (`Zefan-Cai/LastKV` @ `ea44dc3`)

Paste-ready bug reports verified directly against [`Zefan-Cai/LastKV`](https://github.com/Zefan-Cai/LastKV) commit `ea44dc35181b90c49c932cda01445069606149a3` on `Tesla T4` (`sm_75`, CUDA `7.5`, `Python 3.13.18`, `torch 2.14.1+cu130`, `triton 3.8.0`, `transformers 5.24.1`).

---

### Issue 1: `lastkv retrofit --out-dir` crashes with `TypeError: unexpected keyword argument 'tokenizer'` (`lastkv/cli.py:264`)

- **Component:** `lastkv/cli.py:264`, `lastkv/models/hf_retrofit/retrofit.py:887`
- **Severity:** High — breaks CLI checkpoint export for all non-Qwen3.5 HuggingFace models (`Llama`, `Qwen2`, `Qwen3`, `Mistral`, etc.).
- **Root Cause:**
  `lastkv/cli.py:264` passes `tokenizer=tok`:
  ```python
  # lastkv/cli.py:264
  wrapped.export_lastkv_checkpoint(args.out_dir, tokenizer=tok)
  ```
  However, `LastKVRetrofittedCausalLM.export_lastkv_checkpoint` in `lastkv/models/hf_retrofit/retrofit.py:887` does not accept a `tokenizer` parameter:
  ```python
  # lastkv/models/hf_retrofit/retrofit.py:887
  def export_lastkv_checkpoint(self, save_dir: str) -> str:
  ```
- **Minimal Repro:**
  ```bash
  lastkv retrofit --model Qwen/Qwen3-0.6B --out-dir /tmp/lastkv_out
  ```
- **Actual Error:**
  ```text
  TypeError: LastKVRetrofittedCausalLM.export_lastkv_checkpoint() got an unexpected keyword argument 'tokenizer'
  ```
- **Suggested Fix:**
  Add `tokenizer: Optional[Any] = None` to `LastKVRetrofittedCausalLM.export_lastkv_checkpoint(self, save_dir: str, tokenizer: Optional[Any] = None) -> str` and call `if tokenizer is not None and hasattr(tokenizer, "save_pretrained"): tokenizer.save_pretrained(save_dir)`.

---

### Issue 2: `sliding_1c_kernels` & `qwen3_5` unconditionally call Ampere-only `aten._scaled_dot_product_flash_attention` (hard crash on Turing `sm_75`)

- **Component:** `lastkv/ops/sliding_1c_kernels.py:687` (`_AtenFlashAttnWithLSEFn`), `lastkv/models/qwen3_5/retrofit_qwen3_5.py:436` (`_fast_causal_with_lse_bhsd`)
- **Severity:** Blocker on pre-Ampere GPUs (`sm_75` Turing / Tesla T4 / RTX 20xx).
- **Root Cause:**
  `_AtenFlashAttnWithLSEFn.forward` (`sliding_1c_kernels.py:687`) unconditionally dispatches `torch.ops.aten._scaled_dot_product_flash_attention(...)`, and `_fast_causal_with_lse_bhsd` (`retrofit_qwen3_5.py:436`) routes every CUDA `fp16`/`bf16` tensor with `S >= 16` into `_aten_bottom_right_causal_with_lse_bshd` (`sliding_1c_kernels.py:761, 769, 772`) without checking `torch.cuda.get_device_capability(q.device)[0] >= 8`.
  ```python
  # lastkv/models/qwen3_5/retrofit_qwen3_5.py:436
  if q_bhsd.is_cuda and q_bhsd.dtype in (torch.bfloat16, torch.float16) and q_bhsd.size(2) >= 16:
  ```
  ```python
  # lastkv/ops/sliding_1c_kernels.py:687
  res = torch.ops.aten._scaled_dot_product_flash_attention(
      q_bhsd, k_bhsd, v_bhsd, 0.0, is_causal, False, scale=scale
  )
  ```
  *(Note: `pytest tests/test_qwen3_5_lastkv.py` passes on T4 only because its unit tests use CPU or short sequences `S < 16`.)*
- **Minimal Repro (on `sm_75`):**
  ```python
  import torch
  from lastkv.ops.sliding_1c_kernels import sliding_1c_fullseq_attn

  q = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.float16)
  k1, v1, k2, v2 = [torch.randn_like(q) for _ in range(4)]
  out = sliding_1c_fullseq_attn(q, k1, v1, k2, v2, window_size=64)
  ```
- **Actual Error (identical for `sliding_2zone_attn_v2`, `sliding_1c_fullseq_attn`, and `retrofit_qwen3_5` in both `fp16` and `bf16`, with `use_fla_gdn=True` or `False`):**
  ```text
  RuntimeError: FlashAttention only supports Ampere GPUs or newer.
  ```
- **Suggested Fix:**
  Gate FlashAttention dispatch on `torch.cuda.get_device_capability(q.device)[0] >= 8`, falling back on `sm_75` to `torch.ops.aten._scaled_dot_product_efficient_attention` (which returns `(out, lse)` on Turing `fp16`) or the existing `lastkv.ops.multi_zone_attn.sdpa_with_lse` path (already used by `retrofit_qwen3_5.py:455`).

---

### Issue 3: `quant_fp8_per_tensor_triton` fails to compile on `sm_75` due to unconditional `fp8e4nv` (`torch.float8_e4m3fn`) Triton kernel

- **Component:** `lastkv/ops/elementwise.py:314–356` (`quant_fp8_per_tensor_triton`)
- **Severity:** Blocker for FP8 quantization paths on pre-Ada (`< sm_89`) GPUs.
- **Root Cause:**
  Line 324 checks only `if not (_TRITON_AVAILABLE and wc.is_cuda):` and then allocates `torch.float8_e4m3fn` (line 354) and invokes `_fp8_pertensor_cast_kernel` (line 355) without checking GPU compute capability for native E4M3FN support (`>= (8, 9)`).
  ```python
  # lastkv/ops/elementwise.py:354-355
  q = out_q if out_q is not None else torch.empty(wc.shape, dtype=torch.float8_e4m3fn, device=wc.device)
  _fp8_pertensor_cast_kernel[(n_blk,)](wc, inv_sc, q, N, BLOCK=BLOCK, num_warps=4)
  ```
- **Minimal Repro (on `sm_75`):**
  ```python
  import torch
  from lastkv.ops.elementwise import quant_fp8_per_tensor_triton

  w = torch.randn(256, 256, device="cuda", dtype=torch.float16)
  q, scale = quant_fp8_per_tensor_triton(w)
  ```
- **Actual Error:**
  ```text
  triton.compiler.errors.CompilationError: ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")
  ```
- **Suggested Fix:**
  Check `torch.cuda.get_device_capability(wc.device) >= (8, 9)` before launching `_fp8_pertensor_cast_kernel`; otherwise fall back to the existing PyTorch path (`elementwise.py:325–339`) or raise a descriptive `NotImplementedError` stating Ada/Hopper (`sm_89+`) is required.

---

### Issue 4: Paged QSA Triton kernels misclassify `float16` KV caches as FP8 and hardcode `bfloat16` weight packing (`lastkv/ops/paged/qwen4_qsa_triton.py:2221`, `2385`, `1394`, `2392`)

- **Component:** `lastkv/ops/paged/qwen4_qsa_triton.py` (`qsa_lastkv_multimode_paged_attention:2221`, `qsa_lastkv_xhdual_multimode_paged_attention:2385, 2392`, `_pack_xhdual_1kv_weights:1394`)
- **Severity:** High — breaks all `torch.float16` callers (critical on Turing `sm_75`, which has native FP16 Tensor Cores but lacks hardware BF16).
- **Root Cause:**
  Both multimode paged attention entrypoints assume any KV cache whose dtype is not `torch.bfloat16` must be FP8:
  ```python
  # lastkv/ops/paged/qwen4_qsa_triton.py:2221 (and identical at line 2385)
  is_fp8 = own_k_cache.dtype != torch.bfloat16
  ...
  if is_fp8:
      assert k_scale is not None and v_scale is not None  # line 2226
  ```
  By contrast, other functions in the same file explicitly check FP8 dtypes (`orig_dt in (torch.float8_e4m3fn, torch.uint8)` at lines `1219, 1253`, and `own_kv_cache.dtype == torch.uint8` at lines `2760, 2853`). Additionally, `_pack_xhdual_1kv_weights` (line `1394`) and `qsa_lastkv_xhdual_multimode_paged_attention` (line `2392`) hardcode `dt = torch.bfloat16`.
- **Minimal Repro (any CUDA GPU, verified on `sm_75`):**
  ```python
  import torch
  from lastkv.ops.paged.qwen4_qsa_triton import qsa_lastkv_multimode_paged_attention

  dt = torch.float16
  q = torch.randn(4, 16, 256, device="cuda", dtype=dt)
  kv = torch.randn(8, 16, 2, 256, device="cuda", dtype=dt)
  indices = torch.arange(64, device="cuda", dtype=torch.int32).unsqueeze(0).expand(4, -1).contiguous()
  bt = torch.arange(8, device="cuda", dtype=torch.int32).unsqueeze(0).contiguous()
  out = torch.empty_like(q)
  qsa_lastkv_multimode_paged_attention(
      q, kv, kv, kv, kv, indices, bt, bt,
      torch.zeros(4, device="cuda", dtype=torch.int32),
      torch.tensor([64, 65, 66, 67], device="cuda", dtype=torch.int32),
      torch.tensor([68], device="cuda", dtype=torch.int32),
      torch.tensor([0, 4], device="cuda", dtype=torch.int32),
      torch.ones(16, device="cuda", dtype=torch.float32),
      torch.ones(16, device="cuda", dtype=torch.float32),
      lastkv_chunk_size=32, use_prefill_config=False, out=out,
      output_gate=torch.ones_like(q), sink_tokens=4, prev_chunk_mode="sliding_1c",
  )
  ```
- **Actual Error:**
  ```text
  AssertionError  # at qwen4_qsa_triton.py:2226 (assert k_scale is not None and v_scale is not None)
  ```
  *(Note: the identical call with `dt = torch.bfloat16` compiles and succeeds on T4 in `1.71 ms` cached, proving the underlying Triton kernel itself supports `sm_75` — only the dtype check and hardcoded `dt = torch.bfloat16` block `fp16`.)*
- **Suggested Fix:**
  Replace `is_fp8 = own_k_cache.dtype != torch.bfloat16` at lines `2221` and `2385` with `is_fp8 = own_k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)` (matching lines `1219, 1253`), and replace hardcoded `dt = torch.bfloat16` at lines `1394` and `2392` with `dt = q.dtype` (or `torch.bfloat16 if is_fp8 else own_k_cache.dtype`).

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

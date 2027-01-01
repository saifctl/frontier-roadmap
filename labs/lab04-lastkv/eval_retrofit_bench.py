"""Phase 3 benchmark for retrofitted & distilled Qwen/Qwen3-0.6B (LastKV hf_retrofit, fp16) on Colab T4.

Compares Stock Qwen/Qwen3-0.6B (Full-KV fp16), Zero-shot Retrofitted LastKV (step 0),
and Distilled Retrofitted LastKV (loaded from /content/lab04_distilled_ckpt) on:
  (a) Real measured KV cache bytes & compression ratio at 1024 / 4096 / 8192 tokens
  (b) Held-out WikiText-2 test perplexity (S=512 and S=1024 with chunk-depth breakdown)
      + side-by-side greedy sample generations on >256-token prompts (all gen tokens > 2*C)
  (c) Prefill & 64-token decode tok/s at 1024 / 4096 / 8192 token depth (retrofitted vs stock fp16)

Run via:
    colab --auth=adc exec -s train --timeout 300 -f labs/lab04-lastkv/eval_retrofit_bench.py

Optional env vars (--env KEY=VALUE):
    MODEL_ID          Stock donor HF model id (default: Qwen/Qwen3-0.6B)
    CKPT_DIR          Distilled LastKV checkpoint dir (default: /content/lab04_distilled_ckpt)
    DECODE_TOKENS     Timed autoregressive decode tokens per depth (default: 64)
    PPL_SEQS          Number of held-out WikiText-2 test sequences per length (default: 16)
    GEN_TOKENS        Tokens to generate for side-by-side samples (default: 96)
    OUT_JSON          Output benchmark JSON path (default: /content/lab04_phase3_bench.json)
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/content/LastKV")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from lastkv.models.hf_retrofit import (
    LastKVRetrofitConfig,
    load_lastkv_retrofitted,
    retrofit_hf_causal_lm,
)


MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-0.6B")
CKPT_DIR = Path(os.environ.get("CKPT_DIR", "/content/lab04_distilled_ckpt"))
DECODE_TOKENS = int(os.environ.get("DECODE_TOKENS", "64"))
PPL_SEQS = int(os.environ.get("PPL_SEQS", "16"))
GEN_TOKENS = int(os.environ.get("GEN_TOKENS", "96"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/lab04_phase3_bench.json"))


def hf_cache_bytes(past_key_values) -> int:
    """Measure exact GPU tensor bytes held by a HuggingFace KV cache (transformers 4.x / 5.x)."""
    if past_key_values is None:
        return 0
    total = 0
    # transformers 5.x DynamicCache stores .layers where each layer has .keys and .values
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if isinstance(k, torch.Tensor):
                total += k.numel() * k.element_size()
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
        if total > 0:
            return total
    # transformers 4.x DynamicCache stores .key_cache and .value_cache
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            if isinstance(k, torch.Tensor):
                total += k.numel() * k.element_size()
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
        if total > 0:
            return total
    # Legacy tuple-of-tuples
    if isinstance(past_key_values, (tuple, list)):
        for kv in past_key_values:
            if isinstance(kv, (tuple, list)) and len(kv) >= 2:
                for t in kv[:2]:
                    if isinstance(t, torch.Tensor):
                        total += t.numel() * t.element_size()
    return total


def lastkv_session_bytes(session) -> dict:
    """Measure exact live GPU KV tensor bytes inside a LastKVIncrementalSession."""
    donor_active = 0
    donor_prealloc = 0
    for dc in session.donor_caches.values():
        elem = dc.k_buf.element_size()
        donor_prealloc += (dc.k_buf.numel() + dc.v_buf.numel()) * elem
        k_act = dc.k_buf[:, :, : dc.seq_len, :]
        v_act = dc.v_buf[:, :, : dc.seq_len, :]
        donor_active += (k_act.numel() + v_act.numel()) * elem

    consumer_win = 0
    for wk, wv in session.consumer_windows.values():
        if wk is not None:
            consumer_win += wk.numel() * wk.element_size()
        if wv is not None:
            consumer_win += wv.numel() * wv.element_size()

    consumer_pin = 0
    for pin_list in session.consumer_pins.values():
        for pk, pv, _ in pin_list:
            consumer_pin += pk.numel() * pk.element_size() + pv.numel() * pv.element_size()

    return {
        "donor_active_bytes": donor_active,
        "donor_prealloc_bytes": donor_prealloc,
        "consumer_window_bytes": consumer_win,
        "consumer_pin_bytes": consumer_pin,
        "total_active_bytes": donor_active + consumer_win + consumer_pin,
        "total_allocated_bytes": donor_prealloc + consumer_win + consumer_pin,
    }


def load_distilled_wrapper(ckpt_dir: Path, device: torch.device):
    """Load distilled LastKV wrapper, testing upstream load_lastkv_retrofitted first."""
    loader_note = "load_lastkv_retrofitted"
    try:
        wrapped = load_lastkv_retrofitted(str(ckpt_dir), device=device, dtype=torch.float16)
        return wrapped, loader_note
    except Exception as exc:
        loader_note = f"manual_fallback (load_lastkv_retrofitted raised {type(exc).__name__}: {exc})"
        cfg_dict = json.loads((ckpt_dir / "config.json").read_text())
        base = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.float16).to(device)
        rcfg = LastKVRetrofitConfig(
            donor_layers=tuple(int(x) for x in cfg_dict["lastkv_donor_layers"]),
            chunk_size=int(cfg_dict["lastkv_chunk_size"]),
            prev_chunk_mode=str(cfg_dict.get("lastkv_prev_chunk_mode", "sliding_1c")),
            sink_tokens=int(cfg_dict.get("lastkv_sink_tokens", 0)),
            use_dual_subspace=bool(cfg_dict.get("lastkv_use_kv_adapter", True)),
            cross_head=bool(cfg_dict.get("lastkv_use_cross_head_dual_donor", False)),
            dyn_rank=int(cfg_dict.get("lastkv_dyn_rank", 0)),
            gated_dyn=bool(cfg_dict.get("lastkv_gated_dyn", False)),
        )
        wrapped = retrofit_hf_causal_lm(base, rcfg)
        alpha_sd = load_file(str(ckpt_dir / "lastkv_alphas.safetensors"), device="cpu")
        for l_str, ad in wrapped.adapters.items():
            if f"adapter.{l_str}.m_k" in alpha_sd:
                ad.load_exported_state(alpha_sd, prefix=f"adapter.{l_str}")
        return wrapped, loader_note


@torch.no_grad()
def eval_perplexity_suite(wrapped, seqs: list[torch.Tensor], chunk_size: int, device: torch.device, mode: str) -> dict:
    """Evaluate overall and position-bucketed NLL / PPL on held-out sequences.

    mode: 'stock' (force_full_kv=True) or 'lastkv' (force_full_kv=False)
    """
    force_full = mode == "stock"
    wrapped.eval()
    seq_len = seqs[0].numel()

    total_nll = 0.0
    total_tok = 0
    buckets = {
        "chunk0_local": (0, chunk_size - 1),                  # target positions 1..C-1
        "chunk1_first_donor": (chunk_size - 1, 2 * chunk_size - 1),  # target positions C..2C-1
        "deep_2c_to_4c": (2 * chunk_size - 1, min(seq_len - 1, 4 * chunk_size - 1)),
    }
    if seq_len > 4 * chunk_size:
        buckets["deep_extrap_gt4c"] = (4 * chunk_size - 1, seq_len - 1)

    b_nll = {k: 0.0 for k in buckets}
    b_tok = {k: 0 for k in buckets}

    for x_1d in seqs:
        x = x_1d.unsqueeze(0).to(device)
        logits = wrapped(x, force_full_kv=force_full, return_logits=True)["logits"]
        shift_logits = logits[:, :-1, :].float()
        shift_labels = x[:, 1:]
        ce_tok = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        )
        total_nll += float(ce_tok.sum())
        total_tok += ce_tok.numel()
        for bname, (lo, hi) in buckets.items():
            if hi > lo:
                sl = ce_tok[lo:hi]
                b_nll[bname] += float(sl.sum())
                b_tok[bname] += sl.numel()
        del logits, shift_logits, ce_tok

    mean_nll = total_nll / max(total_tok, 1)
    out = {
        "seq_len": seq_len,
        "num_seqs": len(seqs),
        "num_tokens": total_tok,
        "mean_nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        "buckets": {},
    }
    for bname in buckets:
        if b_tok[bname] > 0:
            bn = b_nll[bname] / b_tok[bname]
            out["buckets"][bname] = {
                "tokens": b_tok[bname],
                "mean_nll": round(bn, 5),
                "ppl": round(math.exp(min(bn, 20.0)), 3),
            }
    return out


@torch.no_grad()
def greedy_generate_stock(base_model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    base_model.eval()
    out = base_model(input_ids, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    gen = [input_ids, next_tok]
    for _ in range(max_new_tokens - 1):
        out = base_model(next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen.append(next_tok)
    return torch.cat(gen, dim=1)


@torch.no_grad()
def benchmark_depth_stock(base_model, prompt_ids: torch.Tensor, decode_tokens: int) -> dict:
    """Measure Stock HF DynamicCache KV bytes, prefill latency, and timed decode tok/s."""
    base_model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    vram_before = torch.cuda.memory_allocated()

    L = prompt_ids.shape[1]
    t0 = time.perf_counter()
    # Chunked prefill (512 tok chunks) keeps logits memory bounded at 8k just like streaming inference
    past = None
    last_logits = None
    prefill_chunk = 512
    for s in range(0, L, prefill_chunk):
        sub = prompt_ids[:, s : min(s + prefill_chunk, L)]
        out = base_model(sub, past_key_values=past, use_cache=True)
        past = out.past_key_values
        last_logits = out.logits[:, -1:, :]
        del out
    torch.cuda.synchronize()
    prefill_sec = time.perf_counter() - t0

    kv_bytes_prefill = hf_cache_bytes(past)
    vram_after_prefill = torch.cuda.memory_allocated()

    t_dec0 = time.perf_counter()
    next_tok = last_logits.argmax(dim=-1)
    for _ in range(decode_tokens):
        out = base_model(next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        del out
    torch.cuda.synchronize()
    decode_sec = time.perf_counter() - t_dec0

    kv_bytes_end = hf_cache_bytes(past)
    peak_vram = torch.cuda.max_memory_allocated()

    del past, last_logits, next_tok
    torch.cuda.empty_cache()
    return {
        "prompt_len": L,
        "decode_tokens": decode_tokens,
        "total_len": L + decode_tokens,
        "kv_bytes_at_prompt": kv_bytes_prefill,
        "kv_mib_at_prompt": round(kv_bytes_prefill / (1024**2), 3),
        "kv_bytes_at_end": kv_bytes_end,
        "kv_mib_at_end": round(kv_bytes_end / (1024**2), 3),
        "vram_delta_prefill_mib": round((vram_after_prefill - vram_before) / (1024**2), 2),
        "peak_vram_gib": round(peak_vram / (1024**3), 3),
        "prefill_sec": round(prefill_sec, 4),
        "prefill_tok_s": round(L / max(prefill_sec, 1e-6), 1),
        "decode_sec": round(decode_sec, 4),
        "decode_tok_s": round(decode_tokens / max(decode_sec, 1e-6), 2),
        "decode_ms_per_tok": round(1000.0 * decode_sec / max(decode_tokens, 1), 2),
    }


@torch.no_grad()
def benchmark_depth_lastkv(wrapped, prompt_ids: torch.Tensor, decode_tokens: int) -> dict:
    """Measure LastKV incremental session KV bytes, prefill latency, and timed decode tok/s."""
    wrapped.eval()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    vram_before = torch.cuda.memory_allocated()

    L = prompt_ids.shape[1]
    t0 = time.perf_counter()
    session = wrapped.create_incremental_session(
        1, L + decode_tokens, device=prompt_ids.device, dtype=torch.float16
    )
    last_logits = wrapped.incremental_prefill_or_decode(session, prompt_ids, return_all_logits=False)
    torch.cuda.synchronize()
    prefill_sec = time.perf_counter() - t0

    kv_prefill = lastkv_session_bytes(session)
    report_prefill = wrapped.cache_memory_report(1, L, dtype=torch.float16)
    vram_after_prefill = torch.cuda.memory_allocated()

    t_dec0 = time.perf_counter()
    next_tok = last_logits.argmax(dim=-1)
    for _ in range(decode_tokens):
        last_logits = wrapped.incremental_prefill_or_decode(session, next_tok, return_all_logits=False)
        next_tok = last_logits.argmax(dim=-1)
    torch.cuda.synchronize()
    decode_sec = time.perf_counter() - t_dec0

    kv_end = lastkv_session_bytes(session)
    report_end = wrapped.cache_memory_report(1, L + decode_tokens, dtype=torch.float16)
    peak_vram = torch.cuda.max_memory_allocated()

    del session, last_logits, next_tok
    torch.cuda.empty_cache()
    return {
        "prompt_len": L,
        "decode_tokens": decode_tokens,
        "total_len": L + decode_tokens,
        "kv_active_bytes_at_prompt": kv_prefill["total_active_bytes"],
        "kv_active_mib_at_prompt": round(kv_prefill["total_active_bytes"] / (1024**2), 3),
        "kv_allocated_bytes_at_prompt": kv_prefill["total_allocated_bytes"],
        "kv_donor_active_bytes_at_prompt": kv_prefill["donor_active_bytes"],
        "kv_consumer_win_bytes_at_prompt": kv_prefill["consumer_window_bytes"],
        "kv_consumer_pin_bytes_at_prompt": kv_prefill["consumer_pin_bytes"],
        "report_lastkv_bytes_at_prompt": report_prefill["lastkv_bytes"],
        "report_compression_at_prompt": round(report_prefill["compression_ratio"], 3),
        "kv_active_bytes_at_end": kv_end["total_active_bytes"],
        "kv_active_mib_at_end": round(kv_end["total_active_bytes"] / (1024**2), 3),
        "report_compression_at_end": round(report_end["compression_ratio"], 3),
        "vram_delta_prefill_mib": round((vram_after_prefill - vram_before) / (1024**2), 2),
        "peak_vram_gib": round(peak_vram / (1024**3), 3),
        "prefill_sec": round(prefill_sec, 4),
        "prefill_tok_s": round(L / max(prefill_sec, 1e-6), 1),
        "decode_sec": round(decode_sec, 4),
        "decode_tok_s": round(decode_tokens / max(decode_sec, 1e-6), 2),
        "decode_ms_per_tok": round(1000.0 * decode_sec / max(decode_tokens, 1), 2),
    }


def main() -> None:
    device = torch.device("cuda")
    lastkv_commit = subprocess.check_output(
        ["git", "-C", "/content/LastKV", "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    print(f"=== Lab 04 Phase 3 Eval & Benchmark ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=False)

    # Load held-out WikiText-2 test split
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", token=False)
    test_text = "\n\n".join(x["text"] for x in ds_test if len(x["text"].strip()) > 0)
    test_ids = tok(test_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    print(f"Held-out wikitext-2 test tokens: {test_ids.numel():,}", flush=True)

    seqs_512 = [test_ids[i * 512 : (i + 1) * 512].clone() for i in range(PPL_SEQS)]
    seqs_1024 = [test_ids[i * 1024 : (i + 1) * 1024].clone() for i in range(PPL_SEQS)]

    # Load distilled LastKV model and separate unmodified stock donor
    distilled, loader_note = load_distilled_wrapper(CKPT_DIR, device)
    distilled.eval()
    chunk_size = distilled.retrofit_config.chunk_size
    print(f"Loaded distilled checkpoint from {CKPT_DIR} via {loader_note}", flush=True)
    print(f"Retrofit config: {distilled.retrofit_config}", flush=True)

    stock_base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, token=False).to(device)
    stock_base.eval()
    # Zero-shot wrapper wraps the true unmodified stock donor (shares weights, zero extra backbone VRAM)
    zeroshot = retrofit_hf_causal_lm(stock_base, distilled.retrofit_config)
    zeroshot.eval()

    # 1. Held-out Perplexity: Stock Full-KV vs Zero-Shot vs Distilled LastKV
    print("\n--- [1/4] Held-out WikiText-2 Test Perplexity (Stock vs Distilled vs Zero-Shot) ---", flush=True)
    ppl_stock_512 = eval_perplexity_suite(zeroshot, seqs_512, chunk_size, device, mode="stock")
    ppl_zs_512 = eval_perplexity_suite(zeroshot, seqs_512, chunk_size, device, mode="lastkv")
    ppl_dist_512 = eval_perplexity_suite(distilled, seqs_512, chunk_size, device, mode="lastkv")
    ppl_stock_1024 = eval_perplexity_suite(zeroshot, seqs_1024, chunk_size, device, mode="stock")
    ppl_zs_1024 = eval_perplexity_suite(zeroshot, seqs_1024, chunk_size, device, mode="lastkv")
    ppl_dist_1024 = eval_perplexity_suite(distilled, seqs_1024, chunk_size, device, mode="lastkv")

    print(f"  S=512  | Stock={ppl_stock_512['ppl']:.3f} | ZeroShot={ppl_zs_512['ppl']:.3f} | Distilled={ppl_dist_512['ppl']:.3f} (delta {ppl_dist_512['ppl']-ppl_stock_512['ppl']:+.3f})", flush=True)
    print(f"  S=1024 | Stock={ppl_stock_1024['ppl']:.3f} | ZeroShot={ppl_zs_1024['ppl']:.3f} | Distilled={ppl_dist_1024['ppl']:.3f} (delta {ppl_dist_1024['ppl']-ppl_stock_1024['ppl']:+.3f})", flush=True)
    for b in ppl_dist_1024["buckets"]:
        s_b = ppl_stock_1024["buckets"][b]["ppl"]
        z_b = ppl_zs_1024["buckets"][b]["ppl"]
        d_b = ppl_dist_1024["buckets"][b]["ppl"]
        print(f"    bucket {b:20s} | Stock={s_b:.3f} | ZeroShot={z_b:.3f} | Distilled={d_b:.3f} (delta {d_b-s_b:+.3f})", flush=True)

    # 2. Side-by-side sample generations on >256-token prompts (all generated tokens > 2*C = 256!)
    print("\n--- [2/4] Side-by-Side Sample Generations (prompt > 2*C = 256 tokens) ---", flush=True)
    wiki_prompt = tok.decode(test_ids[20000 : 20000 + 280], skip_special_tokens=True)

    tech_prompt = (
        "Technical Architecture Brief: Shared KV-Cache Inference on Commodity GPUs.\n"
        "In standard autoregressive transformer decoding, every attention layer computes and caches "
        "its own key (K) and value (V) tensors for every previous token in the sequence. For a 28-layer "
        "model with 8 key-value heads and head dimension 128 stored in float16 (2 bytes per element), "
        "each token consumes 28 * 2 * 8 * 128 * 2 = 114,688 bytes (112 KiB) of GPU memory. At 8,192 "
        "context tokens, a single request requires 896 MiB of KV cache, and serving 12 concurrent agent "
        "sessions would demand more than 10.5 GiB for KV caches alone before counting model weights or "
        "activations. On a 15 GiB NVIDIA Tesla T4 (Turing sm_75, 320 GB/s memory bandwidth), KV cache "
        "capacity and memory-bandwidth pressure therefore dominate multi-session serving economics.\n\n"
        "LastKV addresses this bottleneck through cross-layer KV sharing: only a single donor layer "
        "(layer 27 in a 28-layer Qwen3-0.6B model) retains a full-horizon KV cache across the entire "
        "context, while the remaining 27 consumer layers retain only a bounded local sliding window of "
        "C - 1 recent tokens plus a small number of pinned attention sink tokens (4 tokens). To bridge "
        "the representational gap between layer 27's deep semantic keys/values and each earlier layer's "
        "query space without copying the shared donor cache, each consumer layer applies a lightweight "
        "DualSubspaceAdapter consisting of per-head linear transforms M_k and M_v plus optional gated "
        "SwiGLU low-rank residuals. Because queries are projected before attention and donor outputs "
        "are projected after attention, the shared donor KV buffer stays completely immutable.\n\n"
        "Summary question: Based strictly on the brief above, explain in three concise bullet points "
        "(1) how many bytes per token standard 28-layer fp16 KV cache uses, (2) which layer acts as the "
        "full-horizon donor in Qwen3-0.6B, and (3) how DualSubspaceAdapter avoids mutating the donor cache.\n"
        "Answer:\n"
    )

    code_prompt = (
        '"""KV cache memory and throughput accounting utilities for inference benchmarks."""\n\n'
        "from dataclasses import dataclass\n\n\n"
        "@dataclass\n"
        "class ModelKVSpec:\n"
        "    num_layers: int\n"
        "    num_kv_heads: int\n"
        "    head_dim: int\n"
        "    dtype_bytes: int = 2\n\n"
        "    def bytes_per_token_per_layer(self) -> int:\n"
        "        return 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes\n\n"
        "    def full_kv_bytes(self, seq_len: int, batch_size: int = 1) -> int:\n"
        "        return batch_size * self.num_layers * seq_len * self.bytes_per_token_per_layer()\n\n\n"
        "def lastkv_active_bytes(\n"
        "    spec: ModelKVSpec,\n"
        "    seq_len: int,\n"
        "    chunk_size: int,\n"
        "    sink_tokens: int = 4,\n"
        "    num_donors: int = 1,\n"
        "    batch_size: int = 1,\n"
        ") -> int:\n"
        '    """Compute exact active KV cache bytes under LastKV sliding_1c."""\n'
        "    n_consumers = spec.num_layers - num_donors\n"
        "    consumer_window = min(seq_len, chunk_size - 1 + sink_tokens)\n"
        "    per_tok_layer = spec.bytes_per_token_per_layer()\n"
        "    return batch_size * (num_donors * seq_len + n_consumers * consumer_window) * per_tok_layer\n\n\n"
        "def compression_ratio(\n"
        "    spec: ModelKVSpec,\n"
        "    seq_len: int,\n"
        "    chunk_size: int,\n"
        "    sink_tokens: int = 4,\n"
        "    num_donors: int = 1,\n"
        ") -> float:\n"
        '    """Return the exact full-KV / LastKV memory compression ratio at seq_len."""\n'
    )

    prompts = [
        ("wikitext_continuation", wiki_prompt),
        ("technical_recall_summary", tech_prompt),
        ("python_code_completion", code_prompt),
    ]

    samples = []
    for name, text in prompts:
        inp = tok(text, return_tensors="pt").input_ids.to(device)
        p_len = inp.shape[1]
        stock_out = greedy_generate_stock(stock_base, inp, GEN_TOKENS)
        zs_out, _ = zeroshot.prefill_and_generate(inp, max_new_tokens=GEN_TOKENS)
        dist_out, mem_rep = distilled.prefill_and_generate(inp, max_new_tokens=GEN_TOKENS)

        s_txt = tok.decode(stock_out[0, p_len:], skip_special_tokens=True)
        z_txt = tok.decode(zs_out[0, p_len:], skip_special_tokens=True)
        d_txt = tok.decode(dist_out[0, p_len:], skip_special_tokens=True)

        samples.append({
            "name": name,
            "prompt_tokens": p_len,
            "gen_tokens": GEN_TOKENS,
            "kv_compression_at_end": round(mem_rep["compression_ratio"], 3),
            "prompt_tail": text[-240:],
            "stock_output": s_txt,
            "zeroshot_output": z_txt,
            "distilled_output": d_txt,
        })
        print(f"\n  [Sample: {name} | prompt_tok={p_len} > 2C={2*chunk_size}]", flush=True)
        print(f"    STOCK    : {s_txt[:180]!r}", flush=True)
        print(f"    ZEROSHOT : {z_txt[:180]!r}", flush=True)
        print(f"    DISTILLED: {d_txt[:180]!r}", flush=True)

    del zeroshot
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Warmup before depth KV + decode benchmark
    print("\n--- [3/4] Warmup & Depth Benchmark (1024 / 4096 / 8192 tokens) ---", flush=True)
    warm_ids = test_ids[:256].unsqueeze(0).to(device)
    _ = benchmark_depth_stock(stock_base, warm_ids, 8)
    _ = benchmark_depth_lastkv(distilled, warm_ids, 8)

    depth_results = []
    for depth in (1024, 4096, 8192):
        p_ids = test_ids[:depth].unsqueeze(0).to(device)
        r_stock = benchmark_depth_stock(stock_base, p_ids, DECODE_TOKENS)
        r_lastkv = benchmark_depth_lastkv(distilled, p_ids, DECODE_TOKENS)

        comp_prompt = r_stock["kv_bytes_at_prompt"] / max(r_lastkv["kv_active_bytes_at_prompt"], 1)
        comp_end = r_stock["kv_bytes_at_end"] / max(r_lastkv["kv_active_bytes_at_end"], 1)
        speed_ratio = r_lastkv["decode_tok_s"] / max(r_stock["decode_tok_s"], 1e-6)

        row = {
            "depth": depth,
            "stock": r_stock,
            "lastkv": r_lastkv,
            "measured_kv_compression_at_prompt": round(comp_prompt, 3),
            "measured_kv_compression_at_end": round(comp_end, 3),
            "decode_speed_ratio_lastkv_vs_stock": round(speed_ratio, 3),
        }
        depth_results.append(row)
        print(
            f"  L={depth:4d} | KV: {r_stock['kv_mib_at_prompt']:6.2f} -> {r_lastkv['kv_active_mib_at_prompt']:5.2f} MiB "
            f"({comp_prompt:5.2f}x at L, {comp_end:5.2f}x at L+{DECODE_TOKENS}) | "
            f"Decode: stock {r_stock['decode_tok_s']:5.2f} vs lastkv {r_lastkv['decode_tok_s']:5.2f} tok/s ({speed_ratio:.2f}x) | "
            f"Peak VRAM: stock {r_stock['peak_vram_gib']:.2f} vs lastkv {r_lastkv['peak_vram_gib']:.2f} GiB",
            flush=True,
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "lastkv_commit": lastkv_commit,
        "model_id": MODEL_ID,
        "checkpoint_dir": str(CKPT_DIR),
        "loader_note": loader_note,
        "asymptotic_kv_compression": round(distilled.num_layers / len(distilled.donor_layers), 2),
        "perplexity": {
            "s512": {
                "stock": ppl_stock_512,
                "zeroshot": ppl_zs_512,
                "distilled": ppl_dist_512,
            },
            "s1024": {
                "stock": ppl_stock_1024,
                "zeroshot": ppl_zs_1024,
                "distilled": ppl_dist_1024,
            },
        },
        "samples": samples,
        "depth_benchmark": depth_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n--- [4/4] Saved complete Phase 3 benchmark JSON to {OUT_JSON} ---", flush=True)


if __name__ == "__main__":
    main()

"""Empirical LastKV feasibility & Triton kernel compatibility probe on Colab T4 (sm_75).

Runs every core LastKV Triton operator, paged QSA kernel, multi-zone training
attention path, an end-to-end small-donor HF retrofit (Qwen/Qwen3-0.6B), and a
synthetic Qwen3.5-architecture CUDA forward/backward/generate test directly on
the Tesla T4 GPU in both float16 and bfloat16.

Records exact pass/fail outcomes and verbatim exception/compiler errors to JSON.

Run via:
    colab --auth=adc exec -s train --timeout 300 -f labs/lab04-lastkv/probe_lastkv_t4.py
"""

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/content/LastKV")

import torch
import triton

OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/lab04_probe_results.json"))


def run_case(name: str, fn) -> dict:
    t0 = time.time()
    try:
        torch.cuda.synchronize()
        info = fn()
        torch.cuda.synchronize()
        dt = round((time.time() - t0) * 1000, 2)
        print(f"  [PASS] {name} ({dt} ms): {info}")
        return {"name": name, "status": "PASS", "ms": dt, "detail": str(info)}
    except Exception as exc:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        dt = round((time.time() - t0) * 1000, 2)
        tb = traceback.format_exc()
        err_line = f"{type(exc).__name__}: {exc}"
        print(f"  [FAIL] {name} ({dt} ms): {err_line[:400]}")
        return {
            "name": name,
            "status": "FAIL",
            "ms": dt,
            "error_type": type(exc).__name__,
            "error": str(exc)[:1500],
            "traceback_tail": "\n".join(tb.splitlines()[-12:]),
        }


def probe_triton_ops() -> list[dict]:
    results = []
    device = "cuda"

    from lastkv.ops.lse_merge import merge_lse_2way, merge_lse_3way
    from lastkv.ops.sliding_1c_kernels import (
        merge_lse_2way_tiled_diff,
        sliding_1c_fullseq_attn,
        sliding_2zone_attn_v2,
    )
    from lastkv.ops.multi_zone_attn import sliding_2zone_attn
    from lastkv.ops.elementwise import (
        fused_centered_rmsnorm,
        fused_rmsnorm,
        fused_sigmoid_mul,
        fused_silu_mul,
        quant_fp8_per_tensor_triton,
    )
    from lastkv.ops.rope_gain import triton_regain_k_rope_bhsd
    from lastkv.ops.l2_persistent_lastkv import (
        get_max_persisting_l2_bytes,
        l2_persistent_shared_kv_decode,
    )
    from lastkv.ops.paged.qwen4_qsa_triton import (
        qsa_lastkv_multimode_paged_attention,
        qsa_lastkv_xhdual_multimode_paged_attention,
    )

    print("\n=== A. Core Triton Ops & Multi-Zone Attention (fp16 & bf16 on sm_75) ===")
    for dt_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        B, H, S, D = 1, 8, 128, 128

        def _lse2(dt=dt):
            o1 = torch.randn(B, H, S, D, device=device, dtype=dt)
            o2 = torch.randn(B, H, S, D, device=device, dtype=dt)
            l1 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            l2 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            out, _ = merge_lse_2way(o1, l1, o2, l2, use_triton=True)
            return f"out={tuple(out.shape)} {out.dtype} finite={torch.isfinite(out).all().item()}"

        results.append(run_case(f"lse_merge.merge_lse_2way[{dt_name}]", _lse2))

        def _lse3(dt=dt):
            o1 = torch.randn(B, H, S, D, device=device, dtype=dt)
            o2 = torch.randn(B, H, S, D, device=device, dtype=dt)
            o3 = torch.randn(B, H, S, D, device=device, dtype=dt)
            l1 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            l2 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            l3 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            out, _ = merge_lse_3way(o1, l1, o2, l2, o3, l3, use_triton=True)
            return f"out={tuple(out.shape)} {out.dtype} finite={torch.isfinite(out).all().item()}"

        results.append(run_case(f"lse_merge.merge_lse_3way[{dt_name}]", _lse3))

        def _lse_tiled_diff(dt=dt):
            o1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            o2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            l1 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            l2 = torch.randn(B, H, S, device=device, dtype=torch.float32)
            out, _ = merge_lse_2way_tiled_diff(o1, l1, o2, l2)
            out.sum().backward()
            return f"fwd+bwd ok, grad_finite={torch.isfinite(o1.grad).all().item()}"

        results.append(run_case(f"sliding_1c.merge_lse_2way_tiled_diff[{dt_name}]", _lse_tiled_diff))

        def _elem(dt=dt):
            x = torch.randn(256, 1024, device=device, dtype=dt)
            w = torch.randn(1024, device=device, dtype=dt)
            y1 = fused_centered_rmsnorm(x, w)
            y2 = fused_rmsnorm(x, w)
            y3 = fused_silu_mul(x, x)
            y4 = fused_sigmoid_mul(x, x)
            return f"all 4 elementwise Triton ops finite={all(torch.isfinite(t).all().item() for t in (y1,y2,y3,y4))}"

        results.append(run_case(f"elementwise.rmsnorm_silu_sigmoid[{dt_name}]", _elem))

        def _fp8(dt=dt):
            w = torch.randn(256, 256, device=device, dtype=dt)
            q, sc = quant_fp8_per_tensor_triton(w)
            return f"q={q.dtype} scale={sc.item():.6f}"

        results.append(run_case(f"elementwise.quant_fp8_per_tensor_triton[{dt_name}]", _fp8))

        def _rope(dt=dt):
            k = torch.randn(B, H, S, D, device=device, dtype=dt)
            cos = torch.randn(S, D // 2, device=device, dtype=dt)
            sin = torch.randn(S, D // 2, device=device, dtype=dt)
            gain = torch.ones(D, device=device, dtype=dt)
            out = triton_regain_k_rope_bhsd(k, cos, sin, gain)
            return f"out={tuple(out.shape)} {out.dtype} finite={torch.isfinite(out).all().item()}"

        results.append(run_case(f"rope_gain.triton_regain_k_rope_bhsd[{dt_name}]", _rope))

        def _s2z(dt=dt):
            q = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            k1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            v1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            k2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            v2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            out = sliding_2zone_attn(q, k1, v1, k2, v2, window_size=64)
            out.sum().backward()
            return f"fwd+bwd ok, out={tuple(out.shape)} grad_finite={torch.isfinite(q.grad).all().item()}"

        results.append(run_case(f"multi_zone_attn.sliding_2zone_attn[{dt_name}]", _s2z))

        def _s2z_v2(dt=dt):
            q = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            k1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            v1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            k2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            v2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            out = sliding_2zone_attn_v2(q, k1, v1, k2, v2, window_size=64)
            out.sum().backward()
            return f"fwd+bwd ok, out={tuple(out.shape)} grad_finite={torch.isfinite(q.grad).all().item()}"

        results.append(run_case(f"sliding_1c.sliding_2zone_attn_v2[{dt_name}]", _s2z_v2))

        def _s1c_full(dt=dt):
            q = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            k1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            v1 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            k2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            v2 = torch.randn(B, S, H, D, device=device, dtype=dt, requires_grad=True)
            out = sliding_1c_fullseq_attn(q, k1, v1, k2, v2, window_size=64)
            out.sum().backward()
            return f"fwd+bwd ok, out={tuple(out.shape)} grad_finite={torch.isfinite(q.grad).all().item()}"

        results.append(run_case(f"sliding_1c.sliding_1c_fullseq_attn[{dt_name}]", _s1c_full))

        def _l2_decode(dt=dt):
            l2_max = get_max_persisting_l2_bytes(0)
            q = torch.randn(1, 16, 1, 128, device=device, dtype=dt)
            ks = torch.randn(1, 2, 512, 128, device=device, dtype=dt)
            vs = torch.randn(1, 2, 512, 128, device=device, dtype=dt)
            out, lse = l2_persistent_shared_kv_decode(q, ks, vs, num_splits=4)
            return f"l2_persist_max={l2_max} B, out={tuple(out.shape)} finite={torch.isfinite(out).all().item()}"

        results.append(run_case(f"l2_persistent.l2_persistent_shared_kv_decode[{dt_name}]", _l2_decode))

    print("\n=== B. Paged QSA Triton Kernels (lastkv.ops.paged.qwen4_qsa_triton) ===")
    for dt_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        def _qsa_basic(dt=dt):
            n_tok, num_heads, num_kv_heads, head_dim = 4, 16, 2, 256
            num_blocks, block_size, sel_w = 8, 16, 64
            q = torch.randn(n_tok, num_heads, head_dim, device=device, dtype=dt)
            own_k = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            own_v = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            don_k = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            don_v = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            indices = torch.arange(sel_w, device=device, dtype=torch.int32).unsqueeze(0).expand(n_tok, -1).contiguous()
            bt = torch.arange(num_blocks, device=device, dtype=torch.int32).unsqueeze(0).contiguous()
            tok2req = torch.zeros(n_tok, device=device, dtype=torch.int32)
            lpos = torch.tensor([64, 65, 66, 67], device=device, dtype=torch.int32)
            seqlens = torch.tensor([68], device=device, dtype=torch.int32)
            qsl = torch.tensor([0, n_tok], device=device, dtype=torch.int32)
            ak = torch.ones(num_heads, device=device, dtype=torch.float32)
            av = torch.ones(num_heads, device=device, dtype=torch.float32)
            out = torch.empty_like(q)
            ogate = torch.ones_like(q)
            res = qsa_lastkv_multimode_paged_attention(
                q, own_k, own_v, don_k, don_v, indices, bt, bt,
                tok2req, lpos, seqlens, qsl, ak, av,
                lastkv_chunk_size=32, use_prefill_config=False, out=out,
                output_gate=ogate, sink_tokens=4, prev_chunk_mode="sliding_1c",
            )
            return f"out={tuple(res.shape)} {res.dtype} finite={torch.isfinite(res).all().item()}"

        results.append(run_case(f"paged.qsa_lastkv_multimode_paged_attention[{dt_name}]", _qsa_basic))

        def _qsa_xhdual(dt=dt):
            n_tok, num_heads, num_kv_heads, head_dim = 4, 16, 2, 256
            rope_d = 64
            nope_d = head_dim - rope_d
            num_blocks, block_size, sel_w = 8, 16, 64
            q = torch.randn(n_tok, num_heads, head_dim, device=device, dtype=dt)
            own_k = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            own_v = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            hi_k = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            hi_v = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dt)
            indices = torch.arange(sel_w, device=device, dtype=torch.int32).unsqueeze(0).expand(n_tok, -1).contiguous()
            bt = torch.arange(num_blocks, device=device, dtype=torch.int32).unsqueeze(0).contiguous()
            tok2req = torch.zeros(n_tok, device=device, dtype=torch.int32)
            lpos = torch.tensor([64, 65, 66, 67], device=device, dtype=torch.int32)
            seqlens = torch.tensor([68], device=device, dtype=torch.int32)
            qsl = torch.tensor([0, n_tok], device=device, dtype=torch.int32)
            ak = torch.ones(num_heads, device=device, dtype=torch.float32)
            av = torch.ones(num_heads, device=device, dtype=torch.float32)
            out = torch.empty_like(q)
            ogate = torch.ones_like(q)
            # Shapes expected by _pack_xhdual_1kv_weights:
            # mk_rope_a/b: (2, 2, rope_d//2) or (2, 2) -> half_r = shape[-1]
            # mk_nope: (2*nope_d, 2*nope_d)
            # mv: (2*head_dim, 2*head_dim)
            mk_ra = torch.randn(2, 2, rope_d // 2, device=device, dtype=dt)
            mk_rb = torch.randn(2, 2, rope_d // 2, device=device, dtype=dt)
            mk_np = torch.randn(2 * nope_d, 2 * nope_d, device=device, dtype=dt)
            mv = torch.randn(2 * head_dim, 2 * head_dim, device=device, dtype=dt)
            res = qsa_lastkv_xhdual_multimode_paged_attention(
                q, own_k, own_v, hi_k, hi_v, indices, bt, bt,
                tok2req, lpos, seqlens, qsl, ak, av,
                lastkv_chunk_size=32, use_prefill_config=False, out=out,
                mk_rope_a_hi=mk_ra, mk_rope_b_hi=mk_rb, mk_nope_hi=mk_np, mv_hi=mv,
                output_gate=ogate, sink_tokens=4, prev_chunk_mode="sliding_1c",
            )
            return f"out={tuple(res.shape)} {res.dtype} finite={torch.isfinite(res).all().item()}"

        results.append(run_case(f"paged.qsa_lastkv_xhdual_multimode_paged_attention[{dt_name}]", _qsa_xhdual))

    return results


def probe_hf_retrofit_small_donor() -> list[dict]:
    print("\n=== C. Real Small-Donor HF Retrofit on T4 (Qwen/Qwen3-0.6B, 28L -> 1L) ===")
    results = []
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lastkv.models.hf_retrofit import LastKVRetrofitConfig, retrofit_hf_causal_lm

    model_id = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id, token=False)

    for dt_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        def _retrofit_and_gen(dt=dt, dt_name=dt_name):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, token=False).to("cuda")
            cfg = LastKVRetrofitConfig(chunk_size=64, sink_tokens=4, donor_layers=(27,))
            retro = retrofit_hf_causal_lm(base, cfg)
            prompt = ("KV cache compression shares the last layer's keys and values across earlier layers. " * 20)
            input_ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
            prompt_len = input_ids.shape[1]

            t_gen = time.time()
            with torch.no_grad():
                gen_res = retro.prefill_and_generate(input_ids, max_new_tokens=16)
            out_ids = gen_res[0] if isinstance(gen_res, tuple) else gen_res
            gen_sec = time.time() - t_gen
            gen_text = tok.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

            # Test 1 training backward step on adapter params (exercises multi-chunk forward+backward!)
            trainable = [p for n, p in retro.named_parameters() if "adapter" in n or "alpha" in n or "lastkv" in n]
            for p in retro.parameters():
                p.requires_grad_(False)
            for p in trainable:
                p.requires_grad_(True)
            bwd_note = f"trainable_tensors={len(trainable)}"
            if trainable:
                short_ids = input_ids[:, :140]  # > 2 chunks (chunk_size=64)
                out = retro(short_ids, labels=short_ids)
                loss = out.loss if hasattr(out, "loss") else out[0]
                loss.backward()
                bwd_ok = any(p.grad is not None and torch.isfinite(p.grad).all().item() for p in trainable)
                bwd_note += f", loss={float(loss.detach()):.4f}, bwd_ok={bwd_ok}"
            del retro, base
            torch.cuda.empty_cache()
            return (
                f"prompt_len={prompt_len}, gen_toks={out_ids.shape[1]-prompt_len} in {gen_sec:.2f}s, "
                f"peak_vram={peak_gb:.2f}GiB, {bwd_note}, sample={gen_text[:50]!r}"
            )

        results.append(run_case(f"hf_retrofit.Qwen3-0.6B[{dt_name}]", _retrofit_and_gen))

    return results


def probe_qwen35_cuda() -> list[dict]:
    print("\n=== D. Synthetic Qwen3.5 Hybrid Architecture (GDN + Full Attn) on T4 CUDA ===")
    results = []
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from lastkv.models.qwen3_5 import LastKVQwen3_5Config, retrofit_qwen3_5

    for dt_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        for use_fla in (True, False):
            def _q35_run(dt=dt, use_fla=use_fla):
                torch.cuda.empty_cache()
                tcfg = Qwen3_5TextConfig(
                    vocab_size=256,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=8,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=64,
                    linear_num_key_heads=2,
                    linear_num_value_heads=4,
                    linear_key_head_dim=32,
                    linear_value_head_dim=32,
                    linear_conv_kernel_dim=4,
                    layer_types=[
                        "linear_attention", "linear_attention", "linear_attention", "full_attention",
                        "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    ],
                )
                base = Qwen3_5ForCausalLM(tcfg).to(device="cuda", dtype=dt)
                rcfg = LastKVQwen3_5Config(
                    donor_layers=(7,),
                    chunk_size=32,
                    sink_tokens=4,
                    use_fla_gdn=use_fla,
                )
                m = retrofit_qwen3_5(base, rcfg)
                ids = torch.randint(0, 256, (1, 96), device="cuda")  # 3 chunks -> exercises donor sharing!
                # Inference prefill + generate
                with torch.no_grad():
                    gen = m.prefill_and_generate(ids, max_new_tokens=8)
                # Training forward + backward
                out = m(ids, labels=ids)
                loss = out.loss
                loss.backward()
                del m, base
                torch.cuda.empty_cache()
                return f"gen_len={gen.shape[1]}, train_loss={float(loss.detach()):.4f}, fwd+bwd+gen PASS"

            results.append(run_case(f"qwen3_5_cuda[dt={dt_name},fla={use_fla}]", _q35_run))

    return results


def main() -> None:
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "bf16_native_no_emul": torch.cuda.is_bf16_supported(including_emulation=False),
        "lastkv_commit": subprocess.check_output(
            ["git", "-C", "/content/LastKV", "rev-parse", "--short", "HEAD"], text=True
        ).strip(),
    }
    print("=== META ===")
    print(json.dumps(meta, indent=2))

    all_results = []
    all_results.extend(probe_triton_ops())
    all_results.extend(probe_hf_retrofit_small_donor())
    all_results.extend(probe_qwen35_cuda())

    payload = {"meta": meta, "results": all_results}
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(all_results)} probe results to {OUT_JSON}")


if __name__ == "__main__":
    main()

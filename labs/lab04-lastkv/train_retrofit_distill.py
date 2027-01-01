"""Bounded Same-Weight Full-KV -> 1-KV adapter distillation for Qwen/Qwen3-0.6B on Colab T4.

Freezes the fp16 Qwen3-0.6B backbone and trains only the retrofitted LastKV
DualSubspaceAdapter parameters (per-KV-head M_k/M_v + gated SwiGLU dynamic
query/output adapters, kept in fp32) using upstream DeepChunkKLDistillLoss
(position-weighted forward KL + CE emphasizing deep chunks pos >= 2*C).

Run via (for >2 min runs, launch detached so Colab exec RPC timeouts do not kill the job):
    colab --auth=adc exec -s train --timeout 60 -f labs/lab04-lastkv/train_retrofit_distill.py

Optional env vars (--env KEY=VALUE):
    MODEL_ID          HF model id (default: Qwen/Qwen3-0.6B)
    CHUNK_SIZE        LastKV local window / chunk size C (default: 128)
    SINK_TOKENS       Pinned sink tokens per consumer layer (default: 4)
    DONOR_LAYER       Shared donor layer index (default: 27)
    DYN_RANK          Gated SwiGLU dynamic adapter rank (default: 32)
    SEQ_LEN           Training sequence length, >= 3*C (default: 512)
    BATCH_SIZE        Micro-batch size (default: 2)
    GRAD_ACCUM        Gradient accumulation steps (default: 2)
    MAX_STEPS         Total optimizer steps (default: 300)
    LEARNING_RATE     Peak AdamW learning rate (default: 3e-3)
    MIN_LR            Cosine decay minimum LR (default: 1e-4)
    WARMUP_STEPS      Linear warmup steps (default: 15)
    EVAL_EVERY        Validation eval cadence in steps (default: 50)
    SEED              Random seed (default: 42)
    UNFREEZE_ATTN     Set to 1 to also unfreeze backbone self_attn projections (freeze_backbone_mlp=True)
                      with a separate frozen stock fp16 teacher and 8-bit AdamW (default: 0)
    ATTN_LR           Peak LR for unfrozen backbone self_attn projections (default: 2e-4)
    INIT_CKPT         Optional checkpoint dir to warm-start adapters from (default: empty)
    OUT_DIR           Exported LastKV checkpoint dir (default: /content/lab04_distilled_ckpt)
    RESULT_JSON       JSON metrics summary path (default: /content/lab04_distill_results.json)
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/content/LastKV")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from lastkv.models.hf_retrofit import LastKVRetrofitConfig, retrofit_hf_causal_lm
from lastkv.train import DeepChunkKLDistillLoss
from safetensors.torch import load_file


MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-0.6B")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "128"))
SINK_TOKENS = int(os.environ.get("SINK_TOKENS", "4"))
DONOR_LAYER = int(os.environ.get("DONOR_LAYER", "27"))
DYN_RANK = int(os.environ.get("DYN_RANK", "32"))
SEQ_LEN = int(os.environ.get("SEQ_LEN", "512"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "300"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "3e-3"))
MIN_LR = float(os.environ.get("MIN_LR", "1e-4"))
WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", "15"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "50"))
SEED = int(os.environ.get("SEED", "42"))
UNFREEZE_ATTN = os.environ.get("UNFREEZE_ATTN", "0") == "1"
ATTN_LR = float(os.environ.get("ATTN_LR", "2e-4"))
INIT_CKPT = os.environ.get("INIT_CKPT", "").strip()
OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/lab04_distilled_ckpt"))
RESULT_JSON = Path(os.environ.get("RESULT_JSON", "/content/lab04_distill_results.json"))


def build_chunks(tokenizer, split: str, seq_len: int, max_chars: int | None = None) -> list[torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split, token=False)
    text = "\n\n".join(x["text"] for x in ds if len(x["text"].strip()) > 0)
    if max_chars is not None:
        text = text[:max_chars]
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_seq = ids.numel() // seq_len
    return [ids[i * seq_len : (i + 1) * seq_len].clone() for i in range(n_seq)]


def lr_for_step(step: int, peak_lr: float = LEARNING_RATE, min_lr: float = MIN_LR) -> float:
    if step <= WARMUP_STEPS:
        return peak_lr * (step / max(WARMUP_STEPS, 1))
    progress = (step - WARMUP_STEPS) / max(MAX_STEPS - WARMUP_STEPS, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return min_lr + (peak_lr - min_lr) * cosine


@torch.no_grad()
def eval_validation(
    wrapped, val_chunks: list[torch.Tensor], kl_fn, device: torch.device, teacher_model=None
) -> dict:
    wrapped.eval()
    tot_kl = 0.0
    tot_ce = 0.0
    tot_loss = 0.0
    stock_nll = 0.0
    lastkv_nll = 0.0
    deep_stock_nll = 0.0
    deep_lastkv_nll = 0.0
    n_tok = 0
    n_deep = 0

    for x_1d in val_chunks:
        x = x_1d.unsqueeze(0).to(device)
        if teacher_model is not None:
            t_logits = teacher_model(x).logits
        else:
            t_logits = wrapped(x, force_full_kv=True, return_logits=True)["logits"]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=UNFREEZE_ATTN):
            s_logits = wrapped(x, force_full_kv=False, return_logits=True)["logits"]
        d = kl_fn(s_logits[:, :-1], t_logits[:, :-1], labels=x[:, 1:])
        tot_loss += float(d["loss"])
        tot_kl += float(d["kl_loss"])
        tot_ce += float(d["ce_loss"])

        y = x[:, 1:].reshape(-1)
        t_ce_tok = torch.nn.functional.cross_entropy(
            t_logits[:, :-1].float().reshape(-1, t_logits.size(-1)), y, reduction="none"
        )
        s_ce_tok = torch.nn.functional.cross_entropy(
            s_logits[:, :-1].float().reshape(-1, s_logits.size(-1)), y, reduction="none"
        )
        stock_nll += float(t_ce_tok.sum())
        lastkv_nll += float(s_ce_tok.sum())
        n_tok += y.numel()

        deep_start = 2 * CHUNK_SIZE - 1  # target positions >= 2*C correspond to shifted index >= 2*C - 1
        deep_stock_nll += float(t_ce_tok[deep_start:].sum())
        deep_lastkv_nll += float(s_ce_tok[deep_start:].sum())
        n_deep += t_ce_tok[deep_start:].numel()

        del t_logits, s_logits, d, t_ce_tok, s_ce_tok

    n = max(len(val_chunks), 1)
    wrapped.train()
    return {
        "val_loss": round(tot_loss / n, 4),
        "val_kl": round(tot_kl / n, 4),
        "val_ce": round(tot_ce / n, 4),
        "val_stock_ppl": round(math.exp(min(stock_nll / n_tok, 20.0)), 3),
        "val_lastkv_ppl": round(math.exp(min(lastkv_nll / n_tok, 20.0)), 3),
        "val_deep_stock_ppl": round(math.exp(min(deep_stock_nll / n_deep, 20.0)), 3),
        "val_deep_lastkv_ppl": round(math.exp(min(deep_lastkv_nll / n_deep, 20.0)), 3),
    }


def main() -> None:
    t_start = time.time()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda")
    lastkv_commit = subprocess.check_output(
        ["git", "-C", "/content/LastKV", "rev-parse", "--short", "HEAD"], text=True
    ).strip()

    print(
        f"=== Lab 04 Phase 3 Distillation Start ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}) ===",
        flush=True,
    )
    print(
        f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, lastkv={lastkv_commit}, "
        f"unfreeze_attn={UNFREEZE_ATTN}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, token=False).to(device)
    teacher_model = None
    if UNFREEZE_ATTN:
        teacher_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, token=False).to(device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    rcfg = LastKVRetrofitConfig(
        donor_layers=(DONOR_LAYER,),
        chunk_size=CHUNK_SIZE,
        sink_tokens=SINK_TOKENS,
        prev_chunk_mode="sliding_1c",
        use_dual_subspace=True,
        cross_head=False,
        dyn_rank=DYN_RANK,
        gated_dyn=True,
        execution_mode="auto",
        freeze_backbone_mlp=UNFREEZE_ATTN,
    )
    wrapped = retrofit_hf_causal_lm(base, rcfg)

    if INIT_CKPT:
        alpha_file = Path(INIT_CKPT) / "lastkv_alphas.safetensors"
        if alpha_file.is_file():
            alpha_sd = load_file(str(alpha_file), device="cpu")
            for l_str, ad in wrapped.adapters.items():
                if f"adapter.{l_str}.m_k" in alpha_sd:
                    ad.load_exported_state(alpha_sd, prefix=f"adapter.{l_str}")
            print(f"Warm-started adapters from {alpha_file}", flush=True)

    for p in wrapped.base_model.parameters():
        p.requires_grad_(False)

    adapter_params = [p for p in wrapped.adapters.parameters() if p.requires_grad]
    attn_params = []
    if UNFREEZE_ATTN:
        for layer in wrapped.backbone.layers:
            layer.self_attn.to(torch.float32)
            for p in layer.self_attn.parameters():
                p.requires_grad_(True)
                attn_params.append(p)

    trainable = adapter_params + attn_params
    n_base = sum(p.numel() for p in wrapped.base_model.parameters())
    n_adapter = sum(p.numel() for p in adapter_params)
    n_attn = sum(p.numel() for p in attn_params)
    n_train = n_adapter + n_attn
    print(
        f"Model={MODEL_ID} ({n_base:,} base params), "
        f"Trainable={n_train:,} fp32 params (adapters={n_adapter:,}, self_attn={n_attn:,}; "
        f"{100.0*n_train/n_base:.2f}%)",
        flush=True,
    )
    print(
        f"Config: donor=({DONOR_LAYER},) C={CHUNK_SIZE} sink={SINK_TOKENS} dyn_rank={DYN_RANK} "
        f"S={SEQ_LEN} B={BATCH_SIZE} GA={GRAD_ACCUM} steps={MAX_STEPS} "
        f"adapter_lr={LEARNING_RATE}->{MIN_LR} attn_lr={ATTN_LR if UNFREEZE_ATTN else 0.0}",
        flush=True,
    )

    train_chunks = build_chunks(tok, "train", SEQ_LEN)
    val_chunks = build_chunks(tok, "validation", SEQ_LEN)[:12]
    rng = random.Random(SEED)
    rng.shuffle(train_chunks)
    needed = MAX_STEPS * BATCH_SIZE * GRAD_ACCUM
    print(
        f"Dataset wikitext-2-raw-v1: train_seqs={len(train_chunks)} (using {needed} seqs = {needed*SEQ_LEN:,} tok), "
        f"val_seqs={len(val_chunks)} ({len(val_chunks)*SEQ_LEN:,} tok)",
        flush=True,
    )

    kl_fn = DeepChunkKLDistillLoss(
        temperature=1.0,
        kl_weight=1.0,
        ce_weight=0.25,
        chunk_size=CHUNK_SIZE,
        deep_chunk_weight=4.0,
    )
    if UNFREEZE_ATTN:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(
            [
                {"params": adapter_params, "lr": LEARNING_RATE},
                {"params": attn_params, "lr": ATTN_LR},
            ],
            weight_decay=0.01,
        )
        scaler = torch.amp.GradScaler("cuda")
    else:
        opt = torch.optim.AdamW(adapter_params, lr=LEARNING_RATE, weight_decay=0.01)
        scaler = None

    val_history = []
    step_history = []

    torch.cuda.reset_peak_memory_stats()
    v0 = eval_validation(wrapped, val_chunks, kl_fn, device, teacher_model=teacher_model)
    v0["step"] = 0
    val_history.append(v0)
    print(
        f"[VAL step   0] kl={v0['val_kl']:.4f} ce={v0['val_ce']:.4f} "
        f"ppl={v0['val_lastkv_ppl']:.3f} (stock {v0['val_stock_ppl']:.3f}) | "
        f"deep_ppl={v0['val_deep_lastkv_ppl']:.3f} (stock {v0['val_deep_stock_ppl']:.3f})",
        flush=True,
    )

    t_train_start = time.time()
    best_val_kl = v0["val_kl"]
    best_step = 0
    best_adapter_sd = {k: v.detach().cpu().clone() for k, v in wrapped.adapters.state_dict().items()}
    best_attn_sd = (
        {
            f"L{i}.{k}": v.detach().to(torch.float16).cpu().clone()
            for i, layer in enumerate(wrapped.backbone.layers)
            for k, v in layer.self_attn.state_dict().items()
        }
        if UNFREEZE_ATTN
        else None
    )

    cursor = 0
    wrapped.train()
    for step in range(1, MAX_STEPS + 1):
        ts = time.time()
        lr = lr_for_step(step, LEARNING_RATE, MIN_LR)
        opt.param_groups[0]["lr"] = lr
        if UNFREEZE_ATTN:
            opt.param_groups[1]["lr"] = lr_for_step(step, ATTN_LR, ATTN_LR * 0.05)

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        tot_kl = 0.0
        tot_ce = 0.0

        for _ in range(GRAD_ACCUM):
            batch_list = []
            for _ in range(BATCH_SIZE):
                batch_list.append(train_chunks[cursor % len(train_chunks)])
                cursor += 1
            x = torch.stack(batch_list, dim=0).to(device)
            with torch.no_grad():
                if teacher_model is not None:
                    t_logits = teacher_model(x).logits
                else:
                    t_logits = wrapped(x, force_full_kv=True, return_logits=True)["logits"]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=UNFREEZE_ATTN):
                s_logits = wrapped(x, force_full_kv=False, return_logits=True)["logits"]
                d = kl_fn(s_logits[:, :-1], t_logits[:, :-1], labels=x[:, 1:])
                loss_micro = d["loss"] / GRAD_ACCUM
            if scaler is not None:
                scaler.scale(loss_micro).backward()
            else:
                loss_micro.backward()
            tot_loss += float(d["loss"].detach()) / GRAD_ACCUM
            tot_kl += float(d["kl_loss"].detach()) / GRAD_ACCUM
            tot_ce += float(d["ce_loss"].detach()) / GRAD_ACCUM
            del t_logits, s_logits, d, loss_micro

        if scaler is not None:
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            scaler.step(opt)
            scaler.update()
        else:
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            opt.step()
        torch.cuda.synchronize()
        step_sec = time.time() - ts

        if step in (1, 5, 10, 25) or step % 25 == 0 or step == MAX_STEPS:
            rec = {
                "step": step,
                "lr": round(lr, 6),
                "loss": round(tot_loss, 4),
                "kl": round(tot_kl, 4),
                "ce": round(tot_ce, 4),
                "grad_norm": round(gnorm, 2),
                "step_sec": round(step_sec, 2),
            }
            step_history.append(rec)
            print(
                f"[TRN step {step:3d}/{MAX_STEPS}] lr={lr:.5f} loss={tot_loss:.4f} kl={tot_kl:.4f} "
                f"ce={tot_ce:.4f} gnorm={gnorm:.1f} ({step_sec:.2f}s)",
                flush=True,
            )

        if step % EVAL_EVERY == 0 or step == MAX_STEPS:
            vr = eval_validation(wrapped, val_chunks, kl_fn, device, teacher_model=teacher_model)
            vr["step"] = step
            val_history.append(vr)
            print(
                f"[VAL step {step:3d}] kl={vr['val_kl']:.4f} ce={vr['val_ce']:.4f} "
                f"ppl={vr['val_lastkv_ppl']:.3f} (stock {vr['val_stock_ppl']:.3f}) | "
                f"deep_ppl={vr['val_deep_lastkv_ppl']:.3f} (stock {vr['val_deep_stock_ppl']:.3f})",
                flush=True,
            )
            if vr["val_kl"] < best_val_kl:
                best_val_kl = vr["val_kl"]
                best_step = step
                best_adapter_sd = {k: v.detach().cpu().clone() for k, v in wrapped.adapters.state_dict().items()}
                if UNFREEZE_ATTN:
                    best_attn_sd = {
                        f"L{i}.{k}": v.detach().to(torch.float16).cpu().clone()
                        for i, layer in enumerate(wrapped.backbone.layers)
                        for k, v in layer.self_attn.state_dict().items()
                    }

    train_sec = time.time() - t_train_start
    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)

    # Restore best validation weights and ensure pure fp16 backbone before export
    wrapped.adapters.load_state_dict(best_adapter_sd)
    if UNFREEZE_ATTN and best_attn_sd is not None:
        for i, layer in enumerate(wrapped.backbone.layers):
            layer.self_attn.to(torch.float16)
            sub_sd = {k.split(".", 1)[1]: v.to(device=device, dtype=torch.float16) for k, v in best_attn_sd.items() if k.startswith(f"L{i}.")}
            layer.self_attn.load_state_dict(sub_sd)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wrapped.export_lastkv_checkpoint(str(OUT_DIR))
    tok.save_pretrained(str(OUT_DIR))
    print(
        f"Exported best checkpoint (step {best_step}, val_kl={best_val_kl:.4f}) to {OUT_DIR}",
        flush=True,
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "lastkv_commit": lastkv_commit,
        "model_id": MODEL_ID,
        "config": {
            "donor_layers": [DONOR_LAYER],
            "chunk_size": CHUNK_SIZE,
            "sink_tokens": SINK_TOKENS,
            "prev_chunk_mode": "sliding_1c",
            "use_dual_subspace": True,
            "cross_head": False,
            "dyn_rank": DYN_RANK,
            "gated_dyn": True,
            "unfreeze_attn": UNFREEZE_ATTN,
            "init_ckpt": INIT_CKPT,
            "backbone_dtype": "float16",
            "adapter_dtype": "float32",
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "tokens_per_step": BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
            "max_steps": MAX_STEPS,
            "total_tokens": MAX_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
            "learning_rate": LEARNING_RATE,
            "attn_lr": ATTN_LR if UNFREEZE_ATTN else 0.0,
            "min_lr": MIN_LR,
            "warmup_steps": WARMUP_STEPS,
            "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
            "loss": "DeepChunkKLDistillLoss(T=1.0, kl_w=1.0, ce_w=0.25, deep_chunk_w=4.0)",
        },
        "params": {
            "base_total": n_base,
            "adapter_trainable": n_adapter,
            "attn_trainable": n_attn,
            "total_trainable": n_train,
            "trainable_tensors": len(trainable),
            "trainable_pct": round(100.0 * n_train / n_base, 3),
        },
        "runtime": {
            "train_sec": round(train_sec, 2),
            "total_sec": round(time.time() - t_start, 2),
            "sec_per_step": round(train_sec / max(MAX_STEPS, 1), 2),
            "tokens_per_sec": round((MAX_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN) / max(train_sec, 1e-6), 1),
            "peak_vram_gib": round(peak_vram_gib, 3),
        },
        "best_step": best_step,
        "best_val_kl": best_val_kl,
        "step_history": step_history,
        "val_history": val_history,
        "checkpoint_dir": str(OUT_DIR),
    }
    RESULT_JSON.write_text(json.dumps(summary, indent=2))
    print(
        f"=== DISTILLATION COMPLETE in {train_sec:.1f}s ({train_sec/60:.2f} min), "
        f"peak_vram={peak_vram_gib:.2f} GiB, saved {RESULT_JSON} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

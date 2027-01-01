"""Run the lab02 speculative decoding benchmark on Colab T4.

Compares baseline (target-only) vs speculative decoding (--model-draft) using
Qwen3-4B Q4_K_M target + Qwen3-0.6B Q4_K_M draft across 3 prompt types:
  - code
  - json
  - prose

Measures acceptance rate and end-to-end tok/s, writing JSON and Markdown tables
to /content/lab02_results.{json,md}.

Run via:
    colab --auth=adc exec -s train --timeout 300 -f labs/lab02-speculative/run_speculative.py

Optional env vars:
    LLAMA_BIN_DIR    Directory with llama.cpp binaries (default: /content/llama.cpp/build/bin)
    TARGET_MODEL     Path to target GGUF (default: /content/models/qwen3-4b-q4_k_m.gguf)
    DRAFT_MODEL      Path to draft GGUF (default: /content/models/qwen3-0.6b-draft.gguf)
    CTX_SIZE         Context size (default: 2048)
    GEN_TOKENS       Tokens to generate per prompt (default: 192)
    DRAFT_MAX        Max draft tokens per step (default: 8)
    OUT_MD           Markdown output path (default: /content/lab02_results.md)
    OUT_JSON         JSON output path (default: /content/lab02_results.json)
"""

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", "/content/llama.cpp/build/bin"))
TARGET_MODEL = Path(os.environ.get("TARGET_MODEL", "/content/models/qwen3-4b-q4_k_m.gguf"))
DRAFT_MODEL = Path(os.environ.get("DRAFT_MODEL", "/content/models/qwen3-0.6b-draft.gguf"))
CTX_SIZE = int(os.environ.get("CTX_SIZE", "2048"))
GEN_TOKENS = int(os.environ.get("GEN_TOKENS", "192"))
DRAFT_MAX = int(os.environ.get("DRAFT_MAX", "5"))
OUT_MD = Path(os.environ.get("OUT_MD", "/content/lab02_results.md"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/lab02_results.json"))

PROMPTS = {
    "code": (
        "Write a clean, self-contained Python 3.12 implementation of a thread-safe "
        "LRU cache class using collections.OrderedDict and threading.RLock, with "
        "get, put, delete, stats, and full type annotations. Output only Python code."
    ),
    "json": (
        "Generate a valid JSON array of 6 GPU inference worker nodes with fields: "
        "node_id, gpu_model, vram_gb, kv_cache_type, loaded_model, active_sessions, "
        "tokens_per_sec, and status. Output only valid JSON."
    ),
    "prose": (
        "Write a detailed, clear technical essay explaining why memory bandwidth "
        "dominates autoregressive LLM token generation while compute dominates "
        "prefill, and how KV cache quantization and speculative decoding work together "
        "to increase agent concurrency on a single 15 GB GPU."
    ),
}


def detect_gpu() -> str:
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
        capture_output=True,
    )
    return p.stdout.strip() if p.returncode == 0 else "unknown"


def llama_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def detect_spec_binary() -> tuple[str, list[str], bool, list[str]]:
    """Detect llama-cli speculative flags across llama.cpp versions."""
    cli = BIN_DIR / "llama-cli"
    p = subprocess.run([str(cli), "--help"], env=llama_env(), text=True, capture_output=True)
    help_text = p.stdout + "\n" + p.stderr

    extra: list[str] = []
    if "--single-turn" in help_text:
        extra.append("--single-turn")
    elif "--no-conversation" in help_text:
        extra.append("--no-conversation")
    if "--no-display-prompt" in help_text:
        extra.append("--no-display-prompt")
    if "--show-timings" in help_text:
        extra.append("--show-timings")
    if "--log-verbosity" in help_text:
        extra.extend(["--log-verbosity", "3"])

    spec_flags: list[str] = []
    if "--spec-type" in help_text:
        spec_flags.extend(["--spec-type", "draft-simple"])
    if "--spec-draft-n-max" in help_text:
        spec_flags.extend(["--spec-draft-n-max", str(DRAFT_MAX)])
    else:
        spec_flags.extend(["--draft-max", str(DRAFT_MAX)])
    if "--spec-draft-ngl" in help_text:
        spec_flags.extend(["--spec-draft-ngl", "99"])
    else:
        spec_flags.extend(["-ngld", "99"])

    if "--model-draft" in help_text or "-md" in help_text:
        return str(cli), extra, True, spec_flags

    spec_bin = BIN_DIR / "llama-speculative"
    if spec_bin.exists():
        return str(spec_bin), [], False, spec_flags

    return str(cli), extra, False, spec_flags


def parse_metrics(text: str) -> dict:
    gen_tps = None
    prompt_tps = None
    gen_tokens = None
    drafted = None
    accepted = None
    accept_pct = None

    m_pp = re.search(r"prompt eval time\s*=.*?([\d.]+)\s+tokens per second", text)
    if m_pp:
        prompt_tps = float(m_pp.group(1))
    else:
        m_pp2 = re.search(r"Prompt:\s*([\d.]+)\s*t/s", text)
        if m_pp2:
            prompt_tps = float(m_pp2.group(1))

    m_tg = re.search(
        r"(?<!prompt )eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s+tokens per second",
        text,
    )
    if m_tg:
        gen_tokens = int(m_tg.group(1))
        gen_tps = float(m_tg.group(2))
    else:
        m_tg2 = re.search(r"Generation:\s*([\d.]+)\s*t/s", text)
        if m_tg2:
            gen_tps = float(m_tg2.group(1))

    # Parse speculative decoding statistics from llama.cpp
    # Modern llama-cli / llama-server format (server-context.cpp):
    #   draft acceptance = 0.65000 (  130 accepted /   200 generated), mean len =  3.45
    mean_acc_len = None
    m_srv = re.search(
        r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\s*\)(?:,\s*mean len\s*=\s*([\d.]+))?",
        text,
        re.IGNORECASE,
    )
    if m_srv:
        accept_pct = float(m_srv.group(1)) * 100.0
        accepted = int(m_srv.group(2))
        drafted = int(m_srv.group(3))
        if m_srv.group(4):
            mean_acc_len = float(m_srv.group(4))
    else:
        m_d = re.search(r"n_drafted\s*=\s*(\d+)|drafted\s*[:=]\s*(\d+)", text, re.IGNORECASE)
        if m_d:
            drafted = int(m_d.group(1) or m_d.group(2))
        m_a = re.search(r"n_accept\s*=\s*(\d+)|accepted\s*[:=]\s*(\d+)", text, re.IGNORECASE)
        if m_a:
            accepted = int(m_a.group(1) or m_a.group(2))
        m_pct = re.search(r"accept(?:ance)?(?:\s+rate)?\s*[:=]\s*([\d.]+)\s*%", text, re.IGNORECASE)
        if m_pct:
            accept_pct = float(m_pct.group(1))
        elif drafted and accepted is not None and drafted > 0:
            accept_pct = round(100.0 * accepted / drafted, 2)

    # Also check llama-speculative decoded/s line if standard eval line absent
    if gen_tps is None:
        m_dec = re.search(r"decoded\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s,\s+speed:\s+([\d.]+)\s+t/s", text)
        if m_dec:
            gen_tokens = int(m_dec.group(1))
            gen_tps = float(m_dec.group(3))

    return {
        "prompt_tok_s": round(prompt_tps, 2) if prompt_tps is not None else None,
        "gen_tok_s": round(gen_tps, 2) if gen_tps is not None else None,
        "gen_tokens": gen_tokens,
        "drafted": drafted,
        "accepted": accepted,
        "accept_pct": round(accept_pct, 2) if accept_pct is not None else None,
        "mean_acc_len": round(mean_acc_len, 2) if mean_acc_len is not None else None,
    }


def run_one(cmd: list[str]) -> tuple[int, float, dict, str]:
    t0 = time.time()
    p = subprocess.run(cmd, env=llama_env(), input="", text=True, capture_output=True, timeout=180)
    wall = round(time.time() - t0, 2)
    combined = p.stdout + "\n" + p.stderr
    metrics = parse_metrics(combined)
    return p.returncode, wall, metrics, combined


def render_markdown(meta: dict, rows: list[dict]) -> str:
    lines = [
        "# Lab 02: Speculative Decoding Benchmark (Colab T4)",
        "",
        f"- **Date (UTC):** {meta['timestamp_utc']}",
        f"- **GPU:** `{meta['gpu']}`",
        f"- **Target model:** `{meta['target_model']}` ({meta['target_size_gib']} GiB)",
        f"- **Draft model:** `{meta['draft_model']}` ({meta['draft_size_mib']} MiB)",
        f"- **Binary:** `{meta['spec_binary']}` | **Context:** `{CTX_SIZE}` | **Gen tokens:** `{GEN_TOKENS}` | **Draft max:** `{DRAFT_MAX}` | `--temp 0 --seed 42`",
        "",
        "| Prompt Type | Baseline (tok/s) | Speculative (tok/s) | Speedup | Acceptance Rate | Mean Acc Len | Drafted / Accepted | Baseline Wall (s) | Spec Wall (s) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        b = f"{r['baseline_tok_s']:.2f}" if r["baseline_tok_s"] is not None else "N/A"
        s = f"{r['spec_tok_s']:.2f}" if r["spec_tok_s"] is not None else "N/A"
        sp = f"{r['speedup']:.2f}x" if r["speedup"] is not None else "N/A"
        acc = f"{r['accept_pct']:.1f}%" if r["accept_pct"] is not None else "N/A"
        mlen = f"{r['mean_acc_len']:.2f}" if r.get("mean_acc_len") is not None else "N/A"
        da = (
            f"{r['drafted']} / {r['accepted']}"
            if r["drafted"] is not None and r["accepted"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{r['prompt_type']}` | {b} | {s} | {sp} | {acc} | {mlen} | {da} | {r['baseline_wall_sec']:.2f} | {r['spec_wall_sec']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def display_model_name(p: Path) -> str:
    if p.is_symlink():
        target = Path(os.readlink(p))
        if target.name.endswith(".gguf"):
            return target.name
    return p.name


def main() -> None:
    if not TARGET_MODEL.exists():
        raise FileNotFoundError(f"Target model missing: {TARGET_MODEL}")
    if not DRAFT_MODEL.exists():
        raise FileNotFoundError(f"Draft model missing: {DRAFT_MODEL}")

    cli_bin = str(BIN_DIR / "llama-cli")
    spec_bin, extra_flags, cli_has_draft, spec_flags = detect_spec_binary()
    print(f"Baseline binary: {cli_bin}")
    print(
        f"Speculative binary: {spec_bin} (cli_has_draft={cli_has_draft}, "
        f"spec_flags={spec_flags}, extra={extra_flags})"
    )

    real_target = TARGET_MODEL.resolve()
    real_draft = DRAFT_MODEL.resolve()
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": detect_gpu(),
        "target_model": display_model_name(TARGET_MODEL),
        "target_size_gib": round(real_target.stat().st_size / (1024**3), 2),
        "draft_model": display_model_name(DRAFT_MODEL),
        "draft_size_mib": round(real_draft.stat().st_size / (1024**2), 1),
        "spec_binary": Path(spec_bin).name,
        "ctx_size": CTX_SIZE,
        "gen_tokens": GEN_TOKENS,
        "draft_max": DRAFT_MAX,
    }

    rows: list[dict] = []
    for ptype, prompt in PROMPTS.items():
        print(f"\n=== Prompt type: {ptype} ===")
        base_cmd = [
            cli_bin,
            "-m", str(TARGET_MODEL),
            "-ngl", "99",
            "-c", str(CTX_SIZE),
            "-fa", "on",
            "-n", str(GEN_TOKENS),
            "--temp", "0",
            "--seed", "42",
            *extra_flags,
            "-p", prompt,
        ]
        b_rc, b_wall, b_m, b_out = run_one(base_cmd)
        print(f"  [baseline] rc={b_rc} wall={b_wall}s metrics={b_m}")
        if b_rc != 0 or b_m["gen_tok_s"] is None:
            print("  [baseline tail]\n" + "\n".join(b_out.splitlines()[-15:]))

        spec_cmd = [
            spec_bin,
            "-m", str(TARGET_MODEL),
            "--model-draft", str(DRAFT_MODEL),
            "-ngl", "99",
            "-c", str(CTX_SIZE),
            "-fa", "on",
            *spec_flags,
            "-n", str(GEN_TOKENS),
            "--temp", "0",
            "--seed", "42",
            *(extra_flags if cli_has_draft else []),
            "-p", prompt,
        ]
        s_rc, s_wall, s_m, s_out = run_one(spec_cmd)
        print(f"  [spec]     rc={s_rc} wall={s_wall}s metrics={s_m}")
        if s_rc != 0 or s_m["gen_tok_s"] is None or s_m["accept_pct"] is None:
            print("  [spec tail]\n" + "\n".join(s_out.splitlines()[-20:]))

        speedup = None
        if b_m["gen_tok_s"] and s_m["gen_tok_s"]:
            speedup = round(s_m["gen_tok_s"] / b_m["gen_tok_s"], 2)

        rows.append({
            "prompt_type": ptype,
            "baseline_rc": b_rc,
            "spec_rc": s_rc,
            "baseline_tok_s": b_m["gen_tok_s"],
            "spec_tok_s": s_m["gen_tok_s"],
            "speedup": speedup,
            "accept_pct": s_m["accept_pct"],
            "mean_acc_len": s_m["mean_acc_len"],
            "drafted": s_m["drafted"],
            "accepted": s_m["accepted"],
            "baseline_wall_sec": b_wall,
            "spec_wall_sec": s_wall,
        })

    payload = {"meta": meta, "results": rows}
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    md = render_markdown(meta, rows)
    OUT_MD.write_text(md)
    print(f"\nSaved {OUT_JSON} and {OUT_MD}\n")
    print(md)


if __name__ == "__main__":
    main()

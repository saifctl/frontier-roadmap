"""Run the lab01 llama.cpp benchmark matrix on Colab T4.

Runs:
  1. llama-bench across KV cache types (f16, q8_0, q4_0) and prompt/depth sizes (512, 2048, 8192)
  2. Real llama-cli inference across context sizes (512, 2048, 8192) and KV types (f16, q8_0, q4_0)

Writes JSON and Markdown tables to /content/lab01_results.{json,md}.

Run via:
    colab --auth=adc exec -s train --timeout 300 -f labs/lab01-llamacpp/run_benchmarks.py

Optional env vars:
    LLAMA_BIN_DIR    Directory with llama-bench & llama-cli (default: /content/llama.cpp/build/bin)
    MODEL_PATH       Path to GGUF model (default: /content/models/qwen3-4b-q4_k_m.gguf)
    CONTEXTS         Comma-separated context sizes (default: 512,2048,8192)
    KV_TYPES         Comma-separated KV cache types (default: f16,q8_0,q4_0)
    BENCH_REPS       llama-bench repetitions (default: 3)
    GEN_TOKENS       Tokens generated per run (default: 128 for bench, CLI_GEN_TOKENS=64 for cli)
    RUN_BENCH        1 (default) to run llama-bench
    RUN_CLI          1 (default) to run llama-cli
    OUT_MD           Markdown output path (default: /content/lab01_results.md)
    OUT_JSON         JSON output path (default: /content/lab01_results.json)
"""

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", "/content/llama.cpp/build/bin"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/content/models/qwen3-4b-q4_k_m.gguf"))
CONTEXTS = [int(x.strip()) for x in os.environ.get("CONTEXTS", "512,2048,8192").split(",") if x.strip()]
KV_TYPES = [x.strip() for x in os.environ.get("KV_TYPES", "f16,q8_0,q4_0").split(",") if x.strip()]
BENCH_REPS = int(os.environ.get("BENCH_REPS", "3"))
BENCH_GEN = int(os.environ.get("GEN_TOKENS", "128"))
CLI_GEN = int(os.environ.get("CLI_GEN_TOKENS", "64"))
RUN_BENCH = os.environ.get("RUN_BENCH", "1") == "1"
RUN_CLI = os.environ.get("RUN_CLI", "1") == "1"
OUT_MD = Path(os.environ.get("OUT_MD", "/content/lab01_results.md"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/lab01_results.json"))

CLI_PROMPT = (
    "Explain in concise technical prose how KV cache quantization reduces GPU VRAM "
    "footprint during autoregressive transformer decoding on a 15 GB GPU."
)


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


def detect_llama_commit() -> str:
    tag_file = BIN_DIR / "RELEASE_TAG"
    if tag_file.exists():
        return tag_file.read_text().strip()
    repo = BIN_DIR.parent.parent
    p = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True, capture_output=True)
    if p.returncode == 0 and p.stdout.strip():
        return p.stdout.strip()
    p2 = subprocess.run([str(BIN_DIR / "llama-cli"), "--version"], env=llama_env(), text=True, capture_output=True)
    return (p2.stdout or p2.stderr).strip().splitlines()[0] if p2.returncode == 0 else "unknown"


def run_llama_bench() -> list[dict]:
    bench_bin = str(BIN_DIR / "llama-bench")
    ctx_csv = ",".join(str(c) for c in CONTEXTS)
    rows: list[dict] = []

    for kv in KV_TYPES:
        print(f"\n[llama-bench] KV={kv} | pp={ctx_csv} & tg{BENCH_GEN}@depth={ctx_csv} (reps={BENCH_REPS})")
        # 1) Prompt processing at each context size
        cmd_pp = [
            bench_bin,
            "-m", str(MODEL_PATH),
            "-ngl", "99",
            "-fa", "1",
            "-ctk", kv,
            "-ctv", kv,
            "-p", ctx_csv,
            "-n", "0",
            "-r", str(BENCH_REPS),
            "-o", "json",
        ]
        p_pp = subprocess.run(cmd_pp, env=llama_env(), text=True, capture_output=True)
        if p_pp.returncode != 0:
            print(f"  [ERROR pp] rc={p_pp.returncode}: {p_pp.stderr[-400:]}")
            pp_entries = []
        else:
            pp_entries = json.loads(p_pp.stdout)

        # 2) Token generation at each KV cache depth
        cmd_tg = [
            bench_bin,
            "-m", str(MODEL_PATH),
            "-ngl", "99",
            "-fa", "1",
            "-ctk", kv,
            "-ctv", kv,
            "-p", "0",
            "-n", str(BENCH_GEN),
            "-d", ctx_csv,
            "-r", str(BENCH_REPS),
            "-o", "json",
        ]
        p_tg = subprocess.run(cmd_tg, env=llama_env(), text=True, capture_output=True)
        if p_tg.returncode != 0:
            print(f"  [ERROR tg] rc={p_tg.returncode}: {p_tg.stderr[-400:]}")
            tg_entries = []
        else:
            tg_entries = json.loads(p_tg.stdout)

        pp_by_ctx = {int(e["n_prompt"]): e for e in pp_entries if e.get("n_prompt", 0) > 0}
        tg_by_depth = {int(e["n_depth"]): e for e in tg_entries if e.get("n_gen", 0) > 0}

        for ctx in CONTEXTS:
            pp = pp_by_ctx.get(ctx)
            tg = tg_by_depth.get(ctx)
            row = {
                "kv_type": kv,
                "context": ctx,
                "pp_tok_s": round(pp["avg_ts"], 2) if pp else None,
                "pp_std": round(pp["stddev_ts"], 2) if pp else None,
                "tg_tok_s": round(tg["avg_ts"], 2) if tg else None,
                "tg_std": round(tg["stddev_ts"], 2) if tg else None,
                "n_gen": BENCH_GEN,
                "reps": BENCH_REPS,
            }
            print(
                f"  ctx={ctx:<5} kv={kv:<4} -> pp={row['pp_tok_s']} ± {row['pp_std']} tok/s | "
                f"tg{BENCH_GEN}@d{ctx}={row['tg_tok_s']} ± {row['tg_std']} tok/s"
            )
            rows.append(row)

    return rows


def detect_cli_single_turn_flag(cli_bin: str) -> list[str]:
    p = subprocess.run([cli_bin, "--help"], env=llama_env(), text=True, capture_output=True)
    help_text = p.stdout + "\n" + p.stderr
    flags: list[str] = []
    if "--single-turn" in help_text:
        flags.append("--single-turn")
    elif "--no-conversation" in help_text:
        flags.append("--no-conversation")
    if "--no-display-prompt" in help_text:
        flags.append("--no-display-prompt")
    if "--show-timings" in help_text:
        flags.append("--show-timings")
    if "--log-verbosity" in help_text:
        flags.extend(["--log-verbosity", "3"])
    return flags


def parse_cli_output(text: str) -> dict:
    # Support both older llama_perf_context_print and newer llama-cli summary lines
    prompt_tps = None
    gen_tps = None
    kv_mib = None

    m_pp = re.search(r"prompt eval time\s*=.*?([\d.]+)\s+tokens per second", text)
    if m_pp:
        prompt_tps = float(m_pp.group(1))
    else:
        m_pp2 = re.search(r"Prompt:\s*([\d.]+)\s*t/s", text)
        if m_pp2:
            prompt_tps = float(m_pp2.group(1))

    m_tg = re.search(r"(?<!prompt )eval time\s*=.*?([\d.]+)\s+tokens per second", text)
    if m_tg:
        gen_tps = float(m_tg.group(1))
    else:
        m_tg2 = re.search(r"Generation:\s*([\d.]+)\s*t/s", text)
        if m_tg2:
            gen_tps = float(m_tg2.group(1))

    kv_matches = re.findall(r"KV buffer size\s*=\s*([\d.]+)\s*MiB", text)
    if kv_matches:
        kv_mib = round(sum(float(x) for x in kv_matches), 2)

    return {
        "prompt_tok_s": round(prompt_tps, 2) if prompt_tps is not None else None,
        "gen_tok_s": round(gen_tps, 2) if gen_tps is not None else None,
        "kv_buffer_mib": kv_mib,
    }


def run_llama_cli_matrix() -> list[dict]:
    cli_bin = str(BIN_DIR / "llama-cli")
    extra_flags = detect_cli_single_turn_flag(cli_bin)
    print(f"\n[llama-cli] Detected flags: {extra_flags}")
    rows: list[dict] = []

    for kv in KV_TYPES:
        for ctx in CONTEXTS:
            cmd = [
                cli_bin,
                "-m", str(MODEL_PATH),
                "-ngl", "99",
                "-c", str(ctx),
                "-fa", "on",
                "--cache-type-k", kv,
                "--cache-type-v", kv,
                "-n", str(CLI_GEN),
                "--temp", "0",
                "--seed", "42",
                *extra_flags,
                "-p", CLI_PROMPT,
            ]
            t0 = time.time()
            p = subprocess.run(cmd, env=llama_env(), input="", text=True, capture_output=True, timeout=180)
            wall = round(time.time() - t0, 2)
            combined = p.stdout + "\n" + p.stderr
            parsed = parse_cli_output(combined)
            row = {
                "kv_type": kv,
                "context": ctx,
                "n_gen": CLI_GEN,
                "rc": p.returncode,
                "wall_sec": wall,
                **parsed,
            }
            print(
                f"  ctx={ctx:<5} kv={kv:<4} rc={p.returncode} wall={wall:>5.2f}s | "
                f"pp={row['prompt_tok_s']} tok/s | tg={row['gen_tok_s']} tok/s | "
                f"KV={row['kv_buffer_mib']} MiB"
            )
            if p.returncode != 0 or row["gen_tok_s"] is None:
                tail = "\n".join(combined.splitlines()[-15:])
                print(f"    [DEBUG tail]\n{tail}")
            rows.append(row)

    return rows


def render_markdown(meta: dict, bench_rows: list[dict], cli_rows: list[dict]) -> str:
    lines = [
        "# Lab 01: llama.cpp Inference Benchmark Matrix (Colab T4)",
        "",
        f"- **Date (UTC):** {meta['timestamp_utc']}",
        f"- **GPU:** `{meta['gpu']}`",
        f"- **llama.cpp commit:** `{meta['llama_commit']}` (built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`)",
        f"- **Model:** `{meta['model_name']}` ({meta['model_size_gib']} GiB)",
        f"- **Flash Attention:** enabled (`-fa 1` / `-fa on`) across all KV cache types for apples-to-apples comparison",
        "",
        "## 1. `llama-bench` Matrix (Prefill `pp` and Decode `tg` at KV Depth)",
        "",
        f"| Context / Depth | KV Type (`k/v`) | Prefill `pp` (tok/s) | Decode `tg{BENCH_GEN}` @ Depth (tok/s) |",
        "|---:|:---:|---:|---:|",
    ]
    for r in bench_rows:
        pp = f"{r['pp_tok_s']:.2f} ± {r['pp_std']:.2f}" if r["pp_tok_s"] is not None else "FAILED"
        tg = f"{r['tg_tok_s']:.2f} ± {r['tg_std']:.2f}" if r["tg_tok_s"] is not None else "FAILED"
        lines.append(f"| {r['context']} | `{r['kv_type']}` | {pp} | {tg} |")

    lines.extend([
        "",
        f"## 2. Real `llama-cli` Inference Matrix (`-n {CLI_GEN}`, `--temp 0`, `--seed 42`)",
        "",
        "| Context (`-c`) | KV Type (`k/v`) | Prompt Eval (tok/s) | Generation (tok/s) | KV Buffer (MiB) | Wall Time (s) |",
        "|---:|:---:|---:|---:|---:|---:|",
    ])
    for r in cli_rows:
        pp = f"{r['prompt_tok_s']:.2f}" if r["prompt_tok_s"] is not None else "N/A"
        tg = f"{r['gen_tok_s']:.2f}" if r["gen_tok_s"] is not None else "N/A"
        kv = f"{r['kv_buffer_mib']:.2f}" if r["kv_buffer_mib"] is not None else "N/A"
        lines.append(f"| {r['context']} | `{r['kv_type']}` | {pp} | {tg} | {kv} | {r['wall_sec']:.2f} |")

    lines.append("")
    return "\n".join(lines)


def display_model_name(p: Path) -> str:
    if p.is_symlink():
        target = Path(os.readlink(p))
        if target.name.endswith(".gguf"):
            return target.name
    return p.name


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}; run download_model.py first.")

    real_model = MODEL_PATH.resolve()
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": detect_gpu(),
        "llama_commit": detect_llama_commit(),
        "model_name": display_model_name(MODEL_PATH),
        "model_size_gib": round(real_model.stat().st_size / (1024**3), 2),
        "contexts": CONTEXTS,
        "kv_types": KV_TYPES,
    }
    print("Metadata:", json.dumps(meta, indent=2))

    bench_rows = run_llama_bench() if RUN_BENCH else []
    cli_rows = run_llama_cli_matrix() if RUN_CLI else []

    payload = {"meta": meta, "llama_bench": bench_rows, "llama_cli": cli_rows}
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    md = render_markdown(meta, bench_rows, cli_rows)
    OUT_MD.write_text(md)
    print(f"\nSaved {OUT_JSON} and {OUT_MD}\n")
    print(md)


if __name__ == "__main__":
    main()

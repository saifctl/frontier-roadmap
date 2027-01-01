"""Evaluate Lab 03 post-tuned GGUF vs stock Q4_K_M GGUF in llama.cpp on Colab T4.

Runs identical llama-cli generations (deterministic --temp 0 --seed 42) and
llama-bench throughput checks on:
  1. Stock Qwen3-4B-Instruct-2507 Q4_K_M GGUF
  2. Post-tuned QLoRA SFT Q4_K_M GGUF exported by train_qlora_sft.py

Records prompt/generation tok/s and full sample generations to JSON.

Run via:
    colab --auth=adc exec -s train --timeout 300 -f labs/lab03-posttrain/eval_gguf_vs_stock.py

Optional env vars:
    LLAMA_BIN_DIR    Directory with llama.cpp binaries (default: /content/llama.cpp/build/bin)
    STOCK_MODEL      Stock Q4_K_M GGUF path (default: /content/models/qwen3-4b-q4_k_m.gguf)
    TUNED_MODEL      Post-tuned GGUF path (default: auto-discover *.gguf under /content/lab03_outputs)
    CTX_SIZE         Context size (default: 2048)
    GEN_TOKENS       Max tokens to generate per prompt (default: 128)
    OUT_JSON         Output JSON path (default: /content/lab03_eval.json)
"""

import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", "/content/llama.cpp/build/bin"))
STOCK_MODEL = Path(os.environ.get("STOCK_MODEL", "/content/models/qwen3-4b-q4_k_m.gguf"))
TUNED_MODEL_ENV = os.environ.get("TUNED_MODEL", "").strip()
CTX_SIZE = int(os.environ.get("CTX_SIZE", "2048"))
GEN_TOKENS = int(os.environ.get("GEN_TOKENS", "128"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "/content/lab03_eval.json"))

EVAL_PROMPTS = {
    "alpaca_instruction": (
        "Below is an instruction that describes a task, paired with an input that "
        "provides further context. Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n"
        "Give three practical tips for organizing a small home workspace.\n\n"
        "### Input:\n\n"
        "### Response:\n"
    ),
    "technical_plain": (
        "Explain in 3 concise sentences why KV cache memory grows linearly with "
        "sequence length during LLM inference."
    ),
}


def llama_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def discover_tuned_gguf() -> Path:
    if TUNED_MODEL_ENV:
        p = Path(TUNED_MODEL_ENV)
        if not p.exists():
            raise FileNotFoundError(f"TUNED_MODEL not found: {p}")
        return p

    patterns = [
        "/content/lab03_outputs/**/*Q4_K_M*.gguf",
        "/content/lab03_outputs/**/*q4_k_m*.gguf",
        "/content/lab03_outputs/**/*.gguf",
        "/content/**/*Q4_K_M*.gguf",
        "/content/**/*q4_k_m*.gguf",
    ]
    candidates: list[Path] = []
    stock_resolved = STOCK_MODEL.resolve() if STOCK_MODEL.exists() else None
    for pat in patterns:
        for m in sorted(glob.glob(pat, recursive=True)):
            p = Path(m)
            if not p.is_file():
                continue
            if stock_resolved and p.resolve() == stock_resolved:
                continue
            if p.stat().st_size > 500 * 1024 * 1024:
                candidates.append(p)
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError("Could not find exported tuned GGUF under /content/lab03_outputs")
    # Prefer Q4_K_M over F16 if multiple exist
    for c in candidates:
        if "q4_k_m" in c.name.lower():
            return c
    return candidates[0]


def detect_cli_flags() -> list[str]:
    cli = BIN_DIR / "llama-cli"
    p = subprocess.run([str(cli), "--help"], env=llama_env(), text=True, capture_output=True)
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
    return flags


def parse_cli_timings(text: str) -> dict:
    prompt_tps = None
    gen_tps = None
    gen_tokens = None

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

    return {
        "prompt_tok_s": round(prompt_tps, 2) if prompt_tps is not None else None,
        "gen_tok_s": round(gen_tps, 2) if gen_tps is not None else None,
        "gen_tokens": gen_tokens,
    }


def extract_generation(stdout: str) -> str:
    """Strip llama-cli banner/help/timing lines to isolate the model response."""
    # Modern llama-cli (b13893+) prints an interactive header ending with "/glob ..."
    # followed by the echoed prompt ("> ...") and then the generated text.
    marker = "/glob "
    idx = stdout.find(marker)
    if idx != -1:
        nl = stdout.find("\n", idx)
        stdout = stdout[nl + 1 :] if nl != -1 else stdout

    lines = stdout.splitlines()
    cleaned = []
    skip_prompt = True
    for line in lines:
        s = line.strip()
        if s.startswith("[ Prompt:") or s.startswith("Exiting...") or s.startswith("llama_perf_"):
            continue
        if skip_prompt:
            if not s or s.startswith("> "):
                continue
            skip_prompt = False
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def run_cli_eval(model_path: Path, prompt: str, extra_flags: list[str]) -> dict:
    cmd = [
        str(BIN_DIR / "llama-cli"),
        "-m", str(model_path),
        "-ngl", "99",
        "-c", str(CTX_SIZE),
        "-fa", "on",
        "-n", str(GEN_TOKENS),
        "--temp", "0",
        "--seed", "42",
        *extra_flags,
        "-p", prompt,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=llama_env(), input="", text=True, capture_output=True, timeout=180)
    wall = round(time.time() - t0, 2)
    combined = p.stdout + "\n" + p.stderr
    timings = parse_cli_timings(combined)
    return {
        "rc": p.returncode,
        "wall_sec": wall,
        **timings,
        "output": extract_generation(p.stdout),
        "raw_stdout_tail": "\n".join(p.stdout.splitlines()[-15:]),
        "raw_stderr_tail": "\n".join(p.stderr.splitlines()[-10:]),
    }


def run_bench(model_path: Path) -> dict:
    bench_bin = BIN_DIR / "llama-bench"
    if not bench_bin.exists():
        return {}
    cmd = [
        str(bench_bin),
        "-m", str(model_path),
        "-ngl", "99",
        "-fa", "1",
        "-p", "512",
        "-n", "128",
        "-r", "2",
        "-o", "json",
    ]
    p = subprocess.run(cmd, env=llama_env(), text=True, capture_output=True, timeout=180)
    if p.returncode != 0:
        return {"rc": p.returncode, "stderr": p.stderr[-500:]}
    try:
        rows = json.loads(p.stdout)
        out = {}
        for r in rows:
            if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
                out["pp512_tok_s"] = round(float(r["avg_ts"]), 2)
                out["pp512_std"] = round(float(r.get("stddev_ts", 0.0)), 2)
            elif r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
                out["tg128_tok_s"] = round(float(r["avg_ts"]), 2)
                out["tg128_std"] = round(float(r.get("stddev_ts", 0.0)), 2)
        return out
    except Exception as exc:
        return {"parse_error": str(exc), "stdout": p.stdout[:500]}


def main() -> None:
    if not STOCK_MODEL.exists():
        raise FileNotFoundError(f"Stock model missing: {STOCK_MODEL}")
    tuned_model = discover_tuned_gguf()
    extra_flags = detect_cli_flags()

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
        capture_output=True,
    ).stdout.strip()

    models = {
        "stock_q4_k_m": STOCK_MODEL,
        "tuned_q4_k_m": tuned_model,
    }

    report: dict = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": gpu,
        "ctx_size": CTX_SIZE,
        "gen_tokens": GEN_TOKENS,
        "models": {},
    }

    for label, path in models.items():
        real = path.resolve()
        size_gib = round(real.stat().st_size / (1024**3), 3)
        print(f"\n=== Evaluating {label}: {real.name} ({size_gib} GiB) ===")
        bench = run_bench(path)
        print(f"  llama-bench: {bench}")
        prompts_out = {}
        for pname, prompt in EVAL_PROMPTS.items():
            res = run_cli_eval(path, prompt, extra_flags)
            print(
                f"  llama-cli [{pname}]: rc={res['rc']} pp={res['prompt_tok_s']} t/s "
                f"tg={res['gen_tok_s']} t/s wall={res['wall_sec']}s"
            )
            print("  --- sample output ---")
            print(res["output"][:600])
            print("  ---------------------")
            prompts_out[pname] = res
        report["models"][label] = {
            "path": str(real),
            "filename": real.name,
            "size_gib": size_gib,
            "llama_bench": bench,
            "llama_cli": prompts_out,
        }

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full evaluation report to {OUT_JSON}")


if __name__ == "__main__":
    main()

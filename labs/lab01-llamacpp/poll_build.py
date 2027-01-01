"""Poll detached llama.cpp CUDA build log and verify built binaries.

Run via:
    colab --auth=adc exec -s train -f labs/lab01-llamacpp/poll_build.py

Optional env vars:
    LLAMA_DIR        Clone/build directory (default: /content/llama.cpp)
    BUILD_LOG        Log file path (default: /content/build.log)
    BUILD_PID_FILE   PID file path (default: /content/build.pid)
    TAIL_LINES       Number of log lines to print (default: 35)
    VERIFY_GPU       Set to 1 to run --version / --list-devices when ready (default: 1)
"""

import os
import subprocess
from pathlib import Path

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/content/llama.cpp"))
BUILD_DIR = LLAMA_DIR / "build"
BUILD_LOG = Path(os.environ.get("BUILD_LOG", "/content/build.log"))
BUILD_PID_FILE = Path(os.environ.get("BUILD_PID_FILE", "/content/build.pid"))
TAIL_LINES = int(os.environ.get("TAIL_LINES", "35"))
VERIFY_GPU = os.environ.get("VERIFY_GPU", "1") == "1"
TARGETS = ["llama-cli", "llama-bench", "llama-server"]


def is_pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    running = False
    pid = None
    if BUILD_PID_FILE.exists():
        try:
            pid = int(BUILD_PID_FILE.read_text().strip())
            running = is_pid_running(pid)
        except ValueError:
            pass

    print(f"Build process: {'RUNNING' if running else 'STOPPED'} (PID={pid})")

    if BUILD_LOG.exists():
        lines = BUILD_LOG.read_text(errors="replace").splitlines()
        print(f"Log lines: {len(lines)} (showing last {TAIL_LINES})")
        print("-" * 60)
        for line in lines[-TAIL_LINES:]:
            print(line)
        print("-" * 60)
    else:
        print(f"No log file at {BUILD_LOG}")

    ready = True
    print("Target binaries:")
    for t in TARGETS:
        p = BUILD_DIR / "bin" / t
        if p.exists():
            print(f"  [OK] {p} ({p.stat().st_size / (1024 * 1024):.1f} MiB)")
        else:
            print(f"  [MISSING] {p}")
            ready = False

    if ready and VERIFY_GPU and not running:
        print("\n=== Verifying llama-cli CUDA device detection ===")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{BUILD_DIR / 'bin'}:{env.get('LD_LIBRARY_PATH', '')}"
        for cmd in [
            [str(BUILD_DIR / "bin" / "llama-cli"), "--version"],
            [str(BUILD_DIR / "bin" / "llama-cli"), "--list-devices"],
        ]:
            p = subprocess.run(cmd, env=env, text=True, capture_output=True)
            print(f"$ {' '.join(cmd)} (rc={p.returncode})")
            if p.stdout:
                print(p.stdout.strip())
            if p.stderr:
                print(p.stderr.strip())


if __name__ == "__main__":
    main()

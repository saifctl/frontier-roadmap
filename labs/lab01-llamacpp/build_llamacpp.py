"""Launch or resume a detached llama.cpp CUDA build (sm_75 / Tesla T4) on Colab.

Run via:
    colab --auth=adc exec -s train -f labs/lab01-llamacpp/build_llamacpp.py

Optional env vars (--env KEY=VALUE):
    LLAMA_DIR        Clone/build directory (default: /content/llama.cpp)
    BUILD_LOG        Log file path (default: /content/build.log)
    BUILD_PID_FILE   PID file path (default: /content/build.pid)
    CUDA_ARCH        CUDA arch (default: 75 for Turing/T4)
    BUILD_JOBS       Parallel compile jobs (default: nproc, capped at 4)
    FORCE_REBUILD    Set to 1 to reconfigure and rebuild even if binaries exist
"""

import os
import subprocess
import time
from pathlib import Path

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/content/llama.cpp"))
BUILD_DIR = LLAMA_DIR / "build"
BUILD_LOG = Path(os.environ.get("BUILD_LOG", "/content/build.log"))
BUILD_PID_FILE = Path(os.environ.get("BUILD_PID_FILE", "/content/build.pid"))
CUDA_ARCH = os.environ.get("CUDA_ARCH", "75")
BUILD_JOBS = os.environ.get("BUILD_JOBS", str(min(os.cpu_count() or 2, 4)))
FORCE_REBUILD = os.environ.get("FORCE_REBUILD", "0") == "1"
TARGETS = ["llama-cli", "llama-bench", "llama-server"]


def is_pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def binaries_ready() -> bool:
    return all((BUILD_DIR / "bin" / t).exists() for t in TARGETS)


def main() -> None:
    if BUILD_PID_FILE.exists():
        try:
            pid = int(BUILD_PID_FILE.read_text().strip())
            if is_pid_running(pid):
                print(f"Build already running (PID {pid}). Check {BUILD_LOG} with poll_build.py.")
                return
        except ValueError:
            pass

    if binaries_ready() and not FORCE_REBUILD:
        print("All target binaries already present:")
        for t in TARGETS:
            p = BUILD_DIR / "bin" / t
            print(f"  {p} ({p.stat().st_size / (1024 * 1024):.1f} MiB)")
        print("Set FORCE_REBUILD=1 to rebuild.")
        return

    shell_script = f"""set -euo pipefail
echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting llama.cpp CUDA build (sm_{CUDA_ARCH}) ==="
if [ ! -d "{LLAMA_DIR}/.git" ]; then
    echo "Cloning ggml-org/llama.cpp..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "{LLAMA_DIR}"
fi
cd "{LLAMA_DIR}"
echo "Commit: $(git rev-parse --short HEAD) ($(git log -1 --format=%ci))"

cmake -B build \\
    -DGGML_CUDA=ON \\
    -DCMAKE_CUDA_ARCHITECTURES={CUDA_ARCH} \\
    -DCMAKE_BUILD_TYPE=Release \\
    -DLLAMA_BUILD_TESTS=OFF

cmake --build build --config Release --target {' '.join(TARGETS)} -j {BUILD_JOBS}

echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD SUCCEEDED ==="
ls -lh build/bin/llama-cli build/bin/llama-bench build/bin/llama-server
"""

    BUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(BUILD_LOG, "w")
    proc = subprocess.Popen(
        ["bash", "-lc", shell_script],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    BUILD_PID_FILE.write_text(str(proc.pid))
    time.sleep(2)
    print(f"Launched detached llama.cpp build: PID={proc.pid}, log={BUILD_LOG}")
    print(f"Targets: {', '.join(TARGETS)} | CUDA_ARCH={CUDA_ARCH} | jobs={BUILD_JOBS}")
    if BUILD_LOG.exists():
        lines = BUILD_LOG.read_text(errors="replace").splitlines()
        for line in lines[-10:]:
            print("  " + line)


if __name__ == "__main__":
    main()

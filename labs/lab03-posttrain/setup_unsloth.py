"""Install Unsloth and QLoRA SFT dependencies on the Colab T4 runtime.

Launches pip installation in a detached subprocess so Colab exec timeouts do not
interrupt package downloads/builds, or runs inline if DETACHED=0.

Run via:
    colab --auth=adc exec -s train -f labs/lab03-posttrain/setup_unsloth.py

Optional env vars:
    DETACHED         1 (default) to install in background; 0 to run inline
    INSTALL_LOG      Log path (default: /content/unsloth_install.log)
    INSTALL_PID      PID file path (default: /content/unsloth_install.pid)
"""

import os
import subprocess
import time
from pathlib import Path

DETACHED = os.environ.get("DETACHED", "1") == "1"
INSTALL_LOG = Path(os.environ.get("INSTALL_LOG", "/content/unsloth_install.log"))
INSTALL_PID = Path(os.environ.get("INSTALL_PID", "/content/unsloth_install.pid"))


def is_pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    try:
        import unsloth  # noqa: F401
        print("unsloth is already installed:", getattr(unsloth, "__version__", "unknown"))
        return
    except ImportError:
        pass

    if DETACHED and INSTALL_PID.exists():
        try:
            pid = int(INSTALL_PID.read_text().strip())
            if is_pid_running(pid):
                print(f"Unsloth install still running (PID {pid}). Last 20 lines of {INSTALL_LOG}:")
                if INSTALL_LOG.exists():
                    for line in INSTALL_LOG.read_text(errors="replace").splitlines()[-20:]:
                        print("  " + line)
                return
        except ValueError:
            pass

    cmd_script = """set -euo pipefail
echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] Installing unsloth & QLoRA deps (preserving Colab torch) ==="
TORCH_VER=$(python3 -c "import torch; print(torch.__version__)")
echo "Existing torch: ${TORCH_VER}"
pip install --no-cache-dir bitsandbytes accelerate peft trl datasets sentencepiece protobuf hf_transfer tyro cut_cross_entropy
pip install --no-cache-dir --no-deps unsloth_zoo unsloth
python3 -c "import torch, unsloth, trl, peft, bitsandbytes; print('OK:', torch.__version__, getattr(unsloth, '__version__', 'installed'), trl.__version__, peft.__version__)"
echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] UNSLOTH INSTALL SUCCEEDED ==="
"""

    if not DETACHED:
        subprocess.run(["bash", "-lc", cmd_script], check=True)
        return

    INSTALL_LOG.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(INSTALL_LOG, "w")
    proc = subprocess.Popen(
        ["bash", "-lc", cmd_script],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    INSTALL_PID.write_text(str(proc.pid))
    time.sleep(2)
    print(f"Launched detached Unsloth install: PID={proc.pid}, log={INSTALL_LOG}")


if __name__ == "__main__":
    main()

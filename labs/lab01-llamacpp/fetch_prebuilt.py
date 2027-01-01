"""Fast-path: download official ggml-org/llama.cpp Ubuntu CUDA x64 release binaries.

Useful on Colab T4 VMs when a fresh runtime recycled and you want to run
benchmarks immediately without waiting ~45-60 min for a 2-vCPU CUDA source build.
Installs into /content/llama.cpp/build/bin so poll_build.py, run_benchmarks.py,
and lab02 work identically to a source build.

Run via:
    colab --auth=adc exec -s train --timeout 120 -f labs/lab01-llamacpp/fetch_prebuilt.py

Optional env vars:
    LLAMA_TAG        Release tag (default: b13893)
    CUDA_FLAVOR      Release CUDA flavor (default: cuda-12.8)
    LLAMA_BIN_DIR    Install directory (default: /content/llama.cpp/build/bin)
"""

import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

LLAMA_TAG = os.environ.get("LLAMA_TAG", "b13893")
CUDA_FLAVOR = os.environ.get("CUDA_FLAVOR", "cuda-12.8")
BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", "/content/llama.cpp/build/bin"))
STAGE_DIR = Path("/content/llama_prebuilt_stage")


def download_and_extract(url: str, dest: Path) -> None:
    archive = STAGE_DIR / Path(url).name
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, archive)
    print(f"  Downloaded {archive.stat().st_size / (1024**2):.1f} MiB, extracting...")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(dest, filter="data")


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    urls = [
        f"{base}/llama-{LLAMA_TAG}-bin-ubuntu-{CUDA_FLAVOR}-x64.tar.gz",
        f"{base}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-{CUDA_FLAVOR}-x64.tar.gz",
    ]
    extract_dir = STAGE_DIR / "extracted"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)

    for url in urls:
        download_and_extract(url, extract_dir)

    # Flatten binaries and shared libraries into BIN_DIR
    count = 0
    for root, _, files in os.walk(extract_dir):
        for name in files:
            src = Path(root) / name
            dst = BIN_DIR / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(src, dst)
            count += 1

    # Record tag so benchmark metadata can report exact version even without .git
    (BIN_DIR / "RELEASE_TAG").write_text(f"{LLAMA_TAG} ({CUDA_FLAVOR} prebuilt)\n")
    print(f"Installed {count} files into {BIN_DIR}")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    for cmd in [
        [str(BIN_DIR / "llama-cli"), "--version"],
        [str(BIN_DIR / "llama-cli"), "--list-devices"],
    ]:
        p = subprocess.run(cmd, env=env, text=True, capture_output=True)
        print(f"$ {' '.join(cmd)} (rc={p.returncode})")
        if p.stdout:
            print(p.stdout.strip())
        if p.stderr:
            print(p.stderr.strip())


if __name__ == "__main__":
    main()

"""Check Hugging Face cache or download the Qwen3-4B-Instruct-2507 GGUF model.

Run via:
    colab --auth=adc exec -s train -f labs/lab01-llamacpp/download_model.py

Optional env vars:
    HF_REPO          Hugging Face repo id (default: bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF)
    HF_FILENAME      GGUF filename (default: Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf)
    MODEL_LINK       Convenience symlink path (default: /content/models/qwen3-4b-q4_k_m.gguf)
"""

import glob
import os
import time
from pathlib import Path

HF_REPO = os.environ.get("HF_REPO", "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF")
HF_FILENAME = os.environ.get("HF_FILENAME", "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
MODEL_LINK = Path(os.environ.get("MODEL_LINK", "/content/models/qwen3-4b-q4_k_m.gguf"))


def find_cached(filename: str) -> str | None:
    patterns = [
        f"/root/.cache/huggingface/hub/**/{filename}",
        f"/content/models/**/{filename}",
    ]
    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        for m in matches:
            if os.path.isfile(m) and os.path.getsize(m) > 100 * 1024 * 1024:
                return m
    return None


def main() -> None:
    cached = find_cached(HF_FILENAME)
    if cached:
        print(f"Found cached GGUF: {cached} ({os.path.getsize(cached) / (1024**3):.2f} GiB)")
        path = cached
    else:
        from huggingface_hub import hf_hub_download

        print(f"Downloading {HF_REPO}/{HF_FILENAME} (token=False)...")
        t0 = time.time()
        path = hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILENAME,
            token=False,
        )
        dt = time.time() - t0
        size_gb = os.path.getsize(path) / (1024**3)
        print(f"Downloaded to {path} ({size_gb:.2f} GiB in {dt:.1f}s)")

    MODEL_LINK.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_LINK.is_symlink() or MODEL_LINK.exists():
        MODEL_LINK.unlink()
    MODEL_LINK.symlink_to(path)
    print(f"Symlinked {MODEL_LINK} -> {path}")


if __name__ == "__main__":
    main()

"""Download a Qwen3-0.6B-class GGUF draft model for speculative decoding.

Checks bartowski/Qwen_Qwen3-0.6B-GGUF first (preferring Q4_K_M), with fallbacks
to other public Qwen3-0.6B GGUF repos if the primary repo or quant is unavailable.

Run via:
    colab --auth=adc exec -s train -f labs/lab02-speculative/download_draft.py

Optional env vars:
    DRAFT_REPO       Override Hugging Face repo id
    DRAFT_FILENAME   Override GGUF filename
    DRAFT_LINK       Convenience symlink path (default: /content/models/qwen3-0.6b-draft.gguf)
"""

import glob
import os
import time
from pathlib import Path

CANDIDATE_REPOS = [
    "bartowski/Qwen_Qwen3-0.6B-GGUF",
    "unsloth/Qwen3-0.6B-GGUF",
    "Qwen/Qwen3-0.6B-GGUF",
]
PREFERRED_QUANTS = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0", "Q4_0"]
DRAFT_LINK = Path(os.environ.get("DRAFT_LINK", "/content/models/qwen3-0.6b-draft.gguf"))


def find_cached_draft() -> str | None:
    for pat in [
        "/root/.cache/huggingface/hub/**/*0.6B*.gguf",
        "/root/.cache/huggingface/hub/**/*0.6b*.gguf",
        "/content/models/*0.6b*.gguf",
    ]:
        for m in glob.glob(pat, recursive=True):
            if os.path.isfile(m) and os.path.getsize(m) > 100 * 1024 * 1024:
                return m
    return None


def pick_gguf_file(files: list[str]) -> str | None:
    ggufs = [f for f in files if f.lower().endswith(".gguf") and "imatrix" not in f.lower()]
    if not ggufs:
        return None
    for q in PREFERRED_QUANTS:
        for f in ggufs:
            if q.lower() in f.lower():
                return f
    return sorted(ggufs)[0]


def main() -> None:
    override_repo = os.environ.get("DRAFT_REPO")
    override_file = os.environ.get("DRAFT_FILENAME")

    if not override_repo and not override_file:
        cached = find_cached_draft()
        if cached:
            print(f"Found cached draft GGUF: {cached} ({os.path.getsize(cached) / (1024**2):.1f} MiB)")
            DRAFT_LINK.parent.mkdir(parents=True, exist_ok=True)
            if DRAFT_LINK.is_symlink() or DRAFT_LINK.exists():
                DRAFT_LINK.unlink()
            DRAFT_LINK.symlink_to(cached)
            print(f"Symlinked {DRAFT_LINK} -> {cached}")
            return

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    chosen_repo = None
    chosen_file = None

    if override_repo and override_file:
        chosen_repo, chosen_file = override_repo, override_file
    else:
        repos = [override_repo] if override_repo else CANDIDATE_REPOS
        for repo in repos:
            try:
                files = api.list_repo_files(repo_id=repo, token=False)
                picked = override_file if (override_file and override_file in files) else pick_gguf_file(files)
                if picked:
                    chosen_repo, chosen_file = repo, picked
                    break
            except Exception as exc:
                print(f"Skipping {repo}: {exc}")

    if not chosen_repo or not chosen_file:
        raise RuntimeError(f"Could not find a Qwen3-0.6B GGUF in {CANDIDATE_REPOS}")

    print(f"Downloading {chosen_repo}/{chosen_file} (token=False)...")
    t0 = time.time()
    path = hf_hub_download(repo_id=chosen_repo, filename=chosen_file, token=False)
    dt = time.time() - t0
    size_mb = os.path.getsize(path) / (1024**2)
    print(f"Downloaded to {path} ({size_mb:.1f} MiB in {dt:.1f}s)")

    DRAFT_LINK.parent.mkdir(parents=True, exist_ok=True)
    if DRAFT_LINK.is_symlink() or DRAFT_LINK.exists():
        DRAFT_LINK.unlink()
    DRAFT_LINK.symlink_to(path)
    print(f"Symlinked {DRAFT_LINK} -> {path}")


if __name__ == "__main__":
    main()

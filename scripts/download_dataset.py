#!/usr/bin/env python3
"""
Download v42 dataset from HuggingFace.

Downloads:
  - Chengheng/gui-dataset-win11react-v42-500 (raw screenshots + scenes)
  - Chengheng/webos-grounding-clean-v2 (cleaned training parquet)

Both go to <repo-root>/data/win11react_v42_500/.

Usage:
    python3 scripts/download_dataset.py [--raw-only | --clean-only]
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_RAW   = "Chengheng/gui-dataset-win11react-v42-500"
REPO_CLEAN = "Chengheng/webos-grounding-clean-v2"
TARGET_DIR = Path(__file__).resolve().parents[1] / "data" / "win11react_v42_500"


def download_raw():
    """Raw screenshots + scene metadata."""
    print(f"Downloading raw dataset {REPO_RAW} -> {TARGET_DIR}")
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_RAW,
        repo_type="dataset",
        local_dir=str(TARGET_DIR),
        local_dir_use_symlinks=False,
    )
    print(f"Done: {TARGET_DIR}")


def download_clean():
    """Cleaned training parquet."""
    clean_dir = TARGET_DIR / "clean_v2"
    print(f"Downloading clean parquet {REPO_CLEAN} -> {clean_dir}")
    clean_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_CLEAN,
        repo_type="dataset",
        local_dir=str(clean_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Done: {clean_dir}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--raw-only", action="store_true", help="only raw screenshots")
    group.add_argument("--clean-only", action="store_true", help="only clean parquet")
    args = parser.parse_args()

    if not os.environ.get("HF_TOKEN"):
        print("Warning: HF_TOKEN not set; public-only download.")

    if args.clean_only:
        download_clean()
    elif args.raw_only:
        download_raw()
    else:
        download_raw()
        download_clean()
    print("\nAll done.")


if __name__ == "__main__":
    main()

"""Download the FPTE checkpoints from Hugging Face into used_models/.

Usage:
    python download_models.py           # skip files that are already present
    python download_models.py --force   # re-download everything
"""

from __future__ import annotations

import argparse

from huggingface_hub import hf_hub_download

from fpte_paths import MODELS_DIR

HF_REPO_ID = "ll4ma-lab/fpte"
MODEL_FILENAMES = ("cvae.pt", "evaluator.pt")


def download_models(force: bool = False) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename in MODEL_FILENAMES:
        target = MODELS_DIR / filename
        if target.exists() and not force:
            print(f"{target} already present, skipping")
            continue
        path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename, local_dir=MODELS_DIR)
        print(f"Downloaded {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    download_models(force=parser.parse_args().force)


if __name__ == "__main__":
    main()

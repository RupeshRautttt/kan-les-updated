"""Download the Kannada Lens models into the Hugging Face cache.

Usage:
    python scripts/fetch_models.py            # both models
    python scripts/fetch_models.py ocr        # handwriting OCR only
    python scripts/fetch_models.py translation

The Hugging Face token is read from HF_TOKEN (see .env). It is never printed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

OCR_MODEL = os.getenv("KANNADA_LENS_OCR_MODEL", "bodhan-ai/indic-ocr")
MT_MODEL = os.getenv("KANNADA_LENS_MT_MODEL", "facebook/nllb-200-distilled-600M")

OCR_FILES = [
    "*.py",
    "*.json",
    "*.jinja",
    "schemas/*",
    "weights/layout/*",
    "weights/ocr/*",
]
MT_FILES = ["*.json", "*.model", "*.bin", "*.safetensors", "*.txt"]


def _token() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")


def fetch(repo: str, allow: list[str], label: str) -> Path:
    print(f"-> {label}: {repo}", flush=True)
    path = snapshot_download(
        repo_id=repo,
        allow_patterns=allow,
        token=_token(),
        max_workers=4,
    )
    print(f"  done: {path}", flush=True)
    return Path(path)


def main() -> int:
    which = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()
    if not _token():
        print("HF_TOKEN is not set. Put it in .env next to app.py.", file=sys.stderr)
        return 2
    if which in ("all", "ocr", "handwriting"):
        fetch(OCR_MODEL, OCR_FILES, "handwriting OCR")
    if which in ("all", "translation", "mt"):
        fetch(MT_MODEL, MT_FILES, "kannada to english")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

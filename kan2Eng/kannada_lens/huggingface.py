"""Hugging Face authentication helpers that never expose the token value."""
from __future__ import annotations

import os
from pathlib import Path


def hf_token() -> str | None:
    """Read the token from the environment or the project's .env file."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    return token.strip() or None if token else None


def auth_kwargs() -> dict[str, str]:
    """Return explicit loader authentication when a supported token is set."""
    token = hf_token()
    return {"token": token} if token else {}


def token_is_configured() -> bool:
    return bool(hf_token())


def model_directory(repo_id: str, allow_patterns: list[str] | None = None) -> Path:
    """Resolve a model snapshot, downloading it on first use.

    Raises a readable error for the two failures people actually hit: no token
    and a gated repository the account has not been granted access to.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise RuntimeError("huggingface_hub is not installed.") from exc

    token = hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing. Put it in .env next to app.py, then restart."
        )
    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=allow_patterns,
                token=token,
            )
        )
    except Exception as exc:  # noqa: BLE001 - re-raised with a useful hint
        message = str(exc)
        if "403" in message or "gated" in message.lower() or "401" in message:
            raise RuntimeError(
                f"Access to {repo_id} was refused. Open the model page on "
                "huggingface.co, accept its license with the same account that "
                "owns HF_TOKEN, then restart the app."
            ) from exc
        raise RuntimeError(f"Could not download {repo_id}: {message}") from exc

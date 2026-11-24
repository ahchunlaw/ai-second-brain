from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv


def load_settings() -> tuple[str, str]:
    """Load local .env settings and return (api_key, model_name)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if not api_key or api_key == "replace_me":
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your key."
        )
    return api_key, model


def read_guidelines(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Guidelines file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"Guidelines file is empty: {path}")
    return text

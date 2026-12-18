"""Where the Hub is and who is calling: `~/.prime/config.json` and the environment,
the environment first."""

import json
import os
from pathlib import Path
from typing import Any, Dict

DEFAULT_BASE_URL = "https://api.primeintellect.ai"


def strip_api_v1(url: str) -> str:
    return url.rstrip("/").removesuffix("/api/v1")


def _from_file() -> Dict[str, Any]:
    try:
        config = json.loads((Path.home() / ".prime" / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def api_key() -> str:
    return os.getenv("PRIME_API_KEY") or str(_from_file().get("api_key") or "")


def base_url() -> str:
    url = (
        os.getenv("PRIME_API_BASE_URL")
        or os.getenv("PRIME_BASE_URL")
        or str(_from_file().get("base_url") or DEFAULT_BASE_URL)
    )
    return strip_api_v1(url)

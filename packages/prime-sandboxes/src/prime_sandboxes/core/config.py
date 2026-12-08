"""Lightweight configuration for SDK packages."""

import json
import os
import re
import warnings
from pathlib import Path
from typing import Optional


class Config:
    """Minimal configuration class for SDK packages.

    Reads from ~/.prime/config.json and environment variables.
    This is a simplified version that doesn't write configs.
    """

    DEFAULT_BASE_URL: str = "https://api.primeintellect.ai"

    def __init__(self) -> None:
        self.config_dir = Path.home() / ".prime"
        self.config_file = self.config_dir / "config.json"
        self.environments_dir = self.config_dir / "environments"
        self._context_name: Optional[str] = None
        self._context_keys: set[str] = set()
        self._load_config()
        self._load_context()

    def _load_config(self) -> None:
        """Load configuration from file.

        A corrupt file only fails when its api_key is actually needed (see ``api_key``).
        """
        self.config = {}
        self._config_error: Optional[str] = None
        if not self.config_file.exists():
            return
        try:
            config_data = json.loads(self.config_file.read_text())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
            self._config_error = f"Config file {self.config_file} is invalid or unreadable: {e}."
        else:
            if isinstance(config_data, dict):
                self.config = config_data
            else:
                self._config_error = (
                    f"Config file {self.config_file} is invalid: expected a JSON object."
                )
        if self._config_error:
            warnings.warn(f"{self._config_error} Ignoring it.", stacklevel=3)

    def _load_context(self) -> None:
        """Overlay the profile selected by the Prime CLI for this process."""
        context = os.getenv("PRIME_CONTEXT")
        if not context:
            return

        self._context_name = context
        if context.casefold() == "production":
            overlay = {
                "base_url": self.DEFAULT_BASE_URL,
                "team_id": None,
                "team_name": None,
                "team_role": None,
            }
            self.config.update(overlay)
            self._context_keys.update(overlay.keys())
            return

        if re.fullmatch(r"[a-zA-Z0-9_-]+", context) is None:
            raise ValueError(f"Invalid context name: {context!r}")

        environment_file = self.environments_dir / f"{context}.json"
        if not environment_file.exists():
            raise ValueError(f"Context file not found: {environment_file}")
        try:
            environment_config = json.loads(environment_file.read_text())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
            raise ValueError(f"Failed to load context '{context}': {e}") from e
        if not isinstance(environment_config, dict):
            raise ValueError(f"Invalid context '{context}': expected a JSON object")
        self.config.update(environment_config)
        self._context_keys.update(environment_config.keys())

    @staticmethod
    def _strip_api_v1(url: str) -> str:
        return url.rstrip("/").removesuffix("/api/v1")

    @property
    def api_key(self) -> str:
        """Get API key with precedence: env > file > empty."""
        env_key = os.getenv("PRIME_API_KEY")
        if env_key:
            return env_key
        if self._config_error and "api_key" not in self.config:
            raise ValueError(
                f"{self._config_error} Fix or remove it, or run 'prime login' to recreate it."
            )
        return self.config.get("api_key", "")

    @property
    def api_key_source(self) -> str:
        """Describe where the active API key came from."""
        if os.getenv("PRIME_API_KEY"):
            return "PRIME_API_KEY env var"
        if self.config.get("api_key"):
            if self._context_name and "api_key" in self._context_keys:
                return f"PRIME_CONTEXT={self._context_name}"
            return str(self.config_file)
        return "none"

    @property
    def team_id(self) -> Optional[str]:
        """Get team ID with precedence: env > file > None.

        An explicitly empty PRIME_TEAM_ID means personal scope: it must not
        fall back to the file's team, and must never leak onto the wire as
        ``teamId: ""``.
        """
        team_id = os.getenv("PRIME_TEAM_ID")
        if team_id is not None:
            return team_id or None
        return self.config.get("team_id") or None

    @property
    def team_id_source(self) -> Optional[str]:
        """Describe where the active team_id came from, if any."""
        team_id = os.getenv("PRIME_TEAM_ID")
        if team_id is not None:
            return "PRIME_TEAM_ID env var" if team_id else None
        if self.config.get("team_id"):
            if self._context_name and "team_id" in self._context_keys:
                return f"PRIME_CONTEXT={self._context_name}"
            return str(self.config_file)
        return None

    @property
    def user_id(self) -> Optional[str]:
        """Get user ID with precedence: env > file > None."""
        user_id = os.getenv("PRIME_USER_ID")
        if user_id is not None:
            return user_id
        return self.config.get("user_id") or None

    @property
    def base_url(self) -> str:
        """Get API base URL with precedence: env > file > default."""
        env_val = os.getenv("PRIME_API_BASE_URL") or os.getenv("PRIME_BASE_URL")
        if env_val:
            return self._strip_api_v1(env_val)
        return self._strip_api_v1(self.config.get("base_url", self.DEFAULT_BASE_URL))

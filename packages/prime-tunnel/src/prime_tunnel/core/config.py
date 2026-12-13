import json
import os
import re
from pathlib import Path
from typing import Optional


class Config:
    """Minimal configuration class for Prime Tunnel SDK.

    Reads from ~/.prime/config.json and environment variables.
    This is a simplified version that doesn't write configs.
    """

    DEFAULT_BASE_URL: str = "https://api.primeintellect.ai"
    DEFAULT_FRONTEND_URL: str = "https://app.primeintellect.ai"

    def __init__(self) -> None:
        self.config_dir = Path.home() / ".prime"
        self.config_file = self.config_dir / "config.json"
        self.environments_dir = self.config_dir / "environments"
        self._load_config()
        self._load_context()

    def _load_config(self) -> None:
        """Load configuration from file."""
        if self.config_file.exists():
            try:
                config_data = json.loads(self.config_file.read_text())
                self.config = config_data if isinstance(config_data, dict) else {}
            except (json.JSONDecodeError, IOError):
                self.config = {}
        else:
            self.config = {}

    def _load_context(self) -> None:
        """Overlay the profile selected by the Prime CLI for this process."""
        context = os.getenv("PRIME_CONTEXT")
        if not context:
            return

        if context.casefold() == "production":
            self.config.update(
                {
                    "base_url": self.DEFAULT_BASE_URL,
                    "team_id": None,
                    "team_name": None,
                    "team_role": None,
                }
            )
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

    @staticmethod
    def _strip_api_v1(url: str) -> str:
        return url.rstrip("/").removesuffix("/api/v1")

    @property
    def api_key(self) -> str:
        """Get API key with precedence: env > file > empty."""
        return os.getenv("PRIME_API_KEY") or self.config.get("api_key", "")

    @property
    def team_id(self) -> Optional[str]:
        """Get team ID with precedence: env > file > None."""
        team_id = os.getenv("PRIME_TEAM_ID")
        if team_id is not None:
            return team_id
        return self.config.get("team_id") or None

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

    @property
    def frontend_url(self) -> str:
        """Get platform (web app) URL with precedence: env > file > default."""
        env_val = os.getenv("PRIME_FRONTEND_URL")
        if env_val:
            return env_val.rstrip("/")
        return (self.config.get("frontend_url") or self.DEFAULT_FRONTEND_URL).rstrip("/")

    @property
    def bin_dir(self) -> Path:
        """Directory for binary files (frpc)."""
        path = self.config_dir / "bin"
        path.mkdir(parents=True, exist_ok=True)
        return path

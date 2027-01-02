from pathlib import Path
from typing import Callable

import pytest
from fake_task_hub import API, FakeHub
from prime_cli.hub import HubClient


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Never the developer's own ~/.prime, key or patience."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    for name in ("PRIME_API_KEY", "PRIME_API_BASE_URL", "PRIME_BASE_URL", "PRIME_DPOP_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("prime_cli.hub.http.time.sleep", lambda _: None)
    monkeypatch.setattr("prime_cli.hub.uploads.time.sleep", lambda _: None)


@pytest.fixture
def hub() -> FakeHub:
    return FakeHub()


@pytest.fixture
def client(hub):
    with HubClient(api_key="test-key", base_url=API, transport=hub.transport) as made:
        yield made


@pytest.fixture
def make_task(tmp_path) -> Callable[..., Path]:
    def make(folder: str, *, name: str = "", text: str = "Do it.\n") -> Path:
        root = tmp_path / folder
        (root / "environment").mkdir(parents=True)
        (root / "tests").mkdir()
        declared = f'[task]\nname = "{name}"\n' if name else ""
        (root / "task.toml").write_text(f'version = "1.0"\n{declared}')
        (root / "instruction.md").write_text(text)
        (root / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
        (root / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
        (root / "tests" / "test.sh").chmod(0o755)
        return root

    return make

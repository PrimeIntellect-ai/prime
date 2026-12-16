import json
from pathlib import Path
from typing import Any

import pytest
from prime_cli.commands import rl
from prime_cli.core import APIError
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {"PRIME_DISABLE_VERSION_CHECK": "1", "COLUMNS": "200"}
CHECK_CONFIG = rl._check_config  # before conftest's autouse fixture stubs it


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _run(status: str, error: str | None = None, **extra: Any) -> dict[str, Any]:
    return {
        **extra,
        "id": "r1",
        "userId": "u1",
        "status": status,
        "errorMessage": error,
        "createdAt": "2026-12-16T00:00:00Z",
        "updatedAt": "2026-12-16T00:00:00Z",
    }


@pytest.fixture
def launch(monkeypatch, tmp_path: Path):
    """Launch rl.toml against a mocked HTTP client whose GET of the run
    returns `polls` in turn, the last one repeated."""
    from prime_cli.api.training import HostedTrainingRunResponse

    monkeypatch.setattr(rl, "_check_config", CHECK_CONFIG)
    monkeypatch.setattr(
        "prime_cli.api.training.HostedTrainingClient.create_run",
        lambda self, payload: HostedTrainingRunResponse(run_id="r1", token_value="t"),
    )
    clock = _Clock()
    monkeypatch.setattr(rl.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(rl.time, "sleep", clock.sleep)
    cfg = tmp_path / "rl.toml"
    cfg.write_text('mode = "rl"\n[model]\nname = "Qwen/Qwen3-0.6B"\n')
    gets: list[str] = []

    def invoke(polls: list[Any], *args: str):
        def get(self, path, **kwargs):
            gets.append(path)
            poll = polls[min(len(gets), len(polls)) - 1]
            if isinstance(poll, Exception):
                raise poll
            return {"run": poll}

        monkeypatch.setattr("prime_cli.core.client.APIClient.get", get)
        result = runner.invoke(app, ["train", str(cfg), "-y", *args], env=TEST_ENV)
        return result, gets

    return invoke


def test_rejected_config_prints_the_cluster_error_and_exits_1(launch) -> None:
    message = "prime-rl lays this config out on 8 GPUs (trainer 8, inference 0) but ..."
    result, gets = launch([_run("CREATING"), _run("FAILED", message)])
    assert result.exit_code == 1, result.output
    assert gets == ["/rft/runs/r1", "/rft/runs/r1"]
    assert f"Run r1 didn't start: {message}" in result.output
    assert "prime train validate" in result.output
    assert "Monitor run at" not in result.output


def test_a_failure_without_a_reason_says_where_to_look(launch) -> None:
    result, _ = launch([_run("FAILED", None)])
    assert result.exit_code == 1, result.output
    assert "Run r1 didn't start: the cluster stopped it without giving a reason." in result.output
    assert "prime train logs r1" in result.output


def test_rejected_config_json(launch) -> None:
    result, _ = launch([_run("FAILED", "bad [model]")], "-o", "json")
    assert result.exit_code == 1, result.output
    assert json.loads(result.output)["run"] == {
        "runId": "r1",
        "status": "FAILED",
        "configCheck": "rejected",
        "errorMessage": "bad [model]",
    }


def test_accepted_config_exits_0_with_monitor_url(launch) -> None:
    result, _ = launch([_run("PENDING"), APIError("HTTP 503"), _run("RUNNING")])
    assert result.exit_code == 0, result.output
    assert "Dispatched hosted run r1" in result.output
    assert "Config accepted by the cluster (status RUNNING)" in result.output
    assert "Monitor run at" in result.output


def test_creating_run_past_config_stage_is_accepted(launch) -> None:
    result, gets = launch(
        [
            _run("CREATING", stage=None),
            _run("CREATING", stage="PreparingConfiguration"),
            _run("CREATING", stage="DownloadingModel"),
        ],
        "-o",
        "json",
    )
    assert result.exit_code == 0, result.output
    assert len(gets) == 3
    run = json.loads(result.output)["run"]
    assert (run["status"], run["configCheck"]) == ("CREATING", "accepted")


def test_queued_run_stops_waiting(launch) -> None:
    result, _ = launch([_run("QUEUED")], "-o", "json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["run"]["configCheck"] == "queued"


def test_timeout_says_the_check_is_still_running(launch) -> None:
    result, gets = launch([_run("CREATING")])
    assert result.exit_code == 0, result.output
    assert len(gets) == rl.CONFIG_CHECK_MAX_SECONDS // rl.CONFIG_CHECK_POLL_SECONDS
    assert "still checking the config after 5 minutes" in result.output
    assert "prime train get r1" in result.output
    assert "Monitor run at" in result.output


def test_no_wait_skips_the_check(launch) -> None:
    result, gets = launch([_run("CREATING")], "--no-wait", "-o", "json")
    assert result.exit_code == 0, result.output
    assert gets == []
    assert json.loads(result.output)["run"] == {"runId": "r1"}

import json
import re
from pathlib import Path
from typing import Any

import pytest
from prime_cli.core import APIError, NotFoundError, ValidationError
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {"PRIME_DISABLE_VERSION_CHECK": "1"}


def test_train_help_promotes_config_run_path() -> None:
    result = runner.invoke(app, ["train", "--help"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "prime train [OPTIONS] CONFIG_PATH... [ARGS]... | COMMAND [ARGS]..." in result.output
    assert "Launch and manage Hosted Training runs." in result.output
    assert "TOML config files to launch as" in result.output
    assert "logs" in result.output
    assert "request" in result.output
    # Retired with shared LoRA training: both only knew the LoRA schema.
    assert not re.search(r"^│\s+(init|configs)\s", result.output, re.M)


@pytest.mark.parametrize(
    "args",
    [
        ["train", "--help"],
        ["train", "validate", "--help"],
        ["train", "run", "--help"],
        ["train", "config", "--help"],
        ["train", "config", "get", "--help"],
        ["train", "config", "set", "--help"],
        ["rl", "--help"],
    ],
)
def test_train_help_renders_under_rich_markup_mode(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Typer >= 0.25 defaults rich_markup_mode to "rich", where an unescaped
    # `[/...]` token in help text raises rich.errors.MarkupError.
    import typer.main

    cmd = typer.main.get_command(app)

    def _force_rich(command: Any) -> None:
        if hasattr(command, "rich_markup_mode"):
            monkeypatch.setattr(command, "rich_markup_mode", "rich")
        for sub in getattr(command, "commands", {}).values():
            _force_rich(sub)

    _force_rich(cmd)
    from click.testing import CliRunner as ClickCliRunner

    result = ClickCliRunner().invoke(cmd, args, env=TEST_ENV)

    assert result.exit_code == 0, result.exception or result.output


def test_rl_alias_is_hidden_from_root_help() -> None:
    result = runner.invoke(app, ["--help"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "Launch and manage Hosted Training runs." in result.output
    assert "Deprecated alias for `prime train`." not in result.output


def _mock_discovery(monkeypatch) -> None:
    from prime_cli.api.training import AvailableFFTModelsResponse, AvailableGpuTypesResponse

    monkeypatch.setenv("PRIME_API_KEY", "test-key")
    monkeypatch.setattr(
        "prime_cli.api.training.HostedTrainingClient.list_available_gpu_types",
        lambda self, team_id=None, **_: AvailableGpuTypesResponse(),
    )
    monkeypatch.setattr(
        "prime_cli.api.training.HostedTrainingClient.get_available_fft",
        lambda self, team_id=None, **_: AvailableFFTModelsResponse(),
    )


def test_rl_alias_still_works_with_deprecation_warning(monkeypatch) -> None:
    _mock_discovery(monkeypatch)

    result = runner.invoke(app, ["rl", "gpus"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert (
        "[DEPRECATED] The 'rl' command is deprecated. Use 'prime train' instead."
    ) in result.output


def test_rl_alias_warning_uses_stderr_for_json_output(monkeypatch) -> None:
    _mock_discovery(monkeypatch)

    result = runner.invoke(app, ["rl", "gpus", "--output", "json"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert (
        "[DEPRECATED] The 'rl' command is deprecated. Use 'prime train' instead."
    ) in result.stderr
    assert "[DEPRECATED]" not in result.stdout
    json.loads(result.stdout)


_LORA_CONFIG = """\
model = "Qwen/Qwen3.5-0.8B"
max_steps = 100

[[env]]
id = "primeintellect/reverse-text"
"""


def test_train_rejects_lora_config_without_dispatch(monkeypatch, tmp_path: Path) -> None:
    """Shared LoRA no longer accepts runs, so a LoRA-shaped config fails
    locally with a pointer to prime-rl configs instead of reaching the
    dedicated endpoint and coming back as a validator 422."""
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    for body in (_LORA_CONFIG, 'model = "Qwen/Qwen3-0.6B"\n'):
        cfg.write_text(body)
        result = runner.invoke(app, ["train", str(cfg), "-y"], env=TEST_ENV)
        assert result.exit_code == 1, body
        assert "shared LoRA training config" in result.output
        assert "prime-rl" in result.output
    assert captured == []


def test_train_rl_config_dispatches_without_deployment_block(monkeypatch, tmp_path: Path) -> None:
    """The same prime-rl config runs locally and hosted: an unset
    [deployment] falls through to prime-rl's own default sizing."""
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(
        'mode = "rl"\nname = "my-run"\ntype = "full_finetune"\nmax_steps = 20\n\n'
        '[model]\nname = "Qwen/Qwen3-0.6B"\n\n[orchestrator]\n'
    )
    result = runner.invoke(app, ["train", str(cfg), "-y", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["run"]["runId"] == "r1"
    assert len(captured) == 1
    assert "deployment" not in captured[0]["config"]
    assert "mode" not in captured[0]
    # The CLI's own keys name the run and stay out of the config prime-rl reads.
    assert captured[0]["name"] == "my-run"
    assert not {"name", "type", "mode"} & set(captured[0]["config"])


def test_train_reports_missing_and_invalid_config(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    result = runner.invoke(app, ["train", str(tmp_path / "nope.toml"), "-y"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "Config file not found" in result.output

    cfg = tmp_path / "rl.toml"
    cfg.write_text("[model\n")
    result = runner.invoke(app, ["train", str(cfg), "-y"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "Invalid TOML" in result.output
    assert captured == []


def test_train_request_submits_model_request(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def mock_post(self: Any, endpoint: str, json: dict[str, Any] | None = None, **_: Any) -> dict:
        captured["endpoint"] = endpoint
        captured["json"] = json
        return {"message": "Request submitted"}

    monkeypatch.setattr("prime_cli.client.APIClient.post", mock_post)

    result = runner.invoke(
        app,
        ["train", "request"],
        input="openai/gpt-oss-120b, meta-llama/Llama-4\nSFT distillation\n",
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "Request submitted" in result.output
    assert captured["endpoint"] == "/feedback"
    payload = captured["json"]
    assert payload["category"] == "feature"
    assert payload["run_id"] is None
    assert payload["cli_version"]
    assert payload["message"] == (
        "Hosted Training model request\n\n"
        "Models:\nopenai/gpt-oss-120b, meta-llama/Llama-4\n\n"
        "Context:\nSFT distillation"
    )


def _fake_run_payload(status: str, run_id: str = "run-1") -> dict[str, Any]:
    return {
        "id": run_id,
        "userId": "user-1",
        "status": status,
        "createdAt": "2026-08-25T00:00:00Z",
        "updatedAt": "2026-08-25T00:00:00Z",
    }


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("│┃").split("│" if "│" in line else "┃")]


@pytest.mark.parametrize(
    ("command", "flag", "mine"),
    [("list", [], True), ("list", ["--mine"], True), ("ls", ["--all-users"], False)],
)
def test_train_list_requests_user_scope(monkeypatch, command, flag, mine) -> None:
    def mock_get(self, endpoint, params=None, timeout=None):
        assert endpoint == "/rft/runs"
        expected = {"team_id": "selected-team", "page": 2, "limit": 10}
        if mine:
            expected["mine"] = "true"
        assert params == expected
        return {"runs": [], "total": 0}

    monkeypatch.setattr("prime_cli.core.client.APIClient.get", mock_get)
    result = runner.invoke(
        app,
        ["train", command, "--team", "selected-team", "--page", "2", "--num", "10", *flag],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("flag", "expected_run", "expected_total"),
    [([], "own-run", 1), (["--all-users"], "teammate-run", 2)],
)
def test_train_list_legacy_scope_before_pagination(
    monkeypatch, flag, expected_run, expected_total
) -> None:
    def mock_get(self, endpoint, params=None, timeout=None):
        if endpoint == "/user/whoami":
            assert not flag
            return {"data": {"id": "user-1"}}
        assert endpoint == "/rft/runs"
        return {
            "runs": [
                _fake_run_payload("RUNNING", run_id="own-run"),
                {
                    **_fake_run_payload("RUNNING", run_id="teammate-run"),
                    "userId": "user-2",
                    "createdAt": "2026-08-26T00:00:00Z",
                },
            ]
        }

    monkeypatch.setattr("prime_cli.core.client.APIClient.get", mock_get)
    result = runner.invoke(
        app,
        ["train", "list", "--num", "1", "-o", "json", *flag],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "PRIME_USER_ID": "user-2"},
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert [run["id"] for run in payload["runs"]] == [expected_run]
    assert payload["total"] == expected_total


def test_train_list_shows_gpu_count(monkeypatch) -> None:
    runs = [
        {**_fake_run_payload("RUNNING", run_id="run-gpu"), "gpuCount": 16},
        _fake_run_payload("COMPLETED", run_id="run-legacy"),
    ]

    def mock_get(self, endpoint, params=None, timeout=None):
        assert endpoint == "/rft/runs"
        return {"runs": runs, "total": len(runs)}

    monkeypatch.setattr("prime_cli.core.client.APIClient.get", mock_get)

    result = runner.invoke(
        app,
        ["train", "list"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    header = next(cells for line in lines if (cells := _table_cells(line))[:1] == ["ID"])
    gpus = {
        cells[0]: cells[header.index("GPUs")]
        for line in lines
        if (cells := _table_cells(line))[:1] and cells[0].startswith("run-")
    }
    assert gpus == {"run-gpu": "16", "run-legacy": "-"}


def _mock_list_runs(monkeypatch, runs: list[dict[str, Any]]) -> None:
    def mock_get(self, endpoint, params=None, timeout=None):
        assert endpoint == "/rft/runs"
        return {"runs": runs, "total": len(runs)}

    monkeypatch.setattr("prime_cli.core.client.APIClient.get", mock_get)


def test_train_list_shows_name_column_after_id(monkeypatch) -> None:
    _mock_list_runs(
        monkeypatch,
        [
            {**_fake_run_payload("RUNNING", run_id="run-named"), "name": "renametest"},
            {**_fake_run_payload("RUNNING", run_id="run-long"), "name": "x" * 40},
            {**_fake_run_payload("RUNNING", run_id="run-markup"), "name": "[bold]sweep[/bold]"},
            _fake_run_payload("COMPLETED", run_id="run-unnamed"),
        ],
    )

    result = runner.invoke(
        app,
        ["train", "list"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    header = next(cells for line in lines if (cells := _table_cells(line))[:1] == ["ID"])
    assert header[:3] == ["ID", "Name", "Status"]
    names = {
        cells[0]: cells[1]
        for line in lines
        if (cells := _table_cells(line))[:1] and cells[0].startswith("run-")
    }
    assert names == {
        "run-named": "renametest",
        "run-long": "x" * 23 + "…",
        "run-markup": "[bold]sweep[/bold]",
        "run-unnamed": "-",
    }


INJECTED_NAME = "ok\n  Status: COMPLETED\tx\r\ny"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (INJECTED_NAME, "ok Status: COMPLETED x y"),
        ("a\u2028b\u2029c\u0085d\x00e\x1bf", "a b c d e f"),
        ("  spaced   out  ", "spaced out"),
    ],
)
def test_single_line_collapses_control_characters(raw, expected) -> None:
    from prime_cli.commands.rl import _single_line

    assert _single_line(raw) == expected


def test_train_list_keeps_names_with_line_breaks_on_one_line(monkeypatch) -> None:
    _mock_list_runs(
        monkeypatch,
        [
            {**_fake_run_payload("RUNNING", run_id="run-injected"), "name": "ok\n Status:\tX\r\ny"},
            _fake_run_payload("FAILED", run_id="run-next"),
        ],
    )

    result = runner.invoke(
        app,
        ["train", "list"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    rows = [
        cells
        for line in result.output.splitlines()
        if (cells := _table_cells(line))[:1] and cells[0].startswith("run-")
    ]
    assert [(cells[0], cells[1], cells[2]) for cells in rows] == [
        ("run-injected", "ok Status: X y", "RUNNING"),
        ("run-next", "-", "FAILED"),
    ]
    # One table line per run: no continuation line carrying a fake status.
    assert sum("Status: X" in line for line in result.output.splitlines()) == 1


def test_train_get_keeps_names_with_line_breaks_on_one_line(monkeypatch) -> None:
    from prime_cli.api.rl import RLRun

    run = RLRun.model_validate({**_fake_run_payload("RUNNING"), "name": INJECTED_NAME})
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )

    result = runner.invoke(app, ["train", "get", "run-1"], env={**TEST_ENV, "COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert lines[1] == "Name: ok Status: COMPLETED x y"
    assert [line for line in lines if line.startswith("Status:")] == ["Status: RUNNING"]


def test_train_list_json_includes_name(monkeypatch) -> None:
    _mock_list_runs(
        monkeypatch,
        [
            {**_fake_run_payload("RUNNING", run_id="run-named"), "name": "renametest"},
            _fake_run_payload("COMPLETED", run_id="run-unnamed"),
        ],
    )

    result = runner.invoke(
        app,
        ["train", "list", "-o", "json"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    runs = json.loads(result.output)["runs"]
    assert [(r["id"], r["name"]) for r in runs] == [
        ("run-named", "renametest"),
        ("run-unnamed", None),
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("renametest", "Name: renametest"), (None, "Name: -"), ("[red]x[/red]", "Name: [red]x[/red]")],
)
def test_train_get_shows_name(monkeypatch, name, expected) -> None:
    from prime_cli.api.rl import RLRun

    run = RLRun.model_validate({**_fake_run_payload("RUNNING"), "name": name})
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )

    result = runner.invoke(app, ["train", "get", "run-1"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert lines[1] == expected
    assert lines[2].startswith("Status:")


def test_train_get_json_includes_name(monkeypatch) -> None:
    from prime_cli.api.rl import RLRun

    run = RLRun.model_validate({**_fake_run_payload("RUNNING"), "name": "renametest"})
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )

    result = runner.invoke(app, ["train", "get", "run-1", "-o", "json"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["run"]["name"] == "renametest"


STOP_PROMPT = "Are you sure you want to stop run run-1?"


def _mock_stop(monkeypatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((method, endpoint))
        return {"run": _fake_run_payload("STOPPED")}

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    return calls


@pytest.mark.parametrize("flag", ["--yes", "-y", "--force", "-f"])
def test_train_stop_skip_flags_stop_without_prompting(monkeypatch, flag) -> None:
    calls = _mock_stop(monkeypatch)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", flag],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert STOP_PROMPT not in result.output
    assert "stopped successfully" in result.output
    assert calls == [("PUT", "/rft/runs/run-1/stop")]


@pytest.mark.parametrize(
    ("answer", "stopped"),
    [("y\n", True), ("n\n", False), ("\n", False)],
)
def test_train_stop_prompts_without_skip_flag(monkeypatch, answer, stopped) -> None:
    calls = _mock_stop(monkeypatch)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1"],
        input=answer,
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert f"{STOP_PROMPT} [y/N]" in result.output
    if stopped:
        assert "stopped successfully" in result.output
        assert calls == [("PUT", "/rft/runs/run-1/stop")]
    else:
        assert "Cancelled." in result.output
        assert calls == []


@pytest.mark.parametrize(
    ("args", "answer", "warned", "deleted"),
    [
        ([], "y\n", True, True),
        ([], "n\n", True, False),
        (["--force"], None, False, True),
    ],
)
def test_train_delete_warns_about_checkpoints_before_prompting(
    monkeypatch, args, answer, warned, deleted
) -> None:
    calls: list[tuple[str, str]] = []

    def mock_request(self: Any, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((method, endpoint))
        return {}

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)

    result = runner.invoke(
        app,
        ["train", "delete", "run-1", *args],
        input=answer,
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    warning = output.find("This also deletes the checkpoints in the run's storage.")
    prompt = output.find("permanently delete run run-1?")
    if warned:
        assert 0 <= warning < prompt
    else:
        assert warning == prompt == -1
    assert calls == ([("DELETE", "/rft/runs/run-1")] if deleted else [])


def test_train_stop_help_lists_yes_flag() -> None:
    result = runner.invoke(app, ["train", "stop", "--help"], env={**TEST_ENV, "COLUMNS": "120"})

    assert result.exit_code == 0, result.output
    # CI forces color, and Rich styles option names, so strip ANSI codes first.
    plain = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", result.output)
    assert re.search(r"--yes\s+-y\s+Skip confirmation", plain)


def test_train_stop_returns_immediately_when_already_terminal(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((method, endpoint))
        return {"run": _fake_run_payload("STOPPED")}

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "stopped successfully" in result.output
    assert calls == [("PUT", "/rft/runs/run-1/stop")], (
        "a stop that already returns a terminal status should not poll at all"
    )


def test_train_stop_polls_until_terminal(monkeypatch) -> None:
    statuses = iter(["RUNNING", "RUNNING", "STOPPED"])
    calls: list[tuple[str, str]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((method, endpoint))
        return {"run": _fake_run_payload(next(statuses))}

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    # Poll loop now runs against a real monotonic deadline (so a stalled
    # request can't push the total wait past the advertised cap) - shrink
    # the interval instead of faking time.sleep away, or the deadline
    # check would busy-loop for real wall-clock seconds with no delay.
    monkeypatch.setattr("prime_cli.commands.rl.HOSTED_TRAINING_STOP_POLL_SECONDS", 0.01)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "stopped successfully" in result.output
    assert calls == [
        ("PUT", "/rft/runs/run-1/stop"),
        ("GET", "/rft/runs/run-1"),
        ("GET", "/rft/runs/run-1"),
    ]


def test_train_stop_gives_up_after_max_polls(monkeypatch) -> None:
    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        return {"run": _fake_run_payload("RUNNING")}

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    monkeypatch.setattr("prime_cli.commands.rl.HOSTED_TRAINING_STOP_POLL_SECONDS", 0.01)
    monkeypatch.setattr("prime_cli.commands.rl.HOSTED_TRAINING_STOP_MAX_POLLS", 2)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "did not reach a terminal state" in result.output


def test_train_stop_reports_non_stopped_terminal_status_accurately(monkeypatch) -> None:
    """A run that transitions to FAILED/COMPLETED while stop is polling
    was not actively stopped - the CLI must not claim success."""
    statuses = iter(["RUNNING", "FAILED"])

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        return {"run": _fake_run_payload(next(statuses))}

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    monkeypatch.setattr("prime_cli.commands.rl.HOSTED_TRAINING_STOP_POLL_SECONDS", 0.01)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    normalized_output = " ".join(result.output.split())

    assert result.exit_code == 0, result.output
    assert "stopped successfully" not in normalized_output
    assert "was not actively stopped" in normalized_output
    assert "FAILED" in normalized_output


def test_train_stop_survives_a_stalled_poll_request(monkeypatch) -> None:
    """A poll request that itself times out (deadline enforced at the
    transport level) must not be reported as a failed stop - stop_run
    already succeeded before polling started."""
    from prime_cli.core import APITimeoutError

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        if method == "PUT":
            return {"run": _fake_run_payload("RUNNING")}
        raise APITimeoutError("Request timed out")

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    monkeypatch.setattr("prime_cli.commands.rl.HOSTED_TRAINING_STOP_POLL_SECONDS", 0.01)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "did not reach a terminal state" in result.output
    assert "Error:" not in result.output


def test_train_stop_survives_any_poll_api_error(monkeypatch) -> None:
    """Not just timeouts - any APIError on a follow-up status poll (a
    transient connection failure, a 5xx, ...) is inconclusive about the
    stop, not a failed stop, since stop_run already succeeded."""
    from prime_cli.core import APIError

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        if method == "PUT":
            return {"run": _fake_run_payload("RUNNING")}
        raise APIError("Bad Gateway", status_code=502)

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    monkeypatch.setattr("prime_cli.commands.rl.HOSTED_TRAINING_STOP_POLL_SECONDS", 0.01)

    result = runner.invoke(
        app,
        ["train", "stop", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "did not reach a terminal state" in result.output
    assert "Error:" not in result.output


PAUSE_CONFLICT = "Run run-1 cannot pause: its image predates pause support."


@pytest.mark.parametrize(
    ("response", "exit_code", "expected_output"),
    [
        ({"runId": "run-1", "status": "PAUSING"}, 0, "Status: PAUSING"),
        (APIError(f"{PAUSE_CONFLICT}", status_code=409), 1, f"Error: {PAUSE_CONFLICT}"),
    ],
)
def test_train_pause(monkeypatch, response, exit_code, expected_output) -> None:
    calls: list[tuple[str, str]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((method, endpoint))
        if isinstance(response, APIError):
            raise response
        return response

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)

    result = runner.invoke(
        app,
        ["train", "pause", "run-1", "--force"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == exit_code, result.output
    assert expected_output in result.output
    assert calls == [("POST", "/training/runs/run-1/pause")]


def _mock_rename(monkeypatch, response: Any) -> list[tuple[str, str, Any]]:
    calls: list[tuple[str, str, Any]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((method, endpoint, json))
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    return calls


def test_train_rename(monkeypatch) -> None:
    calls = _mock_rename(monkeypatch, {"run": {**_fake_run_payload("RUNNING"), "name": "new"}})

    result = runner.invoke(
        app,
        ["train", "rename", "run-1", "  new  "],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert "Run run-1 renamed" in result.output
    assert "Name: new" in result.output
    assert calls == [("PATCH", "/rft/runs/run-1", {"name": "new"})]


def test_train_rename_json_output(monkeypatch) -> None:
    _mock_rename(monkeypatch, {"run": {**_fake_run_payload("RUNNING"), "name": "new"}})

    result = runner.invoke(
        app,
        ["train", "rename", "run-1", "new", "-o", "json"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    run = json.loads(result.output)["run"]
    assert (run["id"], run["name"]) == ("run-1", "new")


@pytest.mark.parametrize(
    ("error", "expected_output"),
    [
        (NotFoundError("Run run-1 not found", status_code=404), "Error: Run run-1 not found"),
        (
            APIError("You don't have access to this run", status_code=403),
            "Error: You don't have access to this run",
        ),
        (
            ValidationError(
                [
                    {
                        "loc": ["body", "name"],
                        "msg": "String should have at most 255 characters",
                    }
                ]
            ),
            "name: String should have at most 255 characters",
        ),
    ],
)
def test_train_rename_reports_api_errors(monkeypatch, error, expected_output) -> None:
    _mock_rename(monkeypatch, error)

    result = runner.invoke(
        app,
        ["train", "rename", "run-1", "new"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 1, result.output
    assert expected_output in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("name", "expected_output"),
    [
        ("", "Run name cannot be empty"),
        ("   ", "Run name cannot be empty"),
        ("x" * 256, "Run name must be at most 255 characters (got 256)"),
        ("ok\n  Status: COMPLETED", "cannot contain line breaks"),
        ("a\tb", "cannot contain line breaks"),
        ("a\u2028b", "cannot contain line breaks"),
    ],
)
def test_train_rename_validates_name_locally(monkeypatch, name, expected_output) -> None:
    calls = _mock_rename(monkeypatch, {"run": _fake_run_payload("RUNNING")})

    result = runner.invoke(
        app,
        ["train", "rename", "run-1", name],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 1, result.output
    assert expected_output in result.output
    assert calls == []


def test_train_rename_accepts_max_length_name(monkeypatch) -> None:
    name = "x" * 255
    calls = _mock_rename(monkeypatch, {"run": {**_fake_run_payload("RUNNING"), "name": name}})

    result = runner.invoke(
        app,
        ["train", "rename", "run-1", name],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    assert calls == [("PATCH", "/rft/runs/run-1", {"name": name})]


RESUME_CONFLICT = "Run run-1 is RUNNING; only a PAUSED run can be resumed."


@pytest.mark.parametrize(
    ("response", "exit_code", "expected_output"),
    [
        ({"runId": "run-2", "tokenValue": "t"}, 0, "Dispatched hosted run run-2"),
        (APIError(f"{RESUME_CONFLICT}", status_code=409), 1, f"Error: {RESUME_CONFLICT}"),
    ],
)
def test_train_resume(monkeypatch, response, exit_code, expected_output) -> None:
    calls: list[tuple[str, str, Any]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((method, endpoint, json))
        if isinstance(response, APIError):
            raise response
        return response

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)

    result = runner.invoke(
        app,
        [
            "train",
            "resume",
            "run-1",
            "-e",
            "WANDB_API_KEY=wandb-key",
            "--gpu-type",
            "B200_180GB",
            "-y",
        ],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == exit_code, result.output
    assert expected_output in result.output
    # A failed resume may also look up GPU capacity to explain the error.
    assert [c for c in calls if c[0] == "POST"] == [
        (
            "POST",
            "/training/runs/run-1/resume",
            {"gpuType": "B200_180GB", "wandbApiKey": "wandb-key"},
        )
    ]


_FFT_BODY = (
    'mode = "rl"\n\n'
    '[model]\nname = "Qwen/Qwen3-0.6B"\n\n[deployment]\nnum_train_gpus = 1\nnum_infer_gpus = 1\n'
)


def _capture_fft_dispatch(monkeypatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    def fake_create_run(self, payload):
        captured.append(payload)
        from prime_cli.api.training import HostedTrainingRunResponse

        return HostedTrainingRunResponse(run_id="r1", token_value="t")

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.create_run", fake_create_run)
    return captured


def test_train_dispatches_a_merged_config_stack(monkeypatch, tmp_path: Path) -> None:
    """A prime-rl `@ a.toml @ b.toml` stack pastes as-is and ships merged,
    with each file's env files resolved next to it."""
    captured = _capture_fft_dispatch(monkeypatch)
    (tmp_path / "model").mkdir()
    (tmp_path / "data").mkdir()
    model = tmp_path / "model" / "rl.toml"
    model.write_text('env_files = ["secrets.env"]\n' + _FFT_BODY)
    (tmp_path / "model" / "secrets.env").write_text("WANDB_API_KEY=wandb-key\n")
    data = tmp_path / "data" / "swe.toml"
    data.write_text("[deployment]\nnum_infer_gpus = 2\n[orchestrator]\nbatch_size = 8\n")

    result = runner.invoke(
        app, ["train", "@", str(model), "@", str(data), "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0]["config"] == {
        "model": {"name": "Qwen/Qwen3-0.6B"},
        "deployment": {"num_train_gpus": 1, "num_infer_gpus": 2},
        "orchestrator": {"batch_size": 8},
    }
    assert captured[0]["wandbApiKey"] == "wandb-key"

    sft = tmp_path / "sft.toml"
    sft.write_text('mode = "sft"\n')
    result = runner.invoke(app, ["train", str(model), str(sft), "-y"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "conflicting modes" in result.output
    assert len(captured) == 1


def test_train_volume_flag_and_toml_key_reach_the_fft_payload(monkeypatch, tmp_path: Path) -> None:
    _mock_volumes(monkeypatch, [_vol("my-ckpts"), _vol("from-toml")])
    captured = _capture_fft_dispatch(monkeypatch)  # after _mock_volumes: last create_run patch wins
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)
    result = runner.invoke(
        app, ["train", str(cfg), "--volume", "my-ckpts", "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    cfg.write_text('volume = "from-toml"\n' + _FFT_BODY)
    result = runner.invoke(app, ["train", str(cfg), "-y", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output

    assert [p.get("volume") for p in captured] == ["my-ckpts", "from-toml"]
    assert "volume" not in captured[1]["config"]


def _vol(name: str, status: str = "RUNNING"):
    from prime_cli.api.training import Volume

    return Volume(name=name, size="1Ti", status=status, clusterId="c", namespace="n", pvcName="p")


def _mock_volumes(monkeypatch, existing, created_status="RUNNING", create_error=None):
    """Patch volume + dispatch calls. Returns (creates, dispatched)."""
    from prime_cli.api.training import HostedTrainingRunResponse
    from prime_cli.client import APIError

    state = {"vols": list(existing)}
    creates: list[tuple[str, str]] = []
    dispatched: list[dict[str, Any]] = []

    def create_volume(self, name, size, team_id=None):
        creates.append((name, size))
        if create_error:
            raise APIError(create_error)
        v = _vol(name, "PENDING")
        state["vols"].append(_vol(name, created_status))
        return v

    def create_run(self, payload):
        dispatched.append(payload)
        return HostedTrainingRunResponse(run_id="r1", token_value="t")

    p = "prime_cli.api.training.HostedTrainingClient."
    monkeypatch.setattr(p + "list_volumes", lambda self, team_id=None, **_: list(state["vols"]))
    monkeypatch.setattr(p + "create_volume", create_volume)
    monkeypatch.setattr(p + "create_run", create_run)
    monkeypatch.setattr("prime_cli.commands.rl.time.sleep", lambda s: None)
    return creates, dispatched


def _run_volume(tmp_path: Path, *extra: str, toml_extra: str = ""):
    cfg = tmp_path / "rl.toml"
    cfg.write_text(
        toml_extra + '[model]\nname = "Qwen/Qwen3-0.6B"\n\n'
        "[deployment]\nnum_train_gpus = 1\nnum_infer_gpus = 1\n"
    )
    return runner.invoke(app, ["train", str(cfg), "--volume", "ckpts", "-y", *extra], env=TEST_ENV)


def test_train_resume_from_never_creates_a_volume(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [])

    result = _run_volume(tmp_path, "--resume-from", "paused-1", "-o", "json")

    assert result.exit_code == 0, result.output
    assert creates == []
    assert [(p["resumeFrom"], p["volume"]) for p in dispatched] == [("paused-1", "ckpts")]


@pytest.mark.parametrize("resume_from", ["", "  "])
def test_train_resume_from_rejects_an_empty_id(monkeypatch, tmp_path: Path, resume_from) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app, ["train", str(cfg), "--resume-from", resume_from, "-y"], env=TEST_ENV
    )

    assert result.exit_code == 1, result.output
    assert "--resume-from needs a run ID." in result.output
    assert captured == []


def test_train_resume_from_with_resume_step_sends_both_fields(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app,
        ["train", str(cfg), "--resume-from", " run-1 ", "--resume-step", "40", "-y"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert captured[0]["resumeFrom"] == "run-1"
    assert captured[0]["resumeStep"] == 40
    assert "initFrom" not in captured[0]


def test_train_resume_step_requires_resume_from(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(app, ["train", str(cfg), "--resume-step", "40", "-y"], env=TEST_ENV)

    assert result.exit_code == 1, result.output
    assert "--resume-step requires --resume-from." in result.output
    assert captured == []


def test_train_init_from_and_init_step_sends_init_from_object(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app,
        ["train", str(cfg), "--init-from", " sft-run-1 ", "--init-step", "100", "-y"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert captured[0]["initFrom"] == {"runId": "sft-run-1", "step": 100}
    assert "resumeFrom" not in captured[0]
    assert "resumeStep" not in captured[0]


@pytest.mark.parametrize(
    "flags,expected",
    [
        (["--init-from", "sft-1"], "--init-from and --init-step must be passed together."),
        (["--init-step", "10"], "--init-from and --init-step must be passed together."),
        (["--init-from", "  ", "--init-step", "10"], "--init-from needs a run ID."),
        (
            ["--resume-from", "r1", "--init-from", "sft-1", "--init-step", "10"],
            "--init-from and --resume-from are mutually exclusive.",
        ),
    ],
)
def test_train_init_from_validation(
    monkeypatch, tmp_path: Path, flags: list[str], expected: str
) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(app, ["train", str(cfg), *flags, "-y"], env=TEST_ENV)

    assert result.exit_code == 1, result.output
    assert expected in result.output
    assert captured == []


def test_train_resume_from_a_pausing_run_shows_the_detail(monkeypatch, tmp_path: Path) -> None:
    detail = "Run paused-1 is PAUSING; only a paused run can be resumed."

    def create_run(self, payload):
        raise APIError(f"{detail}", status_code=400)

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.create_run", create_run)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app,
        ["train", str(cfg), "--resume-from", "paused-1", "-y"],
        env={**TEST_ENV, "COLUMNS": "200"},
    )

    assert result.exit_code == 1, result.output
    assert result.output.splitlines() == [
        f"Error: {detail}",
        "Tip: a run resumes once `prime train get paused-1` shows PAUSED",
    ]


def test_train_volume_exists_does_not_create(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [_vol("ckpts")])
    assert _run_volume(tmp_path).exit_code == 0
    assert creates == [] and len(dispatched) == 1


def test_train_missing_volume_is_created_then_dispatched(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [])
    result = _run_volume(tmp_path)
    assert result.exit_code == 0, result.output
    assert "Volume 'ckpts' doesn't exist, creating it (5Ti)" in result.output
    assert creates == [("ckpts", "5Ti")] and len(dispatched) == 1


def test_train_volume_create_failure_exits_without_dispatch(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [], create_error="no cluster assigned")
    result = _run_volume(tmp_path)
    assert result.exit_code == 1 and "no cluster assigned" in result.output
    assert len(creates) == 1 and dispatched == []


def test_train_volume_failed_status_exits_without_dispatch(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [], created_status="FAILED")
    result = _run_volume(tmp_path)
    assert result.exit_code == 1 and "FAILED" in result.output
    assert dispatched == []


def test_train_existing_deploying_volume_is_not_recreated(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [_vol("ckpts", "DEPLOYING")])
    assert _run_volume(tmp_path).exit_code == 0
    assert creates == [] and len(dispatched) == 1


def test_train_volume_size_flag_and_toml_key_set_the_created_size(
    monkeypatch, tmp_path: Path
) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [])
    result = _run_volume(tmp_path, "--volume-size", "500Gi")
    assert result.exit_code == 0, result.output
    assert "creating it (500Gi)" in result.output
    assert creates == [("ckpts", "500Gi")]
    # The TOML key works too, and never reaches the prime-rl config.
    creates, dispatched = _mock_volumes(monkeypatch, [])
    result = _run_volume(tmp_path, toml_extra='volume_size = "2Ti"\n')
    assert result.exit_code == 0, result.output
    assert creates == [("ckpts", "2Ti")]
    assert "volume_size" not in str(dispatched[0])


def test_train_volume_size_is_ignored_for_an_existing_volume(monkeypatch, tmp_path: Path) -> None:
    creates, dispatched = _mock_volumes(monkeypatch, [_vol("ckpts")])
    result = _run_volume(tmp_path, "--volume-size", "5Ti")
    assert result.exit_code == 0, result.output
    assert creates == [] and len(dispatched) == 1
    assert "already exists (1Ti); --volume-size 5Ti is ignored" in result.output


def test_train_volume_size_needs_volume(tmp_path: Path) -> None:
    cfg = tmp_path / "rl.toml"
    cfg.write_text(
        '[model]\nname = "Qwen/Qwen3-0.6B"\n\n'
        "[deployment]\nnum_train_gpus = 1\nnum_infer_gpus = 1\n"
    )
    result = runner.invoke(app, ["train", str(cfg), "--volume-size", "1Ti", "-y"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "--volume-size" in result.output and "needs" in result.output


def test_train_ref_flag_and_toml_key_reach_the_fft_payload(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)
    result = runner.invoke(
        app, ["train", str(cfg), "--ref", "feat/my-branch", "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["run"]["sourceRef"] == "feat/my-branch"

    cfg.write_text('source_ref = "from-toml"\n' + _FFT_BODY)
    result = runner.invoke(app, ["train", str(cfg), "-y", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output

    # CLI flag wins over the TOML key.
    result = runner.invoke(
        app, ["train", str(cfg), "--ref", "abc123", "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output

    assert [p.get("sourceRef") for p in captured] == ["feat/my-branch", "from-toml", "abc123"]
    assert all("source_ref" not in p["config"] for p in captured)


def test_train_pr_flag_resolves_head_sha_and_conflicts_with_ref(
    monkeypatch, tmp_path: Path
) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    sha = "0123456789abcdef0123456789abcdef01234567"
    seen: list[int] = []

    def fake_resolve(pr_number: int) -> str:
        seen.append(pr_number)
        return sha

    monkeypatch.setattr("prime_cli.commands.rl.resolve_pull_request_head", fake_resolve)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)
    result = runner.invoke(app, ["train", str(cfg), "--pr", "42", "-y", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert seen == [42]
    assert captured[0]["sourceRef"] == sha
    # --output json must stay pure JSON: no "Resolved PR" line on stdout.
    assert json.loads(result.output)["run"]["sourceRef"] == sha

    # Table mode shows the resolved sha once, in the build banner, with the
    # PR it came from.
    result = runner.invoke(app, ["train", str(cfg), "--pr", "42", "-y"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert f"Source ref: {sha} (PR #42)" in result.output
    assert result.output.count(sha) == 1

    # A run that fails a local check never reaches GitHub.
    def never(pr_number: int) -> str:
        raise AssertionError("resolved a PR for a dispatch that fails locally")

    monkeypatch.setattr("prime_cli.commands.rl.resolve_pull_request_head", never)
    result = runner.invoke(
        app, ["train", str(cfg), "--pr", "42", "-e", "FOO=bar", "-y"], env=TEST_ENV
    )
    assert result.exit_code == 1
    assert "secret(s): FOO" in result.output
    monkeypatch.setattr("prime_cli.commands.rl.resolve_pull_request_head", fake_resolve)

    result = runner.invoke(
        app, ["train", str(cfg), "--pr", "42", "--ref", "main", "-y"], env=TEST_ENV
    )
    assert result.exit_code == 1
    assert "mutually exclusive" in result.output
    assert len(captured) == 2  # the json + table dispatches above, nothing since


def test_train_help_hides_source_overlay_flags() -> None:
    # --ref / --pr are restricted (granted per team on the platform): they
    # still parse (see the payload tests above) but must not appear in the
    # public help panel.
    result = runner.invoke(app, ["train", "--help"], env=TEST_ENV)
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert not re.search(r"--(ref|pr)(?![\w-])", text), text
    assert "sourceRef access" not in text


def test_train_ref_shape_is_checked_before_dispatch(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)
    for bad in (
        "pull/42/head",
        "refs/heads/x",
        "",
        "a b",
        "feat/../main",
        "feat//x",
        "feat/.hidden",
        "-x",
        "x.lock",
        "feat/x.lock/y",  # any component ending in .lock, not just the last
        "feat/x.",  # trailing dot
        "a" * 201,
    ):
        result = runner.invoke(app, ["train", str(cfg), "--ref", bad, "-y"], env=TEST_ENV)
        assert result.exit_code == 1, bad
        assert "--ref" in result.output, bad
    # The TOML key gets the same check, named by its origin.
    cfg.write_text('source_ref = "pull/42/head"\n' + _FFT_BODY)
    result = runner.invoke(app, ["train", str(cfg), "-y"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "source_ref in" in result.output and "--pr" in result.output
    assert captured == []

    # An empty --ref no longer slips past the --pr exclusivity check.
    result = runner.invoke(app, ["train", str(cfg), "--ref", "", "--pr", "42", "-y"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "mutually exclusive" in result.output


def test_source_ref_check_keeps_valid_git_refs() -> None:
    # Dots and `.lock`-like text are fine wherever git allows them; the
    # check must only reject what git-check-ref-format rejects.
    from prime_cli.commands.rl import _source_ref_error

    for ok in (
        "main",
        "v1.2.3",
        "feat/my.branch",
        "release/1.0.lockfile",
        "lock/x",
        "0123456789abcdef0123456789abcdef01234567",
        "a" * 200,
    ):
        assert _source_ref_error(ok) is None, ok


def test_train_source_overlay_reaches_the_sft_payload(monkeypatch, tmp_path: Path) -> None:
    # SFT shares the dedicated-run dispatch with full-FT, so --ref / --pr
    # are forwarded there too (never silently dropped).
    captured = _capture_fft_dispatch(monkeypatch)
    sha = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setattr("prime_cli.commands.rl.resolve_pull_request_head", lambda pr_number: sha)
    cfg = tmp_path / "sft.toml"
    sft = '[model]\nname = "Qwen/Qwen3-0.6B"\n\n[data]\nname = "/volume/datasets/x"\n'
    cfg.write_text(sft)
    result = runner.invoke(
        app, ["train", str(cfg), "--ref", "feat/x", "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["train", str(cfg), "--pr", "42", "-y", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert [(p["mode"], p["sourceRef"]) for p in captured] == [("sft", "feat/x"), ("sft", sha)]


def _gh_pull(monkeypatch, status: int = 200, body: Any = None, headers: dict | None = None):
    """Fake the one GitHub call resolve_pull_request_head makes; returns the
    request headers it was sent so tests can assert on auth."""
    import httpx

    sent: dict[str, Any] = {}

    def fake_get(url, headers=None, timeout=None):
        sent.update(headers or {})
        return httpx.Response(
            status, json=body, headers=headers_ or {}, request=httpx.Request("GET", url)
        )

    headers_ = headers
    monkeypatch.setattr("prime_cli.api.training.httpx.get", fake_get)
    return sent


def _pull_body(sha: str = "a" * 40, repo: str = "PrimeIntellect-ai/prime-rl", **extra) -> dict:
    return {"head": {"sha": sha, "repo": {"full_name": repo}}, **extra}


def test_resolve_pull_request_head_refuses_a_merged_pr(monkeypatch) -> None:
    import pytest
    from prime_cli.api.training import resolve_pull_request_head
    from prime_cli.core import APIError

    _gh_pull(monkeypatch, body=_pull_body(merged=True, merge_commit_sha="b" * 40))
    with pytest.raises(APIError, match=r"already merged.*--ref main.*" + "b" * 40):
        resolve_pull_request_head(7)

    # `merged: false` on an open PR resolves as before.
    _gh_pull(monkeypatch, body=_pull_body(merged=False))
    assert resolve_pull_request_head(7) == "a" * 40


def test_resolve_pull_request_head_sends_a_github_token_when_set(monkeypatch) -> None:
    from prime_cli.api.training import resolve_pull_request_head

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    sent = _gh_pull(monkeypatch, body=_pull_body())
    resolve_pull_request_head(7)
    assert "Authorization" not in sent

    monkeypatch.setenv("GH_TOKEN", "ghp_x")
    sent = _gh_pull(monkeypatch, body=_pull_body())
    resolve_pull_request_head(7)
    assert sent["Authorization"] == "Bearer ghp_x"

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_y")  # GITHUB_TOKEN wins over GH_TOKEN
    sent = _gh_pull(monkeypatch, body=_pull_body())
    resolve_pull_request_head(7)
    assert sent["Authorization"] == "Bearer ghp_y"


def test_resolve_pull_request_head_error_mapping(monkeypatch) -> None:
    import pytest
    from prime_cli.api.training import resolve_pull_request_head
    from prime_cli.core import APIError

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    cases = [
        (404, {}, {}, r"not found"),
        (429, {}, {}, r"rate limit.*GITHUB_TOKEN"),
        (403, {"x-ratelimit-remaining": "0"}, {}, r"rate limit"),
        (403, {"retry-after": "60"}, {}, r"rate limit"),
        # A secondary limit may carry neither header (GitHub documents both
        # as optional); the error body is then the only signal.
        (
            403,
            {"x-ratelimit-remaining": "57"},
            {"message": "You have exceeded a secondary rate limit. Please wait a few minutes."},
            r"rate limit",
        ),
        (
            403,
            {},
            {"message": "You have triggered an abuse detection mechanism. Please wait."},
            r"rate limit",
        ),
        (
            403,
            {},
            {
                "message": "Forbidden",
                "documentation_url": "https://docs.github.com/rest/overview/"
                "rate-limits-for-the-rest-api#about-secondary-rate-limits",
            },
            r"rate limit",
        ),
        # A 403 that isn't a quota is a refusal, reported with GitHub's reason.
        (403, {}, {"message": "Resource protected by organization SAML"}, r"refused.*SAML"),
        (403, {}, "not an object", r"refused"),
        (500, {}, {}, r"HTTP 500"),
        (200, {}, {"nope": True}, r"Unexpected GitHub response"),
        (200, {}, _pull_body(sha=""), r"no head commit sha"),
    ]
    for status, resp_headers, body, pattern in cases:
        _gh_pull(monkeypatch, status=status, body=body, headers=resp_headers)
        with pytest.raises(APIError, match=pattern):
            resolve_pull_request_head(7)

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_y")
    _gh_pull(monkeypatch, status=403, body={}, headers={"x-ratelimit-remaining": "0"})
    with pytest.raises(APIError, match=r"rate limit") as err:
        resolve_pull_request_head(7)
    assert "GITHUB_TOKEN" not in str(err.value)  # hint only when no token is set

    def boom(url, headers=None, timeout=None):
        import httpx

        raise httpx.ConnectError("refused")

    monkeypatch.setattr("prime_cli.api.training.httpx.get", boom)
    with pytest.raises(APIError, match=r"Could not reach GitHub"):
        resolve_pull_request_head(7)


def test_resolve_pull_request_head_rejects_forks(monkeypatch) -> None:
    import pytest
    from prime_cli.api.training import resolve_pull_request_head
    from prime_cli.core import APIError

    _gh_pull(monkeypatch, body=_pull_body(sha="f" * 40, repo="someone/prime-rl"))
    with pytest.raises(APIError, match=r"fork"):
        resolve_pull_request_head(7)

    # A deleted fork leaves `head.repo` null: still a fork, never a crash.
    _gh_pull(monkeypatch, body={"head": {"sha": "f" * 40, "repo": None}})
    with pytest.raises(APIError, match=r"fork \(unknown\)"):
        resolve_pull_request_head(7)

    _gh_pull(monkeypatch, body=_pull_body())
    assert resolve_pull_request_head(7) == "a" * 40


def test_train_get_prints_the_dedicated_runs_cluster(monkeypatch) -> None:
    """Dedicated runs carry their cluster as primeClusterId (rftClusterId
    is NULL on those rows); the get table must show it, not stay silent."""
    from prime_cli.api.rl import RLRun

    run = RLRun.model_validate(
        {
            "id": "kuvz6ncuc5qzezo3uk3afrur",
            "userId": "user-1",
            "status": "RUNNING",
            "kind": "DEDICATED_FULL_FT",
            "primeClusterId": "ccl9wyl7n0002f2dn0g0x3p0q",
            "rftClusterId": "",
            "createdAt": "2026-05-17T00:00:00Z",
            "updatedAt": "2026-05-17T00:00:00Z",
        }
    )
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )

    result = runner.invoke(app, ["train", "get", "kuvz6ncuc5qzezo3uk3afrur"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "Cluster: ccl9wyl7n0002f2dn0g0x3p0q" in result.output


def test_train_get_prints_a_shared_runs_cluster(monkeypatch) -> None:
    from prime_cli.api.rl import RLRun

    run = RLRun.model_validate(
        {
            "id": "shared-run",
            "userId": "user-1",
            "status": "RUNNING",
            "kind": "SHARED_RFT_HOSTED",
            "rftClusterId": "oes1yd0lubfsku6iekofnoau",
            "createdAt": "2026-05-17T00:00:00Z",
            "updatedAt": "2026-05-17T00:00:00Z",
        }
    )
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )

    result = runner.invoke(app, ["train", "get", "shared-run"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "Cluster: oes1yd0lubfsku6iekofnoau" in result.output


@pytest.mark.parametrize(
    "resumed_from, expected",
    [
        ({"runId": "parent-run", "step": 120}, "Resumed from: run parent-run @ step 120"),
        ({"dir": "/data/ckpts/step_50"}, "Resumed from: /data/ckpts/step_50"),
        (None, None),
    ],
)
def test_train_get_prints_resumed_from(monkeypatch, resumed_from, expected) -> None:
    from prime_cli.api.rl import RLRun

    payload = _fake_run_payload("RUNNING")
    if resumed_from is not None:
        payload["resumedFrom"] = resumed_from
    run = RLRun.model_validate(payload)
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )

    result = runner.invoke(app, ["train", "get", "run-1"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    if expected:
        assert expected in result.output
    else:
        assert "Resumed from" not in result.output


def _run_with_restarts(monkeypatch, restarts):
    from prime_cli.api.rl import RLRun

    run = RLRun.model_validate(
        {
            "id": "restarted-run",
            "userId": "user-1",
            "status": "RUNNING",
            "kind": "DEDICATED_FULL_FT",
            "createdAt": "2026-11-06T17:00:00Z",
            "updatedAt": "2026-11-06T17:00:00Z",
            "restarts": restarts,
        }
    )
    monkeypatch.setattr(
        "prime_cli.commands.rl.RLClient.get_run", lambda self, run_id, timeout=None: run
    )


def _failure(minute, role="trainer", kind="FAILED", **exit_fields):
    return {
        "role": role,
        "index": 0,
        "kind": kind,
        "failedAt": f"2026-11-06T17:{minute:02d}:00",
        **exit_fields,
    }


RESTARTS = {
    "count": 4,
    "failures": [
        _failure(1, exitCode=3, exitReason="Error", exitMessage="old traceback"),
        _failure(2, role="inference", kind="DISRUPTED"),
        _failure(3, role="orchestrator", exitCode=137, exitReason="OOMKilled"),
        _failure(
            4,
            exitCode=1,
            exitReason="Error",
            exitMessage="\n".join(f"line {i}" for i in range(15)) + "\nRuntimeError: boom\n",
        ),
    ],
}


def test_train_get_lists_the_latest_restarts_and_the_last_failures_log(monkeypatch) -> None:
    _run_with_restarts(monkeypatch, RESTARTS)

    result = runner.invoke(app, ["train", "get", "restarted-run"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Restarted 4 times" in out
    latest = [
        "trainer 0 failed (exit 1)",
        "orchestrator 0 was OOM-killed (exit 137)",
        "inference 0 was taken away by the cluster",
    ]
    assert [out.index(line) for line in latest] == sorted(out.index(line) for line in latest)
    assert "trainer 0 failed (exit 3)" not in out
    assert "… 1 more (prime train get restarted-run --restarts)" in out
    assert "│ RuntimeError: boom" in out
    assert "│ line 6\n" in out and "│ line 5\n" not in out
    assert "old traceback" not in out


def test_train_get_restarts_lists_every_failure_with_its_log(monkeypatch) -> None:
    _run_with_restarts(monkeypatch, RESTARTS)

    result = runner.invoke(app, ["train", "get", "restarted-run", "--restarts"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "trainer 0 failed (exit 3)" in result.output
    assert "│ old traceback" in result.output
    assert "│ line 0" in result.output
    assert "more (prime train get" not in result.output


def test_train_get_strips_terminal_controls_from_restart_logs(monkeypatch) -> None:
    colored = (
        "\x1b[31mTraceback (most recent call last):\x1b[0m\n"
        "\x1b[2J\x1b[1;31mValueError: bad\x1b[0m\n"
    )
    failure = _failure(1, exitCode=1, exitReason="Error", exitMessage=colored)
    _run_with_restarts(monkeypatch, {"count": 1, "failures": [failure]})

    for args in ([], ["--restarts"]):
        result = runner.invoke(app, ["train", "get", "restarted-run", *args], env=TEST_ENV)

        assert result.exit_code == 0, result.output
        assert "\x1b" not in result.output
        assert "│ Traceback (most recent call last):" in result.output
        assert "│ ValueError: bad" in result.output


def test_train_get_shows_no_restarts_for_a_run_without_any(monkeypatch) -> None:
    for restarts in (None, {"count": 0, "failures": []}):
        _run_with_restarts(monkeypatch, restarts)

        result = runner.invoke(app, ["train", "get", "restarted-run"], env=TEST_ENV)

        assert result.exit_code == 0, result.output
        assert "Restarted" not in result.output


def test_train_get_json_keeps_the_restarts(monkeypatch) -> None:
    _run_with_restarts(monkeypatch, RESTARTS)

    result = runner.invoke(app, ["train", "get", "restarted-run", "-o", "json"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    restarts = json.loads(result.output)["run"]["restarts"]
    assert restarts["count"] == 4
    assert [f["role"] for f in restarts["failures"]] == [
        "trainer",
        "inference",
        "orchestrator",
        "trainer",
    ]
    assert restarts["failures"][2]["exit_reason"] == "OOMKilled"


# --- on-demand billed launch output -----------------------------------------
#
# The backend derives placement server-side, so the CLI echoes what the
# run costs from the create-response wire fields. These tests mock
# APIClient.post for /training/runs (the wire layer) rather than
# HostedTrainingClient.create_run, so the camelCase aliases are parsed by
# the real response model.

_BILLED_RESPONSE = {
    "runId": "run-priced",
    "tokenValue": "SECRET",
    "onDemand": True,
    "gpuType": "H100_80GB",
    "pricePerGpuHour": 1.5,
    "estimatedCostPerHour": 12.0,
    "isBeta": True,
}


def _mock_run_post(monkeypatch, response: dict[str, Any]) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def mock_post(self: Any, endpoint: str, json: dict[str, Any] | None = None, **_: Any) -> dict:
        captured["endpoint"] = endpoint
        captured["json"] = json
        return response

    monkeypatch.setattr("prime_cli.core.APIClient.post", mock_post)
    return captured


@pytest.mark.parametrize("is_beta", [True, False], ids=["beta", "stable"])
def test_train_fft_billed_dispatch_prints_price_and_beta_label(
    monkeypatch, tmp_path: Path, is_beta: bool
) -> None:
    _mock_run_post(monkeypatch, dict(_BILLED_RESPONSE, isBeta=is_beta))
    cfg = tmp_path / "fft.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app, ["train", str(cfg), "--yes"], env={**TEST_ENV, "PRIME_API_KEY": "test-key"}
    )

    assert result.exit_code == 0, result.output
    assert "Dispatched" in result.output
    assert "run-priced" in result.output
    assert "H100_80GB" in result.output
    assert "$1.50/GPU-hr" in result.output
    assert "~$12.00/hr" in result.output
    # Readiness wording: billable time starts at pod readiness.
    assert "Billing starts when the pods are ready" in result.output
    # The (beta) badge is server-driven and retires without a CLI release.
    if is_beta:
        assert "On-demand (beta)" in result.output
    else:
        assert "On-demand" in result.output
        assert "(beta)" not in result.output
    # The per-run token is bound into a k8s Secret server-side and must
    # never reach stdout.
    assert "SECRET" not in result.output


def test_train_fft_billed_json_keeps_cost_facts_and_hides_token(
    monkeypatch, tmp_path: Path
) -> None:
    _mock_run_post(monkeypatch, _BILLED_RESPONSE)
    cfg = tmp_path / "fft.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app,
        ["train", str(cfg), "--yes", "--output", "json"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key"},
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["run"] == {
        "runId": "run-priced",
        "onDemand": True,
        "gpuType": "H100_80GB",
        "pricePerGpuHour": 1.5,
        "estimatedCostPerHour": 12.0,
        "isBeta": True,
    }
    assert "tokenValue" not in data["run"]
    assert "SECRET" not in result.stdout


def test_train_fft_reserved_response_prints_no_billing_line(monkeypatch, tmp_path: Path) -> None:
    """A reserved run has no hourly rate — no billing line may be
    fabricated for it."""
    captured = _mock_run_post(monkeypatch, {"runId": "r1", "tokenValue": "t"})
    cfg = tmp_path / "fft.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app, ["train", str(cfg), "--yes"], env={**TEST_ENV, "PRIME_API_KEY": "test-key"}
    )

    assert result.exit_code == 0, result.output
    assert captured["endpoint"] == "/training/runs"
    assert "On-demand" not in result.output
    assert "GPU-hr" not in result.output


def test_train_fft_on_demand_false_with_null_costs_prints_no_billing_line(
    monkeypatch, tmp_path: Path
) -> None:
    """`onDemand: false` may carry null cost fields (older backends omit
    them entirely): must parse, exit 0, and print no billing line."""
    response = {
        "runId": "r1",
        "tokenValue": "t",
        "onDemand": False,
        "gpuType": None,
        "pricePerGpuHour": None,
        "estimatedCostPerHour": None,
        "isBeta": False,
    }
    _mock_run_post(monkeypatch, response)
    cfg = tmp_path / "fft.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app, ["train", str(cfg), "--yes"], env={**TEST_ENV, "PRIME_API_KEY": "test-key"}
    )

    assert result.exit_code == 0, result.output
    assert "On-demand" not in result.output


def test_train_fft_billed_zero_rate_is_visible(monkeypatch, tmp_path: Path) -> None:
    """A billed run at $0 is a real fact, not an unknown — it must render
    as $0.00 rather than being swallowed."""
    _mock_run_post(
        monkeypatch, dict(_BILLED_RESPONSE, pricePerGpuHour=0.0, estimatedCostPerHour=0.0)
    )
    cfg = tmp_path / "fft.toml"
    cfg.write_text(_FFT_BODY)

    result = runner.invoke(
        app, ["train", str(cfg), "--yes"], env={**TEST_ENV, "PRIME_API_KEY": "test-key"}
    )

    assert result.exit_code == 0, result.output
    assert "$0.00/GPU-hr" in result.output
    assert "~$0.00/hr" in result.output


def test_create_run_waits_out_a_cold_validator():
    """POST /training/runs validates through the rl-validator, which can take
    its full 60s when cold (ENG-6696); the 30s client default gave up first."""
    from unittest.mock import MagicMock

    from prime_cli.api.training import CREATE_RUN_TIMEOUT, HostedTrainingClient

    api = MagicMock()
    api.post.return_value = {"id": "r1"}
    try:
        HostedTrainingClient(api).create_run({"x": 1})
    except Exception:
        pass  # response model shape is not what's under test
    assert api.post.call_args.args == ("/training/runs",)
    timeout = api.post.call_args.kwargs["timeout"]
    assert timeout is CREATE_RUN_TIMEOUT
    # The read wait outlasts the validator; connecting still fails fast.
    assert timeout.read > 60 and timeout.connect == 10.0


# --- dispatch onto an at-capacity GPU type ---------------------------------

# Verbatim from platform `_pick_on_demand_cluster` (raised as HTTP 400).
_BACKEND_CAPACITY_ERROR = (
    "HTTP 400: gpu_type=B200_180GB is at capacity: this account has no reserved "
    "cluster with that GPU type, and there is no on-demand capacity for it right now. "
    "Contact support@primeintellect.ai for dedicated B200_180GB capacity, or pick a "
    "GPU type that `prime train gpus` does not list as at capacity."
)
_BACKEND_DETAIL = "this account has no reserved cluster with that GPU type"
_OSC8 = re.compile(r"\x1b\]8;[^;]*;([^\x1b]*)\x1b\\")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _mock_capacity_discovery(monkeypatch, *, reserved: tuple[str, ...] = ()) -> None:
    from prime_cli.api.training import AvailableFFTModelsResponse

    payload = {
        "clusters": [{"clusterId": "c", "clusterName": "n", "gpuType": g} for g in reserved],
        "onDemand": [
            {"gpuType": "H100_80GB", "pricePerGpuHour": 2.0, "availableNow": True},
            {"gpuType": "B200_180GB", "pricePerGpuHour": 5.0, "atCapacity": True},
        ],
    }
    monkeypatch.setattr(
        "prime_cli.api.training.HostedTrainingClient.get_available_fft",
        lambda self, team_id=None, **_: AvailableFFTModelsResponse.model_validate(payload),
    )


def _fail_create_run(monkeypatch, error: APIError) -> None:
    def create_run(self, payload):
        raise error

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.create_run", create_run)


def _dispatch_on(tmp_path: Path, gpu_type: str):
    cfg = tmp_path / "rl.toml"
    cfg.write_text(_FFT_BODY)
    return runner.invoke(
        app,
        ["train", str(cfg), "--gpu-type", gpu_type, "-y"],
        env={
            **TEST_ENV,
            "PRIME_API_KEY": "test-key",
            "PRIME_FRONTEND_URL": "https://frontend.test",
            "COLUMNS": "200",
        },
    )


def test_dispatch_on_at_capacity_gpu_replaces_exact_backend_message(
    monkeypatch, tmp_path: Path
) -> None:
    _mock_capacity_discovery(monkeypatch)
    _fail_create_run(monkeypatch, APIError(_BACKEND_CAPACITY_ERROR))

    from prime_cli.utils import get_console

    # rl.py builds its console at import, before CliRunner's env applies.
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        "prime_cli.commands.rl.console",
        get_console(force_terminal=True, color_system="standard", width=200),
    )

    result = _dispatch_on(tmp_path, "B200_180GB")

    assert result.exit_code == 1, result.output
    targets = [t for t in _OSC8.findall(result.output) if t]
    assert targets == ["https://frontend.test/dashboard/quotes"]
    plain = " ".join(_ANSI.sub("", _OSC8.sub("", result.output)).split())
    assert "B200_180GB is at capacity for Hosted Training right now." in plain
    assert "Need a GPU type that's at capacity? Request dedicated capacity" in plain
    assert "support@" not in result.output
    assert _BACKEND_DETAIL not in plain


def test_dispatch_error_on_available_gpu_keeps_backend_detail(monkeypatch, tmp_path: Path) -> None:
    _mock_capacity_discovery(monkeypatch)
    _fail_create_run(monkeypatch, APIError("bad config", status_code=400))

    result = _dispatch_on(tmp_path, "H100_80GB")

    assert result.exit_code == 1, result.output
    assert "Error: bad config" in result.output
    assert "at capacity" not in result.output


def test_dispatch_error_with_reserved_capacity_keeps_backend_detail(
    monkeypatch, tmp_path: Path
) -> None:
    """Pool capacity is irrelevant when the caller holds reserved B200s."""
    _mock_capacity_discovery(monkeypatch, reserved=("B200_180GB",))
    _fail_create_run(monkeypatch, APIError(_BACKEND_CAPACITY_ERROR))

    result = _dispatch_on(tmp_path, "B200_180GB")

    assert result.exit_code == 1, result.output
    assert _BACKEND_DETAIL in " ".join(result.output.split())
    assert "is at capacity for Hosted Training" not in result.output


def test_dispatch_auth_error_is_not_blamed_on_capacity(monkeypatch, tmp_path: Path) -> None:
    from prime_cli.core.client import UnauthorizedError

    _mock_capacity_discovery(monkeypatch)
    _fail_create_run(monkeypatch, UnauthorizedError("API key unauthorized."))

    result = _dispatch_on(tmp_path, "B200_180GB")

    assert result.exit_code == 1, result.output
    assert "unauthorized" in result.output.lower()
    assert "is at capacity" not in result.output


def test_dispatch_error_survives_failed_capacity_lookup(monkeypatch, tmp_path: Path) -> None:
    def broken_discovery(self, team_id=None):
        raise APIError("discovery down", status_code=500)

    monkeypatch.setattr(
        "prime_cli.api.training.HostedTrainingClient.get_available_fft", broken_discovery
    )
    _fail_create_run(monkeypatch, APIError(_BACKEND_CAPACITY_ERROR))

    result = _dispatch_on(tmp_path, "B200_180GB")

    assert result.exit_code == 1, result.output
    assert _BACKEND_DETAIL in " ".join(result.output.split())


def test_resume_on_at_capacity_gpu_explains(monkeypatch) -> None:
    _mock_capacity_discovery(monkeypatch)

    def resume_run(self, run_id, payload):
        raise APIError(_BACKEND_CAPACITY_ERROR)

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.resume_run", resume_run)

    result = runner.invoke(
        app,
        ["train", "resume", "run-1", "--gpu-type", "B200_180GB", "-y"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 1, result.output
    assert "B200_180GB is at capacity" in " ".join(result.output.split())


def test_resume_state_error_on_at_capacity_gpu_keeps_detail(monkeypatch) -> None:
    """A non-placement rejection stays actionable even when the GPU is at
    capacity: the backend detail is kept and the capacity state is a note."""
    _mock_capacity_discovery(monkeypatch)

    def resume_run(self, run_id, payload):
        raise APIError(f"{RESUME_CONFLICT}", status_code=409)

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.resume_run", resume_run)

    result = runner.invoke(
        app,
        ["train", "resume", "run-1", "--gpu-type", "B200_180GB", "-y"],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )

    assert result.exit_code == 1, result.output
    plain = " ".join(result.output.split())
    assert f"Error: {RESUME_CONFLICT}" in plain
    assert "Note: B200_180GB is also at capacity right now." in plain
    assert "is at capacity for Hosted Training" not in plain


def test_capacity_wording_without_at_capacity_is_not_replaced(monkeypatch, tmp_path: Path) -> None:
    """Detection is narrow: only "at capacity" marks the placement refusal,
    so the pre-ENG-8405 "No capacity available" wording keeps its detail."""
    _mock_capacity_discovery(monkeypatch)
    legacy = "No capacity available for gpu_type=B200_180GB: try another GPU type."
    _fail_create_run(monkeypatch, APIError(f"{legacy}", status_code=400))

    result = _dispatch_on(tmp_path, "B200_180GB")

    assert result.exit_code == 1, result.output
    plain = " ".join(result.output.split())
    assert f"Error: {legacy}" in plain
    assert "Note: B200_180GB is also at capacity right now." in plain


# --- cluster pinning (platform#8297) ----------------------------------------


def _pin_dispatch(tmp_path: Path, *args: str, toml_extra: str = ""):
    cfg = tmp_path / "rl.toml"
    cfg.write_text(toml_extra + _FFT_BODY)
    return runner.invoke(
        app,
        ["train", str(cfg), "-y", *args],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )


def test_train_cluster_id_flag_and_toml_key_reach_the_payload(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    assert _pin_dispatch(tmp_path, "--cluster-id", "c-flag", "-o", "json").exit_code == 0
    toml_pin = 'cluster_id = "c-toml"\n'
    assert _pin_dispatch(tmp_path, "-o", "json", toml_extra=toml_pin).exit_code == 0
    result = _pin_dispatch(tmp_path, "--cluster-id", "c-flag", "-o", "json", toml_extra=toml_pin)
    assert result.exit_code == 0, result.output
    assert _pin_dispatch(tmp_path, "-o", "json").exit_code == 0

    assert [p.get("clusterId") for p in captured] == ["c-flag", "c-toml", "c-flag", None]
    assert all("cluster_id" not in p["config"] for p in captured)


def test_train_cluster_id_is_sent_alongside_gpu_type(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    result = _pin_dispatch(tmp_path, "--cluster-id", "c1", "--gpu-type", "H100_80GB")

    assert result.exit_code == 0, result.output
    assert (captured[0]["clusterId"], captured[0]["gpuType"]) == ("c1", "H100_80GB")


@pytest.mark.parametrize(
    ("args", "toml_extra", "label"),
    [
        (["--cluster-id", ""], "", "--cluster-id"),
        (["--cluster-id", "c" * 65], "", "--cluster-id"),
        ([], 'cluster_id = ""\n', "cluster_id in"),
        ([], "cluster_id = 7\n", "cluster_id in"),
    ],
    ids=["empty-flag", "long-flag", "empty-toml", "non-string-toml"],
)
def test_train_invalid_cluster_id_fails_before_dispatch(
    monkeypatch, tmp_path: Path, args, toml_extra, label
) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    result = _pin_dispatch(tmp_path, *args, toml_extra=toml_extra)

    assert result.exit_code == 1, result.output
    assert label in result.output
    assert captured == []


def test_train_pinned_dispatch_prints_the_landed_cluster(monkeypatch, tmp_path: Path) -> None:
    _mock_run_post(monkeypatch, {"runId": "r1", "tokenValue": "t", "clusterId": "c1"})

    result = _pin_dispatch(tmp_path, "--cluster-id", "c1")

    assert result.exit_code == 0, result.output
    assert "Pinned to cluster c1" in result.output
    assert "Cluster: c1" in result.output
    assert "Warning" not in result.output


def test_train_unpinned_dispatch_still_shows_the_cluster(monkeypatch, tmp_path: Path) -> None:
    _mock_run_post(monkeypatch, {"runId": "r1", "tokenValue": "t", "clusterId": "auto-1"})

    result = _pin_dispatch(tmp_path)

    assert result.exit_code == 0, result.output
    assert "Cluster: auto-1" in result.output
    assert "Pinned" not in result.output


def test_train_dispatch_json_carries_cluster_id(monkeypatch, tmp_path: Path) -> None:
    _mock_run_post(monkeypatch, {"runId": "r1", "tokenValue": "t", "clusterId": "c1"})

    result = _pin_dispatch(tmp_path, "--cluster-id", "c1", "-o", "json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"run": {"runId": "r1", "clusterId": "c1"}}
    assert result.stderr == ""


def test_train_rejected_pin_shows_the_backend_detail(monkeypatch, tmp_path: Path) -> None:
    detail = "gpuType B200_180GB does not match cluster c1 (H100_80GB)."
    _fail_create_run(monkeypatch, APIError(f"{detail}", status_code=400))
    lookups: list[Any] = []
    monkeypatch.setattr(
        "prime_cli.api.training.HostedTrainingClient.get_available_fft",
        lambda self, team_id=None, **_: lookups.append(team_id),
    )

    result = _pin_dispatch(tmp_path, "--cluster-id", "c1", "--gpu-type", "B200_180GB")

    assert result.exit_code == 1, result.output
    lines = result.output.splitlines()
    assert f"Error: {detail}" in lines
    assert (
        "Only your team's dedicated clusters can be pinned; list them with `prime train gpus`."
        in " ".join(result.output.split())
    )
    assert "HTTP 400" not in result.output
    # The GPU-type capacity lookup would misattribute a rejected pin.
    assert lookups == []


# --- explicit on-demand placement (ENG-8952) ---------------------------------


def test_train_on_demand_flag_and_toml_key_send_placement(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)
    toml_on = "on_demand = true\n"

    assert _pin_dispatch(tmp_path, "--on-demand", "-o", "json").exit_code == 0
    assert _pin_dispatch(tmp_path, "-o", "json", toml_extra=toml_on).exit_code == 0
    assert _pin_dispatch(tmp_path, "-o", "json").exit_code == 0
    assert _pin_dispatch(tmp_path, "-o", "json", toml_extra="on_demand = false\n").exit_code == 0

    assert [p.get("placement") for p in captured] == ["on_demand", "on_demand", None, None]
    # Unset means the key is absent, so older backends see the same request.
    assert all("placement" not in p for p in captured[2:])
    assert all("on_demand" not in p["config"] for p in captured)


def test_train_on_demand_flag_wins_over_toml(monkeypatch, tmp_path: Path) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    off = _pin_dispatch(tmp_path, "--no-on-demand", "-o", "json", toml_extra="on_demand = true\n")
    on = _pin_dispatch(tmp_path, "--on-demand", "-o", "json", toml_extra="on_demand = false\n")

    assert off.exit_code == 0, off.output
    assert on.exit_code == 0, on.output
    assert [p.get("placement") for p in captured] == [None, "on_demand"]


@pytest.mark.parametrize("value", ['"yes"', "1"], ids=["string", "int"])
def test_train_non_bool_on_demand_in_toml_fails_before_dispatch(
    monkeypatch, tmp_path: Path, value
) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    result = _pin_dispatch(tmp_path, toml_extra=f"on_demand = {value}\n")

    assert result.exit_code == 1, result.output
    plain = " ".join(result.output.split())
    assert "on_demand in" in plain
    assert "must be true or false" in plain
    assert captured == []


@pytest.mark.parametrize(
    ("args", "toml_extra", "message"),
    [
        (
            ["--on-demand", "--image-tag", "v1"],
            "",
            "--on-demand can't be combined with --image-tag",
        ),
        (["--on-demand"], 'image_tag = "v1"\n', "--on-demand can't be combined with image_tag in"),
        (["--image-tag", "v1"], "on_demand = true\n", "can't be combined with --image-tag"),
        (["--on-demand", "--ref", "my-branch"], "", "--on-demand can't be combined with --ref"),
        (["--on-demand"], 'source_ref = "b"\n', "--on-demand can't be combined with source_ref in"),
        (["--on-demand", "--pr", "42"], "", "--on-demand can't be combined with --pr"),
        (["--pr", "42"], "on_demand = true\n", "can't be combined with --pr"),
    ],
    ids=["image-flag", "image-toml", "toml-on-demand", "ref", "ref-toml", "pr", "pr-toml-on"],
)
def test_train_on_demand_rejects_image_and_source_pins(
    monkeypatch, tmp_path: Path, args, toml_extra, message
) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    def never(pr_number):
        raise AssertionError("the PR must not be resolved for a conflicting dispatch")

    monkeypatch.setattr("prime_cli.commands.rl.resolve_pull_request_head", never)

    result = _pin_dispatch(tmp_path, *args, toml_extra=toml_extra)

    assert result.exit_code == 1, result.output
    plain = " ".join(result.output.split())
    assert message in plain
    assert "on-demand capacity only runs the default prime-rl image" in plain
    assert captured == []


def test_train_on_demand_with_cluster_id_is_left_to_the_backend(
    monkeypatch, tmp_path: Path
) -> None:
    captured = _capture_fft_dispatch(monkeypatch)

    result = _pin_dispatch(tmp_path, "--on-demand", "--cluster-id", "od-1", "-o", "json")

    assert result.exit_code == 0, result.output
    assert (captured[0]["placement"], captured[0]["clusterId"]) == ("on_demand", "od-1")


def test_train_on_demand_prints_billing_notice_and_rate(monkeypatch, tmp_path: Path) -> None:
    _mock_run_post(monkeypatch, _BILLED_RESPONSE)

    result = _pin_dispatch(tmp_path, "--on-demand")

    assert result.exit_code == 0, result.output
    plain = " ".join(result.output.split())
    assert "billed per GPU-hour even if your team has reserved capacity" in plain
    assert "$1.50/GPU-hr" in plain


def test_train_on_demand_json_keeps_stdout_clean(monkeypatch, tmp_path: Path) -> None:
    _mock_run_post(monkeypatch, _BILLED_RESPONSE)

    result = _pin_dispatch(tmp_path, "--on-demand", "-o", "json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["run"]["onDemand"] is True
    stderr = " ".join(result.stderr.split())
    assert "billed per GPU-hour" in stderr


def _mock_resume_post(monkeypatch, response: dict[str, Any]) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []

    def mock_request(self, method, endpoint, params=None, json=None, timeout=None):
        calls.append((endpoint, json))
        return response

    monkeypatch.setattr("prime_cli.core.client.APIClient.request", mock_request)
    return calls


def _resume(*args: str):
    return runner.invoke(
        app,
        ["train", "resume", "run-1", "-y", *args],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )


def test_train_resume_on_demand_sends_placement(monkeypatch) -> None:
    calls = _mock_resume_post(monkeypatch, _BILLED_RESPONSE)

    on = _resume("--on-demand")
    inherited = _resume()

    assert on.exit_code == 0, on.output
    assert inherited.exit_code == 0, inherited.output
    assert calls == [
        ("/training/runs/run-1/resume", {"placement": "on_demand"}),
        ("/training/runs/run-1/resume", {}),
    ]
    assert "billed per GPU-hour" in " ".join(on.output.split())
    assert "billed per GPU-hour even if" not in " ".join(inherited.output.split())


def test_train_resume_on_demand_rejects_image_tag(monkeypatch) -> None:
    calls = _mock_resume_post(monkeypatch, _BILLED_RESPONSE)

    result = _resume("--on-demand", "--image-tag", "v1")

    assert result.exit_code == 1, result.output
    assert "--on-demand can't be combined with --image-tag" in " ".join(result.output.split())
    assert calls == []


def test_train_validate_rejects_non_bool_on_demand(tmp_path: Path) -> None:
    cfg = tmp_path / "rl.toml"
    cfg.write_text('on_demand = "true"\n' + _FFT_BODY)

    result = runner.invoke(app, ["train", "validate", str(cfg)], env=TEST_ENV)

    assert result.exit_code == 1, result.output
    assert "must be true or false" in " ".join(result.output.split())


def _mock_validate(monkeypatch, response: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def mock_post(self: Any, endpoint: str, json: dict[str, Any] | None = None, **kwargs: Any):
        calls.append({"endpoint": endpoint, "json": json, "timeout": kwargs.get("timeout")})
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("prime_cli.core.APIClient.post", mock_post)
    return calls


def _validate(tmp_path: Path, *args: str):
    cfg = tmp_path / "rl.toml"
    cfg.write_text('gpu_type = "H200_141GB"\nname = "exp"\n' + _FFT_BODY)
    return runner.invoke(
        app,
        ["train", "validate", str(cfg), *args],
        env={**TEST_ENV, "PRIME_API_KEY": "test-key", "COLUMNS": "200"},
    )


def test_train_validate_prints_cluster_image_and_footprint(monkeypatch, tmp_path: Path) -> None:
    calls = _mock_validate(
        monkeypatch,
        {
            "clusterId": "c1",
            "image": "ghcr.io/primeintellect-ai/prime-rl@sha256:abc",
            "sourceCommit": "a" * 40,
            "footprint": {
                "gpus": 16,
                "nodes": 2,
                "roles": {
                    "trainer": {"replicas": 1, "nodes": 1, "gpus": 8},
                    "inference": {"replicas": 1, "nodes": 1, "gpus": 8},
                },
            },
            "model": "Qwen/Qwen3-0.6B",
            "maxSteps": 100,
            "envs": ["reverse-text"],
        },
    )

    result = _validate(tmp_path, "--cluster-id", "c1", "--on-demand")

    assert result.exit_code == 0, result.output
    [call] = calls
    assert call["endpoint"] == "/training/runs/validate"
    assert call["timeout"].read >= 120
    body = call["json"]
    assert body["mode"] == "rl"
    assert (body["gpuType"], body["clusterId"], body["placement"]) == (
        "H200_141GB",
        "c1",
        "on_demand",
    )
    assert body["config"] == {
        "model": {"name": "Qwen/Qwen3-0.6B"},
        "deployment": {"num_train_gpus": 1, "num_infer_gpus": 1},
    }
    out = result.output
    assert "Cluster:       c1" in out
    assert "Image:         ghcr.io/primeintellect-ai/prime-rl@sha256:abc" in out
    assert "GPUs:          16 on 2 node(s)" in out
    assert re.search(r"trainer\s+│\s+1\s+│\s+1\s+│\s+8", out)


@pytest.mark.parametrize("output", ["table", "json"])
def test_train_validate_prints_the_cluster_error(monkeypatch, tmp_path: Path, output) -> None:
    detail = "trainer.optim.lr: Input should be greater than 0"
    _mock_validate(monkeypatch, APIError(f"{detail}", status_code=422))

    result = _validate(tmp_path, "-o", output)

    assert result.exit_code == 1, result.output
    if output == "json":
        assert json.loads(result.stdout) == {"error": detail}
    else:
        assert result.output.strip() == f"Error: {detail}"


def test_train_submit_sends_the_raw_config_and_prints_a_422_plainly(
    monkeypatch, tmp_path: Path
) -> None:
    detail = "trainer.optim.lr: Input should be greater than 0"
    sent: list[dict[str, Any]] = []

    def create_run(self, payload):
        sent.append(payload)
        raise APIError(f"{detail}", status_code=422)

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.create_run", create_run)

    result = _pin_dispatch(tmp_path, "--cluster-id", "c1")

    assert result.exit_code == 1, result.output
    assert result.output.splitlines()[-1] == f"Error: {detail}"
    assert "can be pinned" not in result.output
    [payload] = sent
    assert "normalizedConfig" not in payload
    assert payload["clusterId"] == "c1"
    assert payload["config"]["deployment"] == {"num_train_gpus": 1, "num_infer_gpus": 1}

"""Tests for `prime train config` live orchestrator config commands (ENG-8452)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from prime_cli.commands import train_config
from prime_cli.commands.train_config import (
    ConfigUpdateParseError,
    collect_config_updates,
    flatten_patch_dict,
    parse_key_value_pair,
    parse_scalar_value,
)
from prime_cli.core import APIClient
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()
TEST_ENV = {"PRIME_DISABLE_VERSION_CHECK": "1"}
RUN_ID = "run-live-123"


def _install_mock_api(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> list[httpx.Request]:
    """Wire `APIClient` inside `train_config` to an `httpx.MockTransport`."""
    recorded: list[httpx.Request] = []

    def _wrapped(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return handler(request)

    monkeypatch.setenv("PRIME_API_KEY", "test-key")
    monkeypatch.setenv("PRIME_API_BASE_URL", "https://api.example.test")

    def _make_client(*args: Any, **kwargs: Any) -> APIClient:
        client = APIClient(*args, **kwargs)
        client.client = httpx.Client(
            transport=httpx.MockTransport(_wrapped),
            headers=dict(client.client.headers),
        )
        return client

    monkeypatch.setattr(train_config, "APIClient", _make_client)
    return recorded


def _sample_snapshot() -> dict[str, Any]:
    return {
        "runId": RUN_ID,
        "revision": 2,
        "step": 14,
        "config": {
            "batch_size": 128,
            "max_staleness": 16,
            "strict_staleness": False,
            "concurrency": {
                "initial_inflight": None,
                "min_inflight": 4,
                "max_inflight": 64,
            },
            "train": {
                "source": [
                    {
                        "name": "reverse-text",
                        "env": {"id": "", "taskset": {"id": "reverse-text"}},
                        "ratio": 1.0,
                        "group_size": 8,
                        "sampling": {
                            "temperature": 1.0,
                            "max_completion_tokens": None,
                            "extra_body": {"enable_thinking": False},
                        },
                        "algo": {
                            "length_penalty": None,
                        },
                    }
                ]
            },
            "eval": {
                "source": [
                    {
                        "name": "math-eval",
                        "env": {"id": "primeintellect/math-eval"},
                        "interval": 25,
                    }
                ]
            },
        },
    }


def _sample_action(
    *,
    state: str = "pending",
    step: int | None = None,
    base_revision: int | None = 2,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "act-999",
        "component": "orchestrator",
        "type": "update_config",
        "state": state,
        "step": step,
        "changes": [
            {"path": "max_staleness", "old": 16, "new": 4},
            {"path": "train.source[0].sampling.temperature", "old": 1.0, "new": 0.8},
        ],
    }
    if base_revision is not None:
        payload["baseRevision"] = base_revision
    return payload


# ---------------------------------------------------------------------------
# Value coercion & patch file parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected", "expected_type"),
    [
        ("4", 4, int),
        ("0", 0, int),
        ("-3", -3, int),
        ("0.8", 0.8, float),
        ("1e-3", 0.001, float),
        ("-0.25", -0.25, float),
        ("true", True, bool),
        ("TRUE", True, bool),
        ("false", False, bool),
        ("null", None, type(None)),
        ("none", None, type(None)),
        ("NONE", None, type(None)),
        ('{"enable_thinking": false}', {"enable_thinking": False}, dict),
        ('{"type": "overlong", "buffer": 100}', {"type": "overlong", "buffer": 100}, dict),
        ("[1, 2, 3]", [1, 2, 3], list),
        ('"true"', "true", str),
        ('"42"', "42", str),
        ("auto", "auto", str),
        ("inf", "inf", str),
        ("nan", "nan", str),
    ],
)
def test_parse_scalar_value_coerces_types(
    raw: str, expected: Any, expected_type: type[Any]
) -> None:
    parsed = parse_scalar_value(raw)
    assert parsed == expected
    assert type(parsed) is expected_type


def test_parse_key_value_pair_rejects_malformed_inputs() -> None:
    with pytest.raises(ConfigUpdateParseError, match="missing '='"):
        parse_key_value_pair("max_staleness")
    with pytest.raises(ConfigUpdateParseError, match="cannot be empty"):
        parse_key_value_pair("=4")
    with pytest.raises(ConfigUpdateParseError, match="Invalid JSON"):
        parse_key_value_pair("train.source[0].sampling.extra_body={bad}")
    with pytest.raises(ConfigUpdateParseError, match="Non-finite float"):
        parse_key_value_pair('train.source[0].sampling.extra_body={"x": NaN}')
    with pytest.raises(ConfigUpdateParseError, match="Non-finite float"):
        parse_key_value_pair("train.source[0].sampling.extra_body=[Infinity]")


def test_flatten_patch_dict_handles_nested_and_leaf_dicts() -> None:
    nested = {
        "max_staleness": 4,
        "concurrency": {"max_inflight": None},
        "train": {
            "source": [
                {},
                {
                    "ratio": 0.5,
                    "sampling": {
                        "temperature": 0.7,
                        "extra_body": {"enable_thinking": True},
                    },
                    "algo": {
                        "length_penalty": {"type": "overlong", "buffer": 512},
                    },
                },
            ]
        },
        "eval": {"source": [{"interval": 10}]},
    }
    assert flatten_patch_dict(nested) == {
        "max_staleness": 4,
        "concurrency.max_inflight": None,
        "train.source[1].ratio": 0.5,
        "train.source[1].sampling.temperature": 0.7,
        "train.source[1].sampling.extra_body": {"enable_thinking": True},
        "train.source[1].algo.length_penalty": {"type": "overlong", "buffer": 512},
        "eval.source[0].interval": 10,
    }


def test_collect_config_updates_merges_toml_file_and_cli_overrides(tmp_path: Path) -> None:
    patch_file = tmp_path / "patch.toml"
    patch_file.write_text(
        """
max_staleness = 4

[concurrency]
max_inflight = 32

[[train.source]]
ratio = 0.5
[train.source.sampling]
temperature = 0.9
[train.source.sampling.extra_body]
enable_thinking = false
""",
        encoding="utf-8",
    )

    updates = collect_config_updates(
        ["max_staleness=8", "concurrency.initial_inflight=null"],
        patch_file,
    )
    assert updates == {
        "max_staleness": 8,
        "concurrency.max_inflight": 32,
        "concurrency.initial_inflight": None,
        "train.source[0].ratio": 0.5,
        "train.source[0].sampling.temperature": 0.9,
        "train.source[0].sampling.extra_body": {"enable_thinking": False},
    }


def test_collect_config_updates_loads_flat_json_file(tmp_path: Path) -> None:
    patch_file = tmp_path / "patch.json"
    patch_file.write_text(
        json.dumps(
            {
                "batch_size": 256,
                "train.source[0].sampling.max_completion_tokens": None,
            }
        ),
        encoding="utf-8",
    )
    updates = collect_config_updates(None, patch_file)
    assert updates == {
        "batch_size": 256,
        "train.source[0].sampling.max_completion_tokens": None,
    }


def test_collect_config_updates_requires_at_least_one_source(tmp_path: Path) -> None:
    with pytest.raises(ConfigUpdateParseError, match="at least one KEY=VALUE"):
        collect_config_updates(None, None)
    with pytest.raises(ConfigUpdateParseError, match="not found"):
        collect_config_updates(None, tmp_path / "missing.toml")


def test_collect_config_updates_reconciles_overlapping_parent_and_child_paths(
    tmp_path: Path,
) -> None:
    patch_file = tmp_path / "patch.toml"
    patch_file.write_text(
        """
[[train.source]]
[train.source.sampling.extra_body]
enable_thinking = false
top_k = 20
[train.source.algo.length_penalty]
type = "overlong"
buffer = 512
""",
        encoding="utf-8",
    )

    # CLI child updates file's parent dict in-place; CLI parent replaces file's parent dict.
    merged = collect_config_updates(
        [
            "train.source[0].sampling.extra_body.enable_thinking=true",
            "train.source[0].algo.length_penalty=null",
        ],
        patch_file,
    )
    assert merged == {
        "train.source[0].sampling.extra_body": {"enable_thinking": True, "top_k": 20},
        "train.source[0].algo.length_penalty": None,
    }

    # CLI parent clears descendant dotted keys from a flat patch file.
    flat_file = tmp_path / "flat.json"
    flat_file.write_text(
        json.dumps(
            {
                "train.source[0].sampling.extra_body.enable_thinking": False,
                "train.source[0].algo.length_penalty": None,
            }
        ),
        encoding="utf-8",
    )
    overridden = collect_config_updates(
        [
            'train.source[0].sampling.extra_body={"top_p": 0.9}',
            "train.source[0].algo.length_penalty.buffer=128",
        ],
        flat_file,
    )
    assert overridden == {
        "train.source[0].sampling.extra_body": {"top_p": 0.9},
        "train.source[0].algo.length_penalty.buffer": 128,
    }

    # Bracketed descendants reconcile against ancestor keys in both directions.
    bracket_file = tmp_path / "bracket.json"
    bracket_file.write_text(json.dumps({"train.source[0].ratio": 0.5}), encoding="utf-8")
    assert collect_config_updates(["train.source=[]"], bracket_file) == {"train.source": []}
    assert collect_config_updates(["train.source=[]", "train.source[0].ratio=0.8"], None) == {
        "train.source[0].ratio": 0.8
    }


def test_load_patch_file_rejects_non_json_values(tmp_path: Path) -> None:
    toml_dt = tmp_path / "dt.toml"
    toml_dt.write_text("max_staleness = 2026-12-23T00:00:00Z\n", encoding="utf-8")
    with pytest.raises(ConfigUpdateParseError, match="not valid JSON"):
        collect_config_updates(None, toml_dt)

    toml_nan = tmp_path / "nan.toml"
    toml_nan.write_text("ratio = nan\n", encoding="utf-8")
    with pytest.raises(ConfigUpdateParseError, match="Non-finite float"):
        collect_config_updates(None, toml_nan)

    json_inf = tmp_path / "inf.json"
    json_inf.write_text('{"ratio": Infinity}', encoding="utf-8")
    with pytest.raises(ConfigUpdateParseError, match="Non-finite float"):
        collect_config_updates(None, json_inf)


# ---------------------------------------------------------------------------
# CLI: `prime train config [get]`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["train", "config", RUN_ID],
        ["train", "config", "get", RUN_ID],
    ],
)
def test_train_config_get_table_and_default_subcommand(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    snapshot = _sample_snapshot()
    recorded = _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(200, json=snapshot),
    )

    result = runner.invoke(app, args, env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert len(recorded) == 1
    assert recorded[0].method == "GET"
    assert recorded[0].url.path == f"/api/v1/training/runs/{RUN_ID}/config"
    assert f"Run: {RUN_ID}" in result.output
    assert "Revision: 2" in result.output
    assert "Step: 14" in result.output
    assert "batch_size" in result.output
    assert "128" in result.output
    assert "concurrency.max_inflight" in result.output
    assert "reverse-text" in result.output
    assert "math-eval" in result.output
    assert "null" in result.output


@pytest.mark.parametrize("flag", ["--json", "--output", "-o"])
def test_train_config_get_json_output(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    snapshot = _sample_snapshot()
    _install_mock_api(monkeypatch, lambda req: httpx.Response(200, json=snapshot))

    cmd = (
        ["train", "config", RUN_ID, flag]
        if flag == "--json"
        else ["train", "config", RUN_ID, flag, "json"]
    )
    result = runner.invoke(app, cmd, env=TEST_ENV)

    assert result.exit_code == 0, result.output
    parsed = json.loads(result.stdout)
    assert parsed == snapshot


def test_train_config_get_plain_mode_has_no_rich_borders(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_api(monkeypatch, lambda req: httpx.Response(200, json=_sample_snapshot()))

    result = runner.invoke(app, ["train", "config", "--plain", RUN_ID], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "╭" not in result.output
    assert "│" not in result.output
    assert "max_staleness" in result.output


# ---------------------------------------------------------------------------
# CLI: `prime train config set`
# ---------------------------------------------------------------------------


def test_train_config_set_renders_diff_and_sends_typed_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(202, json=_sample_action(state="pending")),
    )

    result = runner.invoke(
        app,
        [
            "train",
            "config",
            "set",
            RUN_ID,
            "max_staleness=4",
            "train.source[0].sampling.temperature=0.8",
            "concurrency.max_inflight=null",
            "--revision",
            "2",
        ],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert len(recorded) == 1
    assert recorded[0].method == "PATCH"
    assert recorded[0].url.path == f"/api/v1/training/runs/{RUN_ID}/config"
    assert json.loads(recorded[0].content) == {
        "updates": {
            "max_staleness": 4,
            "train.source[0].sampling.temperature": 0.8,
            "concurrency.max_inflight": None,
        },
        "expectedRevision": 2,
    }
    assert "max_staleness" in result.output
    assert "train.source[0].sampling.temperature" in result.output
    assert "Config update queued" in result.output
    assert "Action ID: act-999" in result.output
    assert "Base revision: 2" in result.output


def test_train_config_set_wait_polls_until_applied_and_preserves_base_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train_config.time, "sleep", lambda _s: None)
    poll_responses = iter(
        [
            httpx.Response(200, json=_sample_action(state="pending", base_revision=None)),
            httpx.Response(503, json={"detail": "cluster temporarily unreachable"}),
            httpx.Response(200, json=_sample_action(state="applied", step=15, base_revision=None)),
        ]
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "PATCH":
            return httpx.Response(202, json=_sample_action(state="pending", base_revision=2))
        assert req.method == "GET"
        assert req.url.path == f"/api/v1/training/runs/{RUN_ID}/actions/act-999"
        assert req.url.params["component"] == "orchestrator"
        return next(poll_responses)

    recorded = _install_mock_api(monkeypatch, _handler)

    result = runner.invoke(
        app,
        ["train", "config", "set", RUN_ID, "max_staleness=4", "--wait", "--json"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert len(recorded) == 4
    parsed = json.loads(result.stdout)
    assert parsed["state"] == "applied"
    assert parsed["step"] == 15
    assert parsed["baseRevision"] == 2
    assert parsed["id"] == "act-999"


def test_train_config_set_wait_handles_410_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_config.time, "sleep", lambda _s: None)

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "PATCH":
            return httpx.Response(202, json=_sample_action(state="pending"))
        return httpx.Response(410, json={"detail": "Control action lost after pod restart."})

    _install_mock_api(monkeypatch, _handler)

    result = runner.invoke(
        app,
        ["train", "config", "set", RUN_ID, "max_staleness=4", "--wait"],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    assert "Control action lost after pod restart." in result.output
    assert "Queued action ID: act-999" in result.output
    assert f"prime train config {RUN_ID}" in result.output


def test_poll_control_action_bounds_request_timeout_by_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prime_cli.api.training import ControlAction

    now = {"t": 0.0}
    seen_timeouts: list[httpx.Timeout] = []

    monkeypatch.setattr(train_config.time, "monotonic", lambda: now["t"])

    def _sleep(seconds: float) -> None:
        now["t"] += seconds

    monkeypatch.setattr(train_config.time, "sleep", _sleep)

    class _FakeClient:
        def get_control_action(
            self,
            run_id: str,
            action_id: str,
            *,
            component: str = "orchestrator",
            timeout: float | httpx.Timeout | None = None,
        ) -> ControlAction:
            assert isinstance(timeout, httpx.Timeout)
            seen_timeouts.append(timeout)
            # Simulate a slow GET that eats 0.6s of the 1.0s budget.
            now["t"] += 0.6
            return ControlAction.model_validate(_sample_action(state="pending", base_revision=None))

    action = ControlAction.model_validate(_sample_action(state="pending"))
    _, applied = train_config.poll_control_action(
        _FakeClient(),  # type: ignore[arg-type]
        RUN_ID,
        action,
        timeout=1.0,
        poll_interval=2.0,
    )

    assert applied is False
    # First poll runs immediately bounded by 1.0s; after 0.6s it sleeps the
    # remaining 0.4s to hit the deadline and does NOT launch another GET.
    assert len(seen_timeouts) == 1
    assert seen_timeouts[0].read == pytest.approx(1.0)
    assert seen_timeouts[0].connect == pytest.approx(1.0)

    # Larger wait budgets still cap each individual GET at 30s (connect 10s) so
    # transient stalled requests can time out and be retried.
    now["t"] = 0.0
    seen_timeouts.clear()

    class _LongWaitClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_control_action(
            self,
            run_id: str,
            action_id: str,
            *,
            component: str = "orchestrator",
            timeout: float | httpx.Timeout | None = None,
        ) -> ControlAction:
            assert isinstance(timeout, httpx.Timeout)
            seen_timeouts.append(timeout)
            self.calls += 1
            if self.calls == 1:
                now["t"] += 30.0
                raise train_config.APITimeoutError("transient poll timeout")
            return ControlAction.model_validate(
                _sample_action(state="applied", step=16, base_revision=None)
            )

    _, applied_long = train_config.poll_control_action(
        _LongWaitClient(),  # type: ignore[arg-type]
        RUN_ID,
        action,
        timeout=120.0,
        poll_interval=2.0,
    )
    assert applied_long is True
    assert len(seen_timeouts) == 2
    assert seen_timeouts[0].read == pytest.approx(30.0)
    assert seen_timeouts[0].connect == pytest.approx(10.0)


@pytest.mark.parametrize("bad_timeout", ["inf", "nan"])
def test_train_config_set_rejects_non_finite_timeout(
    monkeypatch: pytest.MonkeyPatch, bad_timeout: str
) -> None:
    recorded = _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(500, json={"detail": "should not be called"}),
    )

    result = runner.invoke(
        app,
        ["train", "config", "set", RUN_ID, "max_staleness=4", "--wait", "--timeout", bad_timeout],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    assert recorded == []
    assert "--timeout must be a finite number of seconds." in result.output


def test_train_config_set_wait_timeout_exits_nonzero_with_action_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = {"t": 0.0}

    def _monotonic() -> float:
        return now["t"]

    def _sleep(seconds: float) -> None:
        now["t"] += max(seconds, 0.1)

    monkeypatch.setattr(train_config.time, "monotonic", _monotonic)
    monkeypatch.setattr(train_config.time, "sleep", _sleep)

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "PATCH":
            return httpx.Response(202, json=_sample_action(state="pending"))
        return httpx.Response(200, json=_sample_action(state="pending", base_revision=None))

    _install_mock_api(monkeypatch, _handler)

    result = runner.invoke(
        app,
        ["train", "config", "set", RUN_ID, "max_staleness=4", "--wait", "--timeout", "1", "--json"],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    parsed = json.loads(result.stdout)
    assert parsed["id"] == "act-999"
    assert parsed["state"] == "pending"
    assert "Timed out" in result.stderr


def test_train_config_set_formats_422_frozen_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(
            422,
            json={
                "detail": {
                    "message": "The config update is invalid.",
                    "frozen": ["model.name", "train.source[0].env.id"],
                    "errors": [
                        {
                            "loc": ["batch_size"],
                            "msg": "batch_size must be divisible by group_size",
                        }
                    ],
                }
            },
        ),
    )

    result = runner.invoke(
        app,
        ["train", "config", "set", RUN_ID, "model.name=other", "batch_size=7"],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    assert "The config update is invalid." in result.output
    assert "Frozen (non-live) fields:" in result.output
    assert "model.name" in result.output
    assert "train.source[0].env.id" in result.output
    assert "Validation errors:" in result.output
    assert "batch_size: batch_size must be divisible by group_size" in result.output


def test_train_config_set_formats_409_revision_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(
            409,
            json={
                "detail": {
                    "message": "Config revision mismatch: expected 2, current is 5.",
                    "currentRevision": 5,
                }
            },
        ),
    )

    result = runner.invoke(
        app,
        ["train", "config", "set", RUN_ID, "max_staleness=4", "--revision", "2"],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    assert "Config revision mismatch: expected 2, current is 5." in result.output
    assert "--revision 5" in result.output


@pytest.mark.parametrize(
    ("status_code", "detail"),
    [
        (409, "Run run-live-123 is PAUSED; live control requires a RUNNING run."),
        (409, "Live config is only supported for RL runs."),
        (501, "This run's cluster or prime-rl image does not support live config updates."),
    ],
)
def test_train_config_surfaces_409_and_501_messages(
    monkeypatch: pytest.MonkeyPatch, status_code: int, detail: str
) -> None:
    _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(status_code, json={"detail": detail}),
    )

    result = runner.invoke(app, ["train", "config", RUN_ID], env=TEST_ENV)

    assert result.exit_code == 1
    assert detail in " ".join(result.output.split())


def test_train_config_set_rejects_empty_updates_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _install_mock_api(
        monkeypatch,
        lambda req: httpx.Response(500, json={"detail": "should not be called"}),
    )

    result = runner.invoke(app, ["train", "config", "set", RUN_ID], env=TEST_ENV)

    assert result.exit_code == 1
    assert recorded == []
    assert "Provide at least one KEY=VALUE update or --file" in result.output

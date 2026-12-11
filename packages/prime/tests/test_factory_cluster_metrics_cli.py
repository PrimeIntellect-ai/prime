"""Tests for `prime factory metrics` (per-node cluster metrics)."""

import json
import math
import signal
from typing import Any, Dict, List, Optional

import pytest
from prime_cli.api.factory_metrics import FactoryMetricsClient, MetricPoint
from prime_cli.client import APIError
from prime_cli.commands import factory_clusters
from prime_cli.commands.factory_clusters import sparkline
from prime_cli.core.client import NotFoundError, ServerError, UnauthorizedError
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "PRIME_API_KEY": "dummy",
    "PRIME_DISABLE_VERSION_CHECK": "1",
    "COLUMNS": "240",
    "TERM": "xterm",
}

GIB = 1024**3
STATUS_ENDPOINT = "/factory/status"
METRICS_ENDPOINT = "/model-factory/clusters/pc_123/metrics/nodes"


def _series(base: float, amp: float, n: int = 60) -> List[Dict[str, Any]]:
    return [
        {"timestamp": 1_764_000_000 + i * 60, "value": base + amp * math.sin(i / 6)}
        for i in range(n)
    ]


def _gpu(index: int, util: float) -> Dict[str, Any]:
    return {
        "index": index,
        "current": {
            "gpu_util_percent": util,
            "gpu_memory_used_bytes": 61 * GIB,
            "gpu_memory_total_bytes": 80 * GIB,
            "gpu_temperature_celsius": 58 + index,
            "gpu_power_watts": 610,
        },
        "series": {
            "gpu_util_percent": _series(util, 8),
            "gpu_temperature_celsius": _series(58 + index, 3),
        },
    }


def _ib_port(device: str, receive_errors: int = 0, detail: bool = False) -> Dict[str, Any]:
    port: Dict[str, Any] = {
        "device": device,
        "port": "1",
        "state": "active",
        "physical_state": "link_up",
        "rate_bytes_per_second": 50e9,
        "symbol_errors": 0,
        "link_downed": 0,
        "receive_errors": receive_errors,
    }
    if detail:
        port["current"] = {
            "ib_rx_bytes_per_second": 10.5 * GIB,
            "ib_tx_bytes_per_second": 10.2 * GIB,
            "ib_errors_per_second": 0.0,
        }
        port["series"] = {"ib_rx_bytes_per_second": _series(10.5 * GIB, GIB)}
    return port


def _node(
    name: str,
    util: float = 92.0,
    state: str = "ready",
    with_gpus: bool = False,
    receive_errors: int = 0,
) -> Dict[str, Any]:
    return {
        "name": name,
        "gpu_type": "H100_80GB",
        "gpu_count": 8,
        "state": state,
        "current": {
            "gpu_util_percent": util,
            "gpu_memory_used_bytes": 488 * GIB,
            "gpu_memory_total_bytes": 640 * GIB,
            "gpu_temperature_celsius": 66,
            "gpu_power_watts": 4880,
            "cpu_util_percent": 37.5,
            "memory_used_bytes": 1210 * GIB,
            "memory_total_bytes": 2048 * GIB,
            "network_rx_bytes_per_second": 1.8 * GIB,
            "network_tx_bytes_per_second": 1.2 * GIB,
            "ib_rx_bytes_per_second": 42 * GIB,
            "ib_tx_bytes_per_second": 41 * GIB,
            "ib_errors_per_second": 0.05 if receive_errors else 0.0,
        },
        "series": {
            "gpu_util_percent": _series(util, 10),
            "cpu_util_percent": _series(37, 6),
            "memory_used_bytes": _series(1210 * GIB, 40 * GIB),
            "network_rx_bytes_per_second": _series(1.8 * GIB, 0.4 * GIB),
            "network_tx_bytes_per_second": _series(1.2 * GIB, 0.3 * GIB),
            "ib_rx_bytes_per_second": _series(42 * GIB, 4 * GIB),
            "ib_tx_bytes_per_second": _series(41 * GIB, 4 * GIB),
        },
        "gpus": [_gpu(i, util - i * 3) for i in range(8)] if with_gpus else [],
        "ib_ports": [
            _ib_port(f"mlx5_{i}", receive_errors if i == 2 else 0, detail=with_gpus)
            for i in range(4)
        ],
    }


def _payload(nodes: Optional[List[Dict[str, Any]]] = None, **overrides: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "cluster_id": "pc_123",
        "cluster_display_name": "research-h100",
        "window": "1h",
        "step_seconds": 60,
        "as_of": "2026-11-26T19:30:00Z",
        "available": True,
        "unavailable_reason": None,
        "unavailable_code": None,
        "nodes": nodes
        if nodes is not None
        else [_node("gpu-01"), _node("gpu-02", util=41.0, state="cordoned")],
    }
    payload.update(overrides)
    return payload


def _status(*clusters: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "as_of": "2026-11-26T19:30:00Z",
        "clusters": [{"allocations": [], "sources": [], **c} for c in clusters],
    }


class _StubConfig:
    def __init__(self, team_id: Optional[str]) -> None:
        self.team_id = team_id


class _DummyAPIClient:
    """Serves `/factory/status` from ``status`` and metrics from ``responses`` in order."""

    def __init__(self, responses: List[Any], status: Optional[Any] = None) -> None:
        self._responses = responses
        self._status = status
        self.calls: List[Dict[str, Any]] = []

    def get(
        self, endpoint: str, params: Optional[Dict[str, Any]] = None, timeout: Any = None
    ) -> Dict[str, Any]:
        self.calls.append({"endpoint": endpoint, "params": params})
        if endpoint == STATUS_ENDPOINT:
            if self._status is None:
                raise NotFoundError("HTTP 404: Not Found")
            if isinstance(self._status, Exception):
                raise self._status
            return self._status
        served = sum(1 for c in self.calls if c["endpoint"] != STATUS_ENDPOINT)
        response = self._responses[min(served, len(self._responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def metrics_calls(self) -> List[Dict[str, Any]]:
        return [c for c in self.calls if c["endpoint"] != STATUS_ENDPOINT]


@pytest.fixture(autouse=True)
def _console_width(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rich reads COLUMNS once, when the module-level console is created.
    monkeypatch.setattr(factory_clusters.console, "width", 240)


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *responses: Any,
    status: Optional[Any] = None,
    team_id: Optional[str] = None,
) -> _DummyAPIClient:
    dummy = _DummyAPIClient(list(responses), status)
    monkeypatch.setattr("prime_cli.commands.factory_clusters.APIClient", lambda: dummy)
    monkeypatch.setattr("prime_cli.commands.factory_clusters.Config", lambda: _StubConfig(team_id))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))
    return dummy


def _run(*args: str):
    result = runner.invoke(app, ["factory", "metrics", *args], env=TEST_ENV)
    return result, strip_ansi(result.output)


def test_client_sends_window_and_node() -> None:
    dummy = _DummyAPIClient([_payload(window="24h")])
    client = FactoryMetricsClient(dummy)  # type: ignore[arg-type]

    client.get_node_metrics("pc/123", window="24h")
    metrics = client.get_node_metrics("pc_123", node="gpu-01")

    assert dummy.calls == [
        {"endpoint": "/model-factory/clusters/pc%2F123/metrics/nodes", "params": {"window": "24h"}},
        {"endpoint": METRICS_ENDPOINT, "params": {"window": "1h", "node": "gpu-01"}},
    ]
    assert metrics.nodes[1].state == "cordoned"


def test_client_sends_current_only() -> None:
    """The server skips the range queries on this flag, so it has to reach it."""
    dummy = _DummyAPIClient([_payload(), _payload()])
    client = FactoryMetricsClient(dummy)  # type: ignore[arg-type]

    client.get_node_metrics("pc_123", current_only=True)
    client.get_node_metrics("pc_123")

    assert dummy.calls[0]["params"] == {"window": "1h", "current_only": "true"}
    assert "current_only" not in dummy.calls[1]["params"]


def test_client_accepts_null_points_and_missing_series() -> None:
    node = _node("gpu-01")
    node["series"] = {"gpu_util_percent": [{"timestamp": 1, "value": None}]}
    dummy = _DummyAPIClient([_payload(nodes=[node])])

    metrics = FactoryMetricsClient(dummy).get_node_metrics("pc_123")  # type: ignore[arg-type]

    assert metrics.nodes[0].series["gpu_util_percent"][0].value is None
    assert "cpu_util_percent" not in metrics.nodes[0].series


def test_client_rejects_shape_drift_and_unknown_schema() -> None:
    with pytest.raises(APIError, match="response shape"):
        FactoryMetricsClient(_DummyAPIClient([{"schema_version": 1}])).get_node_metrics("c")  # type: ignore[arg-type]
    with pytest.raises(APIError, match="schema version"):
        FactoryMetricsClient(_DummyAPIClient([_payload(schema_version=2)])).get_node_metrics("c")  # type: ignore[arg-type]


def test_table_shows_every_node_with_state_and_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload())

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "research-h100 · 2 nodes, 16 GPUs · Last hour, 1min steps" in output
    for header in (
        "NODE",
        "STATE",
        "GPU UTIL",
        "GPU MEM",
        "TEMP",
        "CPU",
        "NET IN/OUT",
        "IB IN/OUT",
    ):
        assert header in output
    assert "XID" not in output
    assert "ready" in output and "under inspection" in output
    assert "under inspection = pulled from scheduling by Prime" in output
    assert "cordoned" not in output
    assert "█" in output and "░" in output
    assert " 92%" in output and " 41%" in output
    assert "488/640 GiB" in output
    assert "1.8/1.2 GiB/s" in output
    assert "42/41 GiB/s" in output
    assert any(c in output for c in "▁▂▃▄▅▆▇")


def test_plain_mode_drops_bars_and_sparklines(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload())

    result, output = _run("pc_123", "--plain")

    assert result.exit_code == 0, result.output
    assert "gpu-01" in output and "92%" in output
    assert "488/640 GiB" in output and "42/41 GiB/s" in output
    assert not any(c in output for c in "█░▁▂▃▄▅▆▇")


def test_narrow_terminal_drops_bars_but_keeps_node_sparklines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _payload(), _payload(nodes=[_node("gpu-01", with_gpus=True)]))
    monkeypatch.setattr(factory_clusters.console, "width", 80)

    result, output = _run("pc_123")
    assert result.exit_code == 0, result.output
    assert " 92%" in output and "█" not in output and "…" not in output
    assert max(len(line) for line in output.splitlines()) <= 80
    assert " 76%" in output

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert any(c in output for c in "▁▂▃▄▅▆▇") and "…" not in output
    assert max(len(line) for line in output.splitlines()) <= 80


def test_node_asks_the_server_and_shows_per_gpu_breakdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _install(monkeypatch, _payload(nodes=[_node("gpu-02", util=41.0, with_gpus=True)]))

    result, output = _run("pc_123", "--node", "gpu-02")

    assert result.exit_code == 0, result.output
    assert dummy.metrics_calls[0]["params"] == {"window": "1h", "node": "gpu-02"}
    assert "gpu-02 8× H100_80GB" in output
    assert "UTIL TREND" in output and "TEMP TREND" in output
    assert "61/80 GiB" in output and "1.2/2.0 TiB" in output and "488/640 GiB" in output
    assert "IB IN" in output and "42.0 GiB/s" in output
    gpu_rows = [line for line in output.splitlines() if line.strip().split(" ")[0] in "01234567"]
    assert len([r for r in gpu_rows if "°C" in r]) == 8


def test_node_lists_ib_ports_and_highlights_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        _payload(nodes=[_node("gpu-02", with_gpus=True, receive_errors=3)]),
    )

    result, output = _run("pc_123", "--node", "gpu-02")

    assert result.exit_code == 0, result.output
    assert "IB PORT" in output and "ERRORS (WINDOW)" in output
    port_rows = [line for line in output.splitlines() if line.startswith("mlx5_")]
    assert len(port_rows) == 4
    assert all("active link up" in r and "400 Gb/s" in r and "10.5 GiB/s" in r for r in port_rows)
    assert "receive 3" in port_rows[2]
    assert "IB ERRORS" in output and "0.05/s" in output


def test_ib_errors_are_styled_red(monkeypatch: pytest.MonkeyPatch) -> None:
    from prime_cli.api.factory_metrics import IbPortMetrics

    clean = IbPortMetrics(device="mlx5_0", port="1", symbol_errors=0, receive_errors=0)
    bad = IbPortMetrics(device="mlx5_0", port="1", link_downed=2, receive_errors=1)
    assert factory_clusters._ib_errors(clean) == "[dim]0[/dim]"
    assert factory_clusters._ib_errors(bad) == "[bold red]link down 2, receive 1[/bold red]"


def test_unknown_keys_are_tolerated_and_not_rendered(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node("gpu-01", with_gpus=True)
    node["current"]["load_1m"] = 12.5
    node["series"]["disk_read_bytes_per_second"] = _series(5, 1)
    node["nfs_mounts"] = [{"path": "/data"}]
    node["gpus"][0]["sm_clock_hz"] = 1.9e9
    node["ib_ports"][0]["lid"] = 7
    payload = _payload(nodes=[node], storage={"nfs": True})
    _install(monkeypatch, payload)

    result, output = _run("pc_123", "--node", "gpu-01")

    assert result.exit_code == 0, result.output
    assert "load" not in output.lower() and "disk" not in output.lower()


def test_unknown_node_is_a_friendly_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, NotFoundError("HTTP 404: Not Found"))

    result, output = _run("pc_123", "--node", "gpu-99")

    assert result.exit_code == 3
    assert "Cluster 'pc_123' or its node 'gpu-99' was not found" in output


def test_json_is_raw_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _payload()
    payload["future_field"] = {"kept": True}
    _install(monkeypatch, payload)

    result = runner.invoke(app, ["factory", "metrics", "pc_123", "--json"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == payload


def _without_series(item: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in item.items() if k != "series"}
    for key in ("gpus", "ib_ports"):
        if key in out:
            out[key] = [_without_series(child) for child in out[key]]
    return out


def test_json_current_only_drops_every_series(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _payload(nodes=[_node("gpu-01", with_gpus=True), _node("gpu-02")])
    payload["nodes"][0]["future_field"] = 1
    _install(monkeypatch, payload)

    result = runner.invoke(
        app, ["factory", "metrics", "pc_123", "--json", "--current-only"], env=TEST_ENV
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert '"series"' not in result.stdout
    assert data == {**payload, "nodes": [_without_series(n) for n in payload["nodes"]]}
    assert data["nodes"][0]["future_field"] == 1
    assert data["nodes"][0]["gpus"][0]["current"]["gpu_util_percent"] == 92.0
    assert "series" in payload["nodes"][0]


def test_table_current_only_hides_trends(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload(), _payload(nodes=[_node("gpu-01", with_gpus=True)]))

    result, output = _run("pc_123", "--current-only")
    assert result.exit_code == 0, result.output
    assert "TREND" not in output and not any(c in output for c in "▁▂▃▄▅▆▇")
    assert "488/640 GiB" in output and "█" in output

    result, output = _run("pc_123", "--node", "gpu-01", "--current-only")
    assert result.exit_code == 0, result.output
    assert "TREND" not in output and not any(c in output for c in "▁▂▃▄▅▆▇")
    assert "61/80 GiB" in output and "IB PORT" in output


@pytest.mark.parametrize(
    ("error", "code", "exit_code"),
    [
        (NotFoundError("HTTP 404: Not Found"), "not_found", 3),
        (UnauthorizedError("API key unauthorized."), "unauthorized", 4),
        (ServerError("HTTP 503: unavailable"), "metrics_unavailable", 5),
        (ServerError("HTTP 500: boom"), "server_error", 1),
    ],
)
def test_json_errors_are_structured_on_stderr(
    monkeypatch: pytest.MonkeyPatch, error: APIError, code: str, exit_code: int
) -> None:
    _install(monkeypatch, error)

    result = runner.invoke(app, ["factory", "metrics", "pc_123", "--json"], env=TEST_ENV)

    assert result.exit_code == exit_code
    assert result.stdout == ""
    body = json.loads(result.stderr)
    assert list(body) == ["error"] and body["error"]["code"] == code
    assert body["error"]["message"] and "[" not in body["error"]["message"]


def test_json_usage_errors_are_structured(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch, _payload())

    result = runner.invoke(
        app,
        ["factory", "metrics", "pc_123", "-o", "json", "--window", "2h"],
        env=TEST_ENV,
    )

    assert result.exit_code == 2 and result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error == {
        "code": "invalid_argument",
        "message": "Invalid --window '2h'. Choose one of: 1h, 6h, 24h, 7d.",
    }
    assert dummy.calls == []


@pytest.mark.parametrize(
    ("error", "exit_code"),
    [(NotFoundError("HTTP 404: Not Found"), 3), (ServerError("HTTP 503: unavailable"), 1)],
)
@pytest.mark.parametrize("selector", ["research h100", "2"])
def test_failed_status_lookup_does_not_send_a_name_as_id(
    monkeypatch: pytest.MonkeyPatch, selector: str, error: APIError, exit_code: int
) -> None:
    dummy = _install(monkeypatch, _payload(), status=error, team_id="team-1")

    result = runner.invoke(app, ["factory", "metrics", selector, "--json"], env=TEST_ENV)

    assert result.exit_code == exit_code
    error_body = json.loads(result.stderr)["error"]
    assert f"Could not resolve cluster '{selector}'" in error_body["message"]
    assert "Pass the cluster id instead" in error_body["message"]
    assert dummy.metrics_calls == []


def test_help_documents_current_only_errors_and_exit_codes() -> None:
    result = runner.invoke(app, ["factory", "metrics", "--help"], env=TEST_ENV)

    output = strip_ansi(result.output)
    assert result.exit_code == 0
    assert "--current-only: series is dropped" in output
    assert "metrics_unavailable" in output and "ambiguous_cluster" in output
    assert "5 metrics store unavailable (HTTP 503)" in output


def test_failed_status_lookup_still_passes_an_id_through(monkeypatch: pytest.MonkeyPatch) -> None:
    status = ServerError("HTTP 503: unavailable")
    dummy = _install(monkeypatch, _payload(), status=status, team_id="team-1")

    result, _ = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert dummy.metrics_calls[0]["endpoint"] == METRICS_ENDPOINT


@pytest.mark.parametrize(
    ("reason", "code", "expected"),
    [
        ("No GPU exporter data yet.", "no_data", "Metrics are unavailable: No GPU exporter data"),
        (None, "no_cluster_label", "has not reported its metrics label yet"),
    ],
)
def test_unavailable_metrics_say_why(
    monkeypatch: pytest.MonkeyPatch, reason: Optional[str], code: str, expected: str
) -> None:
    _install(
        monkeypatch,
        _payload(nodes=[], available=False, unavailable_reason=reason, unavailable_code=code),
    )

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert expected in output


@pytest.mark.parametrize(
    ("error", "expected", "exit_code"),
    [
        (NotFoundError("HTTP 404: Not Found"), "was not found, or you are not a member", 3),
        (ServerError("HTTP 503: unavailable"), "the metrics store can't be reached", 5),
        (UnauthorizedError("API key unauthorized."), "need the factory read scope", 4),
        (ServerError("HTTP 500: boom"), "HTTP 500: boom", 1),
    ],
)
def test_api_errors_are_friendly(
    monkeypatch: pytest.MonkeyPatch, error: APIError, expected: str, exit_code: int
) -> None:
    _install(monkeypatch, error, team_id="team-1")

    result, output = _run("pc_123")

    assert result.exit_code == exit_code
    assert result.stdout.startswith("Error:")
    assert expected in output
    assert "Traceback" not in output


def test_not_found_without_a_team_points_at_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A teamless 404 is usually an unresolved display name, not a missing cluster."""
    _install(monkeypatch, NotFoundError("HTTP 404: Not Found"))

    result, output = _run("dell-h100-nj")

    assert result.exit_code == 3
    assert "No team is selected" in output
    assert "prime switch" in output


@pytest.mark.parametrize("selector", ["research-h100", "2", "pc_123"])
def test_cluster_resolves_by_name_index_or_id(
    monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    status = _status(
        {"id": "pc_other", "display_name": "other"},
        {"id": "pc_123", "display_name": "research-h100"},
    )
    dummy = _install(monkeypatch, _payload(), status=status, team_id="team-1")

    result, _ = _run(selector)

    assert result.exit_code == 0, result.output
    assert dummy.metrics_calls[0]["endpoint"] == METRICS_ENDPOINT


def test_a_cluster_id_skips_the_status_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolving costs a `factory status` call; an id needs no resolving."""
    cluster_id = "o9g4nhwfh9rfr84rnua0yotj"
    dummy = _install(monkeypatch, _payload(), status=_status(), team_id="team-1")

    result, _ = _run(cluster_id)

    assert result.exit_code == 0, result.output
    assert [c["endpoint"] for c in dummy.calls] == [
        f"/model-factory/clusters/{cluster_id}/metrics/nodes"
    ]


def test_an_unknown_id_falls_back_to_the_status_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shape heuristic can be wrong; the 404 has to recover, not surface."""
    status = _status({"id": "pc_123", "display_name": "abcdefghij0123456789"})
    dummy = _install(
        monkeypatch,
        NotFoundError("HTTP 404: Not Found"),
        _payload(),
        status=status,
        team_id="team-1",
    )

    result, _ = _run("abcdefghij0123456789")

    assert result.exit_code == 0, result.output
    assert STATUS_ENDPOINT in [c["endpoint"] for c in dummy.calls]
    assert dummy.metrics_calls[-1]["endpoint"] == METRICS_ENDPOINT


def test_a_resolved_name_does_not_look_up_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name already cost a status call; a 404 after it is the answer, not a retry."""
    status = _status({"id": "pc_123", "display_name": "research-h100"})
    dummy = _install(
        monkeypatch, NotFoundError("HTTP 404: Not Found"), status=status, team_id="team-1"
    )

    result, output = _run("research-h100", "--node", "gpu-99")

    assert result.exit_code == 3
    assert len([c for c in dummy.calls if c["endpoint"] == STATUS_ENDPOINT]) == 1
    assert "node 'gpu-99'" in output


def test_a_node_404_without_a_team_still_points_at_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cause is the same with --node: nothing can resolve a name without a team."""
    _install(monkeypatch, NotFoundError("HTTP 404: Not Found"))

    result, output = _run("dell-h100-nj", "--node", "gpu-01")

    assert result.exit_code == 3
    assert "No team is selected" in output
    assert "gpu-01" in output


def test_unmatched_selector_or_no_team_is_used_as_id(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch, _payload())

    result, _ = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert [c["endpoint"] for c in dummy.calls] == [METRICS_ENDPOINT]


def test_ambiguous_or_id_less_name_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    status = _status({"id": "a", "display_name": "dup"}, {"id": "b", "display_name": "dup"})
    _install(monkeypatch, _payload(), status=status, team_id="team-1")
    result, output = _run("dup")
    assert result.exit_code == 2 and "matches multiple clusters" in output
    result = runner.invoke(app, ["factory", "metrics", "dup", "--json"], env=TEST_ENV)
    assert result.exit_code == 2
    assert json.loads(result.stderr)["error"]["code"] == "ambiguous_cluster"

    _install(monkeypatch, _payload(), status=_status({"display_name": "old"}), team_id="team-1")
    result, output = _run("old")
    assert result.exit_code == 2 and "does not report cluster ids" in output


def test_invalid_window_and_watch_json_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch, _payload())

    result, output = _run("pc_123", "--window", "2h")
    assert result.exit_code == 2 and "Invalid --window '2h'" in output

    result, output = _run("pc_123", "--watch", "--json")
    assert result.exit_code == 2 and "--watch cannot be combined" in output
    assert dummy.calls == []


def _stop_after(monkeypatch: pytest.MonkeyPatch, count: int) -> List[int]:
    sleeps: List[int] = []

    def fake_sleep(seconds: int) -> None:
        sleeps.append(seconds)
        if len(sleeps) == count:
            raise KeyboardInterrupt

    monkeypatch.setattr(factory_clusters.time, "sleep", fake_sleep)
    return sleeps


def test_watch_refreshes_and_survives_a_failed_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(
        monkeypatch,
        _payload(),
        ServerError("HTTP 503: unavailable"),
        _payload(nodes=[_node("gpu-01", util=12.0)]),
    )
    sleeps = _stop_after(monkeypatch, 3)

    result, output = _run("pc_123", "--watch", "--interval", "5", "--plain")

    assert result.exit_code == 0, result.output
    assert len(dummy.calls) == 3
    assert sleeps == [5, 5, 5]
    assert "Refresh failed: Node metrics are unavailable right now" in output
    assert "refreshing every 5s" in output
    assert "12%" in output


def test_watch_live_mode_renders_latest_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch, _payload(), _payload(nodes=[_node("gpu-01", util=12.0)]))
    monkeypatch.setattr(factory_clusters.console, "_force_terminal", True)
    _stop_after(monkeypatch, 2)

    result, output = _run("pc_123", "--watch")

    assert result.exit_code == 0, result.output
    assert len(dummy.calls) == 2
    assert " 12%" in output and "refreshing every 10s" in output


def test_watch_without_terminal_prints_every_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload(), _payload(nodes=[_node("gpu-01", util=12.0)]))
    monkeypatch.setattr(factory_clusters.console, "_force_terminal", False)
    _stop_after(monkeypatch, 2)

    result, output = _run("pc_123", "--watch")

    assert result.exit_code == 0, result.output
    assert output.count("refreshing every 10s") == 2
    assert " 12%" in output


def test_watch_exits_cleanly_on_sigterm(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload())
    monkeypatch.setattr(factory_clusters.console, "_force_terminal", True)
    original = signal.getsignal(signal.SIGTERM)

    def fake_sleep(seconds: int) -> None:
        assert callable(signal.getsignal(signal.SIGTERM))
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(factory_clusters.time, "sleep", fake_sleep)

    result, output = _run("pc_123", "--watch")

    assert result.exit_code == 0, result.output
    assert "refreshing every 10s" in output
    assert signal.getsignal(signal.SIGTERM) == original


def test_watch_keeps_node_view_when_node_disappears(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        _payload(nodes=[_node("gpu-02", with_gpus=True)]),
        _payload(nodes=[_node("gpu-01")]),
    )
    _stop_after(monkeypatch, 2)

    result, output = _run("pc_123", "--watch", "--node", "gpu-02", "--plain")

    assert result.exit_code == 0, result.output
    assert "Node 'gpu-02' is not reporting metrics." in output
    assert "NODE" not in output
    assert output.count("research-h100 · gpu-02") == 2
    assert "1 node" not in output


def _points(*values: Optional[float]) -> List[MetricPoint]:
    return [MetricPoint(timestamp=i, value=v) for i, v in enumerate(values)]


def test_sparkline_scales_downsamples_and_keeps_gaps() -> None:
    assert sparkline(_points(0, 50, 100), lo=0, hi=100) == "▁▅█"
    assert sparkline(_points(5, 5, 5)) == "▁▁▁"
    assert len(sparkline(_points(*range(200)), width=20)) == 20
    assert sparkline([]) == ""
    assert sparkline(_points(None, None)) == ""
    assert sparkline(_points(100, None, 0), lo=0, hi=100) == "█ ▁"
    assert sparkline(_points(100, 100, None, None), width=2, lo=0, hi=100) == "█ "


def test_sparkline_uses_the_step_grid_for_missing_timestamps() -> None:
    points = [MetricPoint(timestamp=t, value=100) for t in (0, 300, 1200)]
    assert sparkline(points, lo=0, hi=100, step_seconds=300) == "██  █"
    assert sparkline(points, lo=0, hi=100) == "███"


def test_ib_health_flags_the_node_with_a_dead_rail() -> None:
    """Without this column a dead rail renders identically to a healthy node."""
    from prime_cli.api.factory_metrics import IbPortMetrics

    def port(device: str, state: str = "active") -> IbPortMetrics:
        return IbPortMetrics.model_validate({**_ib_port(device), "state": state})

    healthy = [port(f"mlx5_{i}") for i in range(9)]
    degraded = [port(f"mlx5_{i}") for i in range(8)] + [port("mlx5_8", state="down")]

    assert "9/9" in factory_clusters._ib_health(healthy)
    assert "8/9" in factory_clusters._ib_health(degraded)
    assert "red" in factory_clusters._ib_health(degraded)
    assert "red" not in factory_clusters._ib_health(healthy)
    assert factory_clusters._ib_health([]) == factory_clusters.MISSING


def _todays_node(name: str, **kwargs: Any) -> Dict[str, Any]:
    """A node as today's server sends it: no GPU memory total, no IB error rate."""
    node = _node(name, **kwargs)
    node["current"]["gpu_memory_total_bytes"] = None
    node["current"]["ib_errors_per_second"] = None
    for gpu in node["gpus"]:
        gpu["current"]["gpu_memory_total_bytes"] = None
    for port in node["ib_ports"]:
        port.get("current", {})["ib_errors_per_second"] = None
    return node


def _row(output: str, start: str) -> str:
    return next(line for line in output.splitlines() if line.startswith(start))


def test_todays_payload_renders_without_the_new_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload(nodes=[_todays_node("gpu-01"), _todays_node("gpu-02")]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "488 GiB" in _row(output, "gpu-01")
    assert "NVLINK" not in output and "TCP RETX" not in output
    for name in ("gpu-01", "gpu-02"):
        assert "(" not in _row(output, name) and "·" not in _row(output, name)


def test_gpu_memory_shows_a_percentage_when_the_total_is_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _payload(), _payload(nodes=[_node("gpu-01", with_gpus=True)]))

    result, output = _run("pc_123")
    assert result.exit_code == 0, result.output
    assert "488/640 GiB 76%" in _row(output, "gpu-01")

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "61/80 GiB 76%" in output


def test_partial_coverage_is_shown_next_to_summed_values(monkeypatch: pytest.MonkeyPatch) -> None:
    partial = _todays_node("gpu-01", with_gpus=True)
    partial["current"]["gpu_power_watts"] = 2017
    partial["current"]["gpu_memory_used_bytes"] = 856 * GIB
    partial["coverage"] = {
        "gpu_power_watts": {"reporting": 4, "total": 8},
        "gpu_memory_used_bytes": {"reporting": 7, "total": 8},
        "ib_rx_bytes_per_second": {"reporting": 4, "total": 4},
    }
    complete = _todays_node("gpu-02")
    complete["coverage"] = {"gpu_power_watts": {"reporting": 8, "total": 8}}
    _install(monkeypatch, _payload(nodes=[partial, complete]), _payload(nodes=[partial]))

    result, output = _run("pc_123")
    assert result.exit_code == 0, result.output
    assert "2017 W (4/8)" in _row(output, "gpu-01")
    assert "856 GiB (7/8)" in _row(output, "gpu-01")
    assert "42/41 GiB/s (" not in output
    assert "(" not in _row(output, "gpu-02")

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "2017 W (4/8)" in _row(output, "GPU POWER")
    assert "856 GiB (7/8)" in _row(output, "GPU MEMORY")


def test_server_reported_age_is_shown_subtly(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _todays_node("gpu-01", with_gpus=True)
    node["current"]["gpu_memory_used_bytes"] = 412 * GIB
    node["current_age_seconds"] = {"gpu_memory_used_bytes": 30, "gpu_util_percent": 0}
    node["gpus"][3]["current_age_seconds"] = {"gpu_temperature_celsius": 120}
    _install(monkeypatch, _payload(nodes=[node]), _payload(nodes=[node]))

    result, output = _run("pc_123")
    assert result.exit_code == 0, result.output
    assert "412 GiB ·30s" in _row(output, "gpu-01")
    assert _row(output, "gpu-01").count("·") == 1

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "412 GiB ·30s" in _row(output, "GPU MEMORY")
    assert "61°C ·2min" in _row(output, "  3")


def test_a_gap_at_the_final_step_falls_back_to_the_series(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _todays_node("gpu-01")
    node["current"]["memory_used_bytes"] = None
    node["series"]["memory_used_bytes"][-1]["value"] = None
    node["current"]["network_rx_bytes_per_second"] = None
    for point in node["series"]["network_rx_bytes_per_second"][-4:]:
        point["value"] = None
    _install(monkeypatch, _payload(nodes=[node]), _payload(nodes=[_without_series(node)]))

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "TiB" in _row(output, "MEMORY") and "·60s" in _row(output, "MEMORY")
    assert "—" in _row(output, "NET IN") and "·" not in _row(output, "NET IN")

    result, output = _run("pc_123", "--current-only")
    assert result.exit_code == 0, result.output
    assert "·" not in _row(output, "gpu-01")


def test_a_series_fallback_drops_the_final_steps_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`coverage` counts what reported into the final step. Once the value on
    screen comes from an earlier one, that count describes a different
    timestamp, so a complete older sum must not be labelled `(0/8)`."""
    node = _todays_node("gpu-01")
    node["current"]["gpu_power_watts"] = None
    node["series"]["gpu_power_watts"] = _series(4880, 10)
    node["series"]["gpu_power_watts"][-1]["value"] = None
    node["coverage"] = {"gpu_power_watts": {"reporting": 0, "total": 8}}
    _install(monkeypatch, _payload(nodes=[node]), _payload(nodes=[node]))

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    power = _row(output, "GPU POWER")
    assert "·60s" in power, "the fallback still says how old the value is"
    assert "(0/8)" not in power and "/8)" not in power


def test_synthesized_nvlink_is_only_as_fresh_as_its_stalest_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _todays_node("gpu-01", with_gpus=True)
    node["current"]["gpu_nvlink_bytes_per_second"] = None
    for gpu in node["gpus"][:2]:
        gpu["current"]["gpu_nvlink_bytes_per_second"] = 20 * GIB
    node["gpus"][1]["current_age_seconds"] = {"gpu_nvlink_bytes_per_second": 120}
    _install(monkeypatch, _payload(nodes=[node]), _payload(nodes=[node]))

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    nvlink = _row(output, "NVLINK")
    assert "(2/8)" in nvlink, "only two GPUs reported into the sum"
    assert "·2min" in nvlink, "the sum is as old as its stalest contributor"


def test_new_metrics_render_in_node_and_gpu_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _todays_node("gpu-01", with_gpus=True)
    node["current"]["gpu_nvlink_bytes_per_second"] = 180 * GIB
    node["current"]["tcp_retransmits_per_second"] = 2.5
    for gpu in node["gpus"]:
        gpu["current"]["gpu_nvlink_bytes_per_second"] = 22.5 * GIB
        gpu["current"]["gpu_sm_clock_mhz"] = 1980
        gpu["current"]["gpu_memory_clock_mhz"] = 2619
    gpu_only = _todays_node("gpu-02", with_gpus=True)
    for gpu in gpu_only["gpus"][:6]:
        gpu["current"]["gpu_nvlink_bytes_per_second"] = 20 * GIB
    _install(
        monkeypatch,
        _payload(nodes=[node, _todays_node("gpu-03")]),
        _payload(nodes=[node]),
        _payload(nodes=[gpu_only]),
    )

    result, output = _run("pc_123")
    assert result.exit_code == 0, result.output
    assert "NVLINK" in output and "TCP RETX" in output
    assert "180 GiB/s" in _row(output, "gpu-01") and "2.5/s" in _row(output, "gpu-01")

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "180 GiB/s" in _row(output, "NVLINK")
    assert "2.5/s" in _row(output, "TCP RETRANS")
    assert "SM/MEM CLOCK" in output
    assert "22.5 GiB/s" in _row(output, "  0") and "1980/2619 MHz" in _row(output, "  0")

    result, output = _run("pc_123", "--node", "gpu-02")
    assert result.exit_code == 0, result.output
    assert "120 GiB/s (6/8)" in _row(output, "NVLINK")
    assert "SM/MEM CLOCK" not in output


def test_narrow_terminal_leaves_new_columns_to_the_node_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _todays_node("gpu-01")
    node["current"]["gpu_nvlink_bytes_per_second"] = 180 * GIB
    node["current"]["tcp_retransmits_per_second"] = 2.5
    node["coverage"] = {"gpu_power_watts": {"reporting": 4, "total": 8}}
    _install(monkeypatch, _payload(nodes=[node]))
    monkeypatch.setattr(factory_clusters.console, "width", 80)

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "NVLINK" not in output and "TCP RETX" not in output
    assert max(len(line) for line in output.splitlines()) <= 80


def test_ib_errors_fall_back_to_port_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        _payload(nodes=[_todays_node("gpu-01", with_gpus=True, receive_errors=3)]),
        _payload(nodes=[_todays_node("gpu-01", with_gpus=True)]),
    )

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "3 in window" in _row(output, "IB ERRORS")

    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    assert "0 in window" in _row(output, "IB ERRORS")


def test_empty_gpu_breakdown_says_to_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload(nodes=[_todays_node("gpu-01")]))

    result, output = _run("pc_123", "--node", "gpu-01")

    assert result.exit_code == 0, result.output
    assert "No per-GPU breakdown was returned in this scrape; retry" in output


def test_help_marks_unpopulated_keys() -> None:
    result = runner.invoke(app, ["factory", "metrics", "--help"], env=TEST_ENV)

    output = " ".join(strip_ansi(result.output).split())
    assert "Not yet populated by every server (null until then): gpu_memory_total_bytes" in output
    assert "gpu_nvlink_bytes_per_second" in output and ".coverage = {<metric>" in output


def _xid(gpu: int, code: int, meaning: Optional[str], minutes_ago: int, active: bool):
    from datetime import datetime, timedelta, timezone

    seen = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    stamp = seen.isoformat().replace("+00:00", "Z")
    return {
        "gpu": gpu,
        "code": code,
        "meaning": meaning,
        "first_seen": stamp,
        "last_seen": stamp,
        "active": active,
    }


def _xid_payload() -> Dict[str, Any]:
    broken = _node("gpu-01")
    broken["health"] = "gpu_error"
    broken["xid_errors"] = [
        _xid(5, 79, "GPU fell off the bus", 5, True),
        _xid(2, 13, None, 120, False),
    ]
    healthy = _node("gpu-02")
    healthy["health"] = "ok"
    healthy["xid_errors"] = []
    for node, sm in ((broken, 1410.0), (healthy, 1980.0)):
        node["current"]["gpu_sm_clock_mhz"] = sm
        node["current"]["gpu_nvlink_bytes_per_second"] = 120 * GIB
        node["coverage"] = {"gpu_nvlink_bytes_per_second": {"reporting": 7, "total": 8}}
    return _payload(nodes=[broken, healthy])


def test_gpu_error_node_never_reads_ready_and_lists_xids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _xid_payload())

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    rows: Dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("gpu-0"):
            rows.setdefault(line.split()[0], line)
    assert "GPU error" in rows["gpu-01"] and "ready" not in rows["gpu-01"]
    assert "2 (1 active)" in rows["gpu-01"]
    assert "ready" in rows["gpu-02"] and "GPU error" not in rows["gpu-02"]
    for header in ("XIDS", "MEANING", "LAST SEEN"):
        assert header in output
    details = [line for line in output.splitlines() if line.startswith("gpu-01") and "ago" in line]
    assert len(details) == 2
    assert "79" in details[0] and "GPU fell off the bus" in details[0]
    assert "5m ago" in details[0] and "active" in details[0]
    assert "13" in details[1] and "2h ago" in details[1] and "recent" in details[1]


def test_cluster_view_shows_sm_clock_and_nvlink(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _xid_payload())

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "SM CLOCK" in output and "NVLINK" in output
    assert "1410 MHz" in output and "1980 MHz" in output
    assert "120 GiB/s (7/8)" in output


def test_node_view_shows_health_and_xid_table(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _xid_payload()
    payload["nodes"] = payload["nodes"][:1]
    _install(monkeypatch, payload)

    result, output = _run("pc_123", "--node", "gpu-01")

    assert result.exit_code == 0, result.output
    assert "GPU error" in output and "2 (1 active)" in output
    assert "SM CLOCK" in output and "1410 MHz" in output
    assert "GPU fell off the bus" in output and "LAST SEEN" in output


def test_xids_pass_through_json(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _xid_payload()
    _install(monkeypatch, payload)

    result = runner.invoke(
        app, ["factory", "metrics", "pc_123", "--json", "--current-only"], env=TEST_ENV
    )

    assert result.exit_code == 0, result.output
    nodes = json.loads(result.stdout)["nodes"]
    assert nodes[0]["health"] == "gpu_error"
    assert nodes[0]["xid_errors"] == payload["nodes"][0]["xid_errors"]


def _rows(output: str) -> Dict[str, str]:
    rows: Dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("gpu-"):
            rows.setdefault(line.split()[0], line)
    return rows


def _state_notes(output: str, name: str) -> str:
    """The lines a node's STATE cell wraps onto below its row, joined."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(name + " "))
    notes = []
    for line in lines[start + 1 :]:
        if not line.startswith(" ") or not line.strip():
            break
        notes.append(line.strip())
    return " ".join(notes)


def _spread_payload() -> Dict[str, Any]:
    throttled = _node("gpu-041", util=88.0)
    throttled["current"].update(
        gpu_sm_clock_mhz=1483.0,
        gpu_sm_clock_min_mhz=613.0,
        gpu_util_min_percent=40.0,
        gpu_temperature_celsius=71,
    )
    even = _node("gpu-025", util=93.0)
    even["current"].update(
        gpu_sm_clock_mhz=1893.6,
        gpu_sm_clock_min_mhz=1861.0,
        gpu_util_min_percent=90.0,
        gpu_temperature_celsius=80,
    )
    older = _node("gpu-030", util=91.0)
    older["current"].update(gpu_sm_clock_mhz=1900.0, gpu_temperature_celsius=60)
    return _payload(nodes=[throttled, even, older])


def test_min_spread_renders_in_the_existing_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _spread_payload())

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    rows = _rows(output)
    assert "1483 MHz (min 613)" in rows["gpu-041"]
    assert "88% (min 40)" in rows["gpu-041"]
    assert "1894 MHz (min 1861)" in rows["gpu-025"]
    assert "1900 MHz" in rows["gpu-030"] and "(min" not in rows["gpu-030"]
    assert "MIN" not in output.splitlines()[1]


def test_min_spread_is_highlighted_only_when_material() -> None:
    from prime_cli.api.factory_metrics import MetricValues

    loud = factory_clusters._sm_clock(
        MetricValues(gpu_sm_clock_mhz=1483.0, gpu_sm_clock_min_mhz=613.0)
    )
    quiet = factory_clusters._sm_clock(
        MetricValues(gpu_sm_clock_mhz=1893.6, gpu_sm_clock_min_mhz=1861.0)
    )
    assert "bold yellow" in loud and "dim" not in loud
    assert "[dim](min 1861)[/dim]" in quiet
    assert factory_clusters._util_spread_material(92.0, 40.0)
    assert not factory_clusters._util_spread_material(92.0, 85.0)
    assert not factory_clusters._util_spread_material(None, 10.0)


def test_node_view_shows_util_and_clock_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _spread_payload()
    payload["nodes"] = payload["nodes"][:1]
    _install(monkeypatch, payload)

    result, output = _run("pc_123", "--node", "gpu-041")

    assert result.exit_code == 0, result.output
    assert "GPU UTIL" in output and "(min 40)" in output
    assert "1483 MHz (min 613)" in output


def _order(output: str) -> List[str]:
    return [line.split()[0] for line in output.splitlines() if line.startswith("gpu-")]


def test_sort_temp_and_min_clock_put_the_worst_first(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _spread_payload())

    result, output = _run("pc_123", "--sort", "temp")
    assert result.exit_code == 0, result.output
    assert _order(output) == ["gpu-025", "gpu-041", "gpu-030"]
    assert "hottest first" in output

    result, output = _run("pc_123", "--sort", "min-clock", "--top", "2")
    assert result.exit_code == 0, result.output
    # gpu-030 has no min from this server and falls back to its mean clock.
    assert _order(output) == ["gpu-041", "gpu-025"]
    assert "2 of 3 nodes" in output and "slowest SM clock first" in output


def test_sort_errors_ranks_hardware_xids_then_ib(monkeypatch: pytest.MonkeyPatch) -> None:
    xid = _node("gpu-01")
    xid["health"] = "gpu_error"
    xid["xid_errors"] = [_xid(5, 79, "GPU fell off the bus", 5, True)]
    ib = _node("gpu-02", receive_errors=12)
    app_only = _node("gpu-03")
    app_only["health"] = "ok"
    app_only["xid_errors"] = [_xid(i, 31, "GPU memory page fault", 1, True) for i in range(4)]
    clean = _node("gpu-00")
    _install(monkeypatch, _payload(nodes=[clean, app_only, ib, xid]))

    result, output = _run("pc_123", "--sort", "errors", "--top", "3")

    assert result.exit_code == 0, result.output
    assert _order(output)[:3] == ["gpu-01", "gpu-02", "gpu-00"]
    assert "3 of 4 nodes" in output and "most errors first" in output


def test_nodes_scopes_by_list_or_hostlist(monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = [_node(f"gpu-{i:03d}") for i in (25, 31, 32, 33, 40)]
    dummy = _install(monkeypatch, _payload(nodes=nodes))

    result, output = _run("pc_123", "--nodes", "gpu-[025,031-032],gpu-099")

    assert result.exit_code == 0, result.output
    assert _order(output) == ["gpu-025", "gpu-031", "gpu-032"]
    assert "3 of 5 nodes" in output
    assert "Not GPU nodes of this cluster: gpu-099" in output
    # An older server ignores the parameter; the CLI picks the names out itself.
    assert dummy.metrics_calls[0]["params"]["nodes"] == "gpu-[025,031-032],gpu-099"


def test_scoping_cuts_the_json_nodes_and_keeps_their_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _spread_payload()
    payload["nodes"][0]["future_key"] = {"kept": True}
    _install(monkeypatch, payload)

    result = runner.invoke(
        app,
        ["factory", "metrics", "pc_123", "--json", "--sort", "min-clock", "--top", "1"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert [n["name"] for n in body["nodes"]] == ["gpu-041"]
    assert body["nodes"][0]["future_key"] == {"kept": True}
    assert body["cluster_id"] == "pc_123"


def test_expand_hostlist() -> None:
    expand = factory_clusters.expand_hostlist
    assert expand("a,b, a") == ["a", "b"]
    assert expand("gpu-[008-010,1]") == ["gpu-008", "gpu-009", "gpu-010", "gpu-1"]
    assert expand("r[1-2]n[1-2]") == ["r1n1", "r1n2", "r2n1", "r2n2"]
    for bad in ("gpu-[1-", "gpu-[a-b]", "gpu-[5-1]", " , "):
        with pytest.raises(ValueError):
            expand(bad)


@pytest.mark.parametrize(
    "args, message",
    [
        (["--sort", "hot"], "Invalid --sort 'hot'"),
        (["--top", "3"], "--top needs --sort"),
        (["--node", "gpu-01", "--sort", "temp"], "--node shows a single node"),
        (["--node", "gpu-01", "--nodes", "gpu-02"], "Pass only one of --node, --nodes and --job"),
        (["--nodes", "gpu-01", "--job", "8421"], "Pass only one of --node, --nodes and --job"),
        (["--nodes", "gpu-[1-"], "Invalid --nodes"),
    ],
)
def test_scoping_usage_errors_exit_2(
    monkeypatch: pytest.MonkeyPatch, args: List[str], message: str
) -> None:
    _install(monkeypatch, _payload())

    result, output = _run("pc_123", *args)

    assert result.exit_code == 2
    assert message in " ".join(output.split())


def test_cluster_option_is_an_alias_for_the_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch, _payload())

    result = runner.invoke(app, ["factory", "metrics", "--cluster", "pc_123"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert dummy.metrics_calls[0]["endpoint"] == METRICS_ENDPOINT

    result, _ = _run("pc_123", "--cluster", "pc_123")
    assert result.exit_code == 0, result.output

    result, output = _run("pc_123", "--cluster", "other")
    assert result.exit_code == 2
    assert "Two clusters given" in output

    result = runner.invoke(app, ["factory", "metrics", "--window", "6h"], env=TEST_ENV)
    assert result.exit_code == 2
    assert "Missing cluster" in strip_ansi(result.output)


def test_application_xids_are_counted_apart_and_summarised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _xid_payload()
    payload["nodes"][0]["xid_errors"].append(_xid(3, 31, "GPU memory page fault", 1, True))
    payload["nodes"][1]["xid_errors"] = [
        _xid(i, 31, "GPU memory page fault", 1, True) for i in (0, 1)
    ]
    _install(monkeypatch, payload)

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    rows = _rows(output)
    assert "2 (1 active) +1 app" in rows["gpu-01"]
    assert "+2 app" in rows["gpu-02"] and "active" not in rows["gpu-02"]
    assert "GPU memory page fault" not in output
    assert "3 application XIDs (31) on 2 nodes not listed" in " ".join(output.split())

    payload["nodes"] = payload["nodes"][:1]
    _install(monkeypatch, payload)
    result, output = _run("pc_123", "--node", "gpu-01")
    assert result.exit_code == 0, result.output
    detail = next(line for line in output.splitlines() if "GPU memory page fault" in line)
    assert "application" in detail and "active" not in detail


def _silent_node(name: str) -> Dict[str, Any]:
    return {"name": name, "gpu_type": "H100_80GB", "gpu_count": 8, "state": "draining"}


def test_a_drained_silent_node_reads_not_reporting(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload(nodes=[_node("gpu-01"), _silent_node("gpu-153")]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    rows = _rows(output)
    assert "draining" in rows["gpu-153"]
    assert _state_notes(output, "gpu-153").startswith("not reporting")
    assert "not reporting" not in rows["gpu-01"]

    _install(monkeypatch, _payload(nodes=[_silent_node("gpu-153")]))
    result, output = _run("pc_123", "--node", "gpu-153")
    assert result.exit_code == 0, result.output
    assert "gpu-153 is draining and not reporting (nothing reported in this window)" in " ".join(
        output.split()
    )
    assert "retry" not in output


def test_throttled_time_shows_next_to_temp_and_power(monkeypatch: pytest.MonkeyPatch) -> None:
    braking = _node("gpu-153")
    braking["window"] = {
        "gpu_power_violation_seconds": 56.0,
        "gpu_thermal_violation_seconds": 0.0,
        "gpu_temperature_max_celsius": 81.0,
    }
    # No window from this server: the current share of time stands in.
    hot = _node("gpu-075")
    hot["current"].update(gpu_thermal_violation_percent=12.4, gpu_power_violation_percent=0.2)
    clean = _node("gpu-01")
    clean["window"] = {"gpu_power_violation_seconds": 0.0, "gpu_thermal_violation_seconds": 0.0}
    _install(monkeypatch, _payload(nodes=[clean, hot, braking]))

    result, output = _run("pc_123")
    assert result.exit_code == 0, result.output
    rows = _rows(output)
    assert "4880 W (power brake 56s)" in rows["gpu-153"]
    assert "thermal" not in rows["gpu-153"] and "peak" not in rows["gpu-153"]
    assert "66°C (thermal 12%)" in rows["gpu-075"] and "brake" not in rows["gpu-075"]
    assert "brake" not in rows["gpu-01"] and "thermal" not in rows["gpu-01"]

    result, output = _run("pc_123", "--sort", "errors", "--top", "2")
    assert _order(output) == ["gpu-153", "gpu-075"]

    braking["gpus"] = [_gpu(0, 90.0)]
    braking["gpus"][0]["window"] = {"gpu_power_violation_seconds": 56.0}
    _install(monkeypatch, _payload(nodes=[braking]))
    result, output = _run("pc_123", "--node", "gpu-153")
    assert result.exit_code == 0, result.output
    assert "GPU POWER" in output and "(power brake 56s)" in output
    assert "66°C (peak 81°C)" in output
    gpu_row = next(line for line in output.splitlines() if line.strip().startswith("0 "))
    assert "(power brake 56s)" in gpu_row


def test_reporting_state_is_legible(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timedelta, timezone

    silent = _silent_node("gpu-153")
    silent.update(
        reporting="not_reporting",
        slurm_reason="PSU swap, power brake retest",
        last_reported_at=(datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(),
    )
    host_only = _node("gpu-02")
    host_only["reporting"] = "host_only"
    gpu_only = _node("gpu-03")
    gpu_only["reporting"] = "gpu_only"
    fine = _node("gpu-01")
    fine["reporting"] = "reporting"
    _install(monkeypatch, _payload(nodes=[fine, host_only, gpu_only, silent]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    rows = _rows(output)
    assert "draining" in rows["gpu-153"]
    notes = _state_notes(output, "gpu-153")
    assert notes == '"PSU swap, power brake retest" not reporting (last 3h ago)'
    assert _state_notes(output, "gpu-02") == "GPU exporter silent"
    assert _state_notes(output, "gpu-03") == "host exporter silent"
    assert _state_notes(output, "gpu-01") == ""
    assert "silent" not in rows["gpu-01"] and "reporting" not in rows["gpu-01"]

    _install(monkeypatch, _payload(nodes=[silent]))
    result, output = _run("pc_123", "--node", "gpu-153")
    assert "not reporting (last reported 3h ago)" in " ".join(output.split())


def test_server_reported_reporting_wins_over_the_heuristic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quiet = _silent_node("gpu-01")
    quiet["reporting"] = "reporting"
    _install(monkeypatch, _payload(nodes=[quiet]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "not reporting" not in output


def test_xid_category_decides_what_counts_as_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node("gpu-01")
    node["health"] = "ok"
    node["xid_errors"] = [
        {**_xid(1, 13, "Graphics engine exception", 2, True), "category": "application"},
        {**_xid(2, 31, "GPU memory page fault", 2, True), "category": "application"},
        {**_xid(3, 94, "Contained ECC error", 9, False), "category": "hardware"},
    ]
    _install(monkeypatch, _payload(nodes=[node]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "1 +2 app" in _rows(output)["gpu-01"]
    assert "Contained ECC error" in output and "Graphics engine exception" not in output
    assert "2 application XIDs (13, 31) on 1 node not listed" in " ".join(output.split())


def _ib_event(device: str, counter: str, minutes_ago: int, count: int = 1) -> Dict[str, Any]:
    from datetime import datetime, timedelta, timezone

    last = datetime(2026, 12, 9, 21, 14, tzinfo=timezone.utc) - timedelta(minutes=minutes_ago)
    first = last - timedelta(minutes=4)
    return {
        "device": device,
        "port": "1",
        "counter": counter,
        "first_seen": first.isoformat().replace("+00:00", "Z"),
        "last_seen": last.isoformat().replace("+00:00", "Z"),
        "count": count,
        "resolution_seconds": 120,
    }


def test_ib_events_are_listed_with_utc_times(monkeypatch: pytest.MonkeyPatch) -> None:
    flapping = _node("gpu-104")
    flapping["ib_events"] = [
        _ib_event("mlx5_6", "link_downed", 0, 2),
        _ib_event("mlx5_6", "symbol_errors", 30, 340),
    ]
    quiet = _node("gpu-01")
    quiet["ib_events"] = []
    _install(monkeypatch, _payload(nodes=[quiet, flapping]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    for header in ("IB EVENT", "FROM (UTC)", "TO (UTC)"):
        assert header in output
    events = [line for line in output.splitlines() if line.startswith("gpu-104") and "mlx5" in line]
    assert "link down" in events[0] and "~2" in events[0]
    assert "12-09 21:10" in events[0] and "12-09 21:14" in events[0]
    assert "symbol errors" in events[1] and "~340" in events[1]
    assert "times are step ends, 2min resolution" in output


def test_ib_events_failed_read_and_older_server(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _node("gpu-01", with_gpus=True)
    failed["ib_events"] = None
    _install(monkeypatch, _payload(nodes=[failed]))
    result, output = _run("pc_123", "--node", "gpu-01")
    assert "IB events could not be read" in output

    _install(monkeypatch, _payload(nodes=[_node("gpu-01", with_gpus=True)]))
    result, output = _run("pc_123", "--node", "gpu-01")
    assert "IB EVENT" not in output and "could not be read" not in output


def test_cluster_view_caps_ib_events(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node("gpu-121")
    node["ib_events"] = [_ib_event("mlx5_6", "receive_errors", i * 5) for i in range(25)]
    _install(monkeypatch, _payload(nodes=[node]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert sum(1 for line in output.splitlines() if "receive errors" in line) == 20
    assert "5 older not shown" in output


def test_nodes_uses_the_server_filter_and_warns_on_missing_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload(nodes=[_node("gpu-025"), _node("gpu-031")], missing_nodes=["gpu-999"])
    dummy = _install(monkeypatch, payload)

    result, output = _run("pc_123", "--nodes", "gpu-025, gpu-031,gpu-999")

    assert result.exit_code == 0, result.output
    assert dummy.metrics_calls[0]["params"]["nodes"] == "gpu-025, gpu-031,gpu-999"
    assert _order(output) == ["gpu-025", "gpu-031"]
    assert output.count("gpu-999") == 1
    assert "Not GPU nodes of this cluster: gpu-999" in output


def test_job_scopes_to_its_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _payload(nodes=[_node("gpu-025"), _node("gpu-031")], missing_nodes=["cpu-01"])
    dummy = _install(monkeypatch, payload)

    result, output = _run("pc_123", "--job", "8421", "--sort", "temp")

    assert result.exit_code == 0, result.output
    params = dummy.metrics_calls[0]["params"]
    assert params["slurm_job_id"] == 8421 and "nodes" not in params
    assert "research-h100 · Slurm job 8421 · 2 nodes, 16 GPUs · hottest first" in output
    assert "Not GPU nodes of this cluster: cpu-01" in output

    result = runner.invoke(
        app, ["factory", "metrics", "pc_123", "--job", "8421", "--json"], env=TEST_ENV
    )
    assert json.loads(result.stdout)["missing_nodes"] == ["cpu-01"]


def test_job_is_refused_by_an_older_server(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _payload())

    result, output = _run("pc_123", "--job", "8421")

    assert result.exit_code == 1
    assert "does not support --job yet" in " ".join(output.split())


@pytest.mark.parametrize(
    "error, exit_code, message",
    [
        (NotFoundError("HTTP 404: Slurm job not found"), 3, "Slurm job 8421 was not found"),
        (
            APIError("HTTP 422: The Slurm job holds no nodes"),
            2,
            "The server rejected --job 8421: The Slurm job holds no nodes",
        ),
        (
            ServerError("HTTP 503: Slurm could not be reached to look up the job"),
            1,
            "Could not look up Slurm job 8421",
        ),
        (
            ServerError("HTTP 503: Service Unavailable"),
            5,
            "the metrics store can't be reached",
        ),
    ],
)
def test_job_errors_are_specific(
    monkeypatch: pytest.MonkeyPatch, error: Exception, exit_code: int, message: str
) -> None:
    _install(monkeypatch, error)

    result, output = _run("pc_123", "--job", "8421")

    assert result.exit_code == exit_code
    assert message in " ".join(output.split())


def test_nodes_404_says_none_matched(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, NotFoundError("HTTP 404: Not Found"))

    result, output = _run("pc_123", "--nodes", "gpu-[900-901]")

    assert result.exit_code == 3
    assert "None of --nodes 'gpu-[900-901]' is a GPU node" in " ".join(output.split())


def test_slurm_reason_shows_in_the_metrics_state(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node("gpu-075", state="draining")
    node["slurm_reason"] = "DC fan"
    _install(monkeypatch, _payload(nodes=[node]))

    result, output = _run("pc_123")

    assert result.exit_code == 0, result.output
    assert "draining" in _rows(output)["gpu-075"]
    assert _state_notes(output, "gpu-075") == '"DC fan"'


def test_errors_sort_trusts_zero_window_seconds_over_percents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calm = _node("gpu-01")
    calm["window"] = {"gpu_power_violation_seconds": 0.0, "gpu_thermal_violation_seconds": 0.0}
    calm["current"]["gpu_power_violation_percent"] = 80.0
    braked = _node("gpu-02")
    braked["window"] = {"gpu_power_violation_seconds": 30.0}
    _install(monkeypatch, _payload(nodes=[calm, braked]))

    result, output = _run("pc_123", "--sort", "errors")

    assert result.exit_code == 0, result.output
    assert _order(output) == ["gpu-02", "gpu-01"]


def test_node_with_a_silent_gpu_exporter_does_not_say_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node("gpu-02")
    node["reporting"] = "host_only"
    _install(monkeypatch, _payload(nodes=[node]))

    result, output = _run("pc_123", "--node", "gpu-02")

    assert result.exit_code == 0, result.output
    assert "retry" not in output
    assert "GPU exporter is silent, so there is no per-GPU breakdown" in " ".join(output.split())

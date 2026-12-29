"""Tests for `prime factory k8s logs` and `prime factory k8s logs targets`.

Every APIClient talks to an httpx.MockTransport that routes by path, so the
query parameters the CLI sends are checked exactly as the platform sees them.
"""

import json
from typing import Any, Dict, List

import httpx
import pytest
from prime_cli.commands import factory_k8s_logs as logs_cmd
from prime_cli.core.client import APIClient
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "PRIME_API_KEY": "dummy",
    "PRIME_DISABLE_VERSION_CHECK": "1",
    "COLUMNS": "200",
}


class FakePlatform:
    def __init__(self) -> None:
        self.routes: Dict[str, Any] = {}
        self.requests: List[httpx.Request] = []

    def on(self, path: str, *responses: Any) -> None:
        """Answer `path` with each response in turn, the last one repeating."""
        self.routes[path] = list(responses)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self.routes.get(request.url.path)
        if not queue:
            return httpx.Response(404, json={"detail": "Not Found"})
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        return answer(request) if callable(answer) else answer

    def params(self, path: str) -> List[Dict[str, str]]:
        return [dict(r.url.params) for r in self.requests if r.url.path == path]


@pytest.fixture
def platform(monkeypatch, tmp_path):
    fake = FakePlatform()
    monkeypatch.setenv("HOME", str(tmp_path))
    original_init = APIClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(fake.handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)
    monkeypatch.setattr(logs_cmd.time, "sleep", lambda _s: None)
    return fake


LOGS = "/api/v1/factory/k8s/logs"
STREAM = "/api/v1/factory/k8s/logs/stream"
TARGETS = "/api/v1/factory/k8s/logs/targets"
CLUSTERS = "/api/v1/clusters"


def _line(ts: str, text: str, pod: str = "trainer-0", namespace: str = "res-alice") -> Dict:
    return {
        "ts": ts,
        "cluster": "c1",
        "namespace": namespace,
        "pod": pod,
        "container": "main",
        "line": text,
    }


def _page(lines, next_cursor=None, truncated=False, namespaces=("res-alice",)):
    return httpx.Response(
        200,
        json={
            "lines": lines,
            "next_cursor": next_cursor,
            "truncated": truncated,
            "namespaces": list(namespaces),
        },
    )


def _ndjson(*objects: Dict) -> httpx.Response:
    body = "".join(json.dumps(o) + "\n" for o in objects)
    return httpx.Response(200, text=body, headers={"content-type": "application/x-ndjson"})


def _run(*args: str):
    return runner.invoke(app, ["factory", "k8s", "logs", *args], env=TEST_ENV)


def test_prints_lines_oldest_first_with_source(platform):
    platform.on(
        LOGS,
        _page(
            [
                _line("2026-12-29T12:00:02.123456789Z", "step 2"),
                _line("2026-12-29T12:00:01Z", "step 1", pod="trainer-1"),
            ]
        ),
    )
    result = _run("c1")
    assert result.exit_code == 0, result.output
    out = strip_ansi(result.stdout).splitlines()
    assert out == [
        "2026-12-29T12:00:01.000Z res-alice/trainer-1/main  step 1",
        "2026-12-29T12:00:02.123Z res-alice/trainer-0/main  step 2",
    ]
    assert platform.params(LOGS) == [{"cluster": "c1", "tail": "200"}]


def test_filters_are_passed_through(platform):
    platform.on(LOGS, _page([]))
    result = _run(
        "c1",
        "--pool",
        "pool-a",
        "--namespace",
        "res-alice",
        "--pod",
        "trainer-0",
        "--container",
        "main",
        "--all",
        "--start",
        "2026-12-01T00:00:00Z",
        "--end",
        "2026-12-02T00:00:00Z",
        "--tail",
        "50",
        "--search",
        "NCCL error",
    )
    assert result.exit_code == 0, result.output
    assert platform.params(LOGS) == [
        {
            "cluster": "c1",
            "pool_id": "pool-a",
            "namespace": "res-alice",
            "pod": "trainer-0",
            "container": "main",
            "all": "true",
            "start": "2026-12-01T00:00:00Z",
            "end": "2026-12-02T00:00:00Z",
            "tail": "50",
            "search": "NCCL error",
        }
    ]
    assert "No log lines matched in res-alice." in result.stderr


def test_show_subcommand_is_the_same_command(platform):
    platform.on(LOGS, _page([_line("2026-12-29T12:00:01Z", "hi")]))
    result = _run("show", "c1", "--since", "15m")
    assert result.exit_code == 0, result.output
    assert platform.params(LOGS) == [{"cluster": "c1", "since": "15m", "tail": "200"}]


def test_tail_beyond_one_page_follows_the_cursor(platform, monkeypatch):
    first = [_line(f"2026-12-29T12:00:{i:02d}Z", f"a{i}") for i in range(3)]
    second = [_line(f"2026-12-29T11:00:{i:02d}Z", f"b{i}") for i in range(3)]
    platform.on(LOGS, _page(first, next_cursor="cur-1"), _page(second, next_cursor="cur-2"))
    monkeypatch.setattr(logs_cmd, "PAGE_MAX", 4)
    result = _run("c1", "--tail", "5", "--json")
    assert result.exit_code == 0, result.output
    sent = platform.params(LOGS)
    assert sent == [
        {"cluster": "c1", "tail": "4"},
        {"cluster": "c1", "tail": "2", "cursor": "cur-1"},
    ]
    body = json.loads(result.stdout)
    assert [entry["line"] for entry in body["lines"]] == ["a0", "a1", "a2", "b0", "b1"]
    assert body["next_cursor"] == "cur-2"
    assert body["namespaces"] == ["res-alice"]


def test_stops_paging_when_the_server_runs_out(platform):
    platform.on(LOGS, _page([_line("2026-12-29T12:00:00Z", "only")], next_cursor=None))
    result = _run("c1", "--tail", "9000", "--json")
    assert result.exit_code == 0, result.output
    assert platform.params(LOGS) == [{"cluster": "c1", "tail": "5000"}]


def test_truncated_result_says_so(platform):
    platform.on(LOGS, _page([_line("2026-12-29T12:00:00Z", "x")], truncated=True))
    result = _run("c1", "--tail", "1")
    assert result.exit_code == 0, result.output
    assert "Showing the latest 1 lines; more match." in strip_ansi(result.stderr)


def test_json_prints_the_response(platform):
    entry = _line("2026-12-29T12:00:00Z", "<b>[red]not markup[/red]")
    platform.on(LOGS, _page([entry]))
    result = _run("c1", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "lines": [entry],
        "next_cursor": None,
        "truncated": False,
        "namespaces": ["res-alice"],
    }


def test_log_text_is_not_rich_markup(platform):
    platform.on(LOGS, _page([_line("2026-12-29T12:00:00Z", "[red]boom[/red]")]))
    result = _run("c1")
    assert result.exit_code == 0, result.output
    assert "[red]boom[/red]" in result.stdout


def test_defaults_to_the_only_reservation_cluster(platform):
    platform.on(
        CLUSTERS,
        httpx.Response(
            200, json={"clusters": [{"cluster": "c1", "reservations": [{"pool": "a"}]}]}
        ),
    )
    platform.on(LOGS, _page([]))
    result = _run()
    assert result.exit_code == 0, result.output
    assert platform.params(LOGS) == [{"cluster": "c1", "tail": "200"}]


def test_options_without_a_cluster_still_default(platform):
    platform.on(CLUSTERS, httpx.Response(200, json={"clusters": [{"cluster": "c1"}]}))
    platform.on(LOGS, _page([]))
    result = _run("--pod", "trainer-0")
    assert result.exit_code == 0, result.output
    assert platform.params(LOGS) == [{"cluster": "c1", "pod": "trainer-0", "tail": "200"}]


def test_several_clusters_lists_the_choices(platform):
    platform.on(
        CLUSTERS,
        httpx.Response(200, json={"clusters": [{"cluster": "c2"}, {"cluster": "c1"}]}),
    )
    result = _run()
    assert result.exit_code == 2
    assert "pass one of: c1, c2" in strip_ansi(result.stderr)
    assert platform.params(LOGS) == []


def test_cluster_lookup_unauthorized_is_reported_as_such(platform):
    platform.on(CLUSTERS, httpx.Response(401, json={"detail": "Invalid API key"}))
    result = _run("--json")
    assert result.exit_code == 4
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "unauthorized"
    assert "Invalid API key" in error["message"]


def test_targets_hints_name_the_targets_command(platform):
    platform.on(
        CLUSTERS,
        httpx.Response(200, json={"clusters": [{"cluster": "c2"}, {"cluster": "c1"}]}),
    )
    result = _run("targets")
    assert result.exit_code == 2
    assert "For example: prime factory k8s logs targets c1" in strip_ansi(result.stderr)


def test_no_reservations(platform):
    platform.on(CLUSTERS, httpx.Response(200, json={"clusters": []}))
    result = _run("--json")
    assert result.exit_code == 3
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "not_found"
    assert "not a member of any Kubernetes reservation" in error["message"]


def test_forbidden_all_explains_admin(platform):
    platform.on(LOGS, httpx.Response(403, json={"detail": "Not permitted"}))
    result = _run("c1", "--all")
    assert result.exit_code == 4
    err = strip_ansi(result.stderr)
    assert "Not permitted" in err
    assert "team admin rights" in err


def test_forbidden_own_points_at_targets(platform):
    platform.on(LOGS, httpx.Response(403, json={"detail": "No readable namespaces"}))
    result = _run("c1", "--json")
    assert result.exit_code == 4
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "forbidden"
    assert "prime factory k8s logs targets c1" in error["message"]
    assert result.stdout == ""


def test_unknown_cluster(platform):
    platform.on(LOGS, httpx.Response(404, json={"detail": "Cluster not found"}))
    result = _run("nope")
    assert result.exit_code == 3
    err = strip_ansi(result.stderr)
    assert "Cluster 'nope' was not found, or you are not a member of its team." in err


def test_platform_without_the_route(platform):
    result = _run("c1")
    assert result.exit_code == 3
    assert "doesn't serve reservation logs yet" in strip_ansi(result.stderr)


def test_log_store_unavailable(platform):
    platform.on(LOGS, httpx.Response(503, json={"detail": "loki down"}))
    result = _run("c1", "--json")
    assert result.exit_code == 5
    assert json.loads(result.stderr)["error"]["code"] == "logs_unavailable"


def test_bad_parameters_show_the_platform_message(platform):
    platform.on(LOGS, httpx.Response(400, json={"detail": "since must be at most 720h"}))
    result = _run("c1", "--since", "900h")
    assert result.exit_code == 2
    assert "since must be at most 720h" in strip_ansi(result.stderr)


def test_unauthorized_names_the_scope(platform):
    platform.on(LOGS, httpx.Response(401, json={"detail": "Missing scope"}))
    result = _run("c1")
    assert result.exit_code == 4
    assert "factory:read" in strip_ansi(result.stderr)


def _interrupt(_request):
    raise KeyboardInterrupt


def test_follow_json_passes_ndjson_through(platform):
    first = _line("2026-12-29T12:00:00Z", "one")
    second = _line("2026-12-29T12:00:01Z", "two")
    platform.on(
        STREAM,
        _ndjson(first, {"type": "heartbeat"}, second),
        _interrupt,
    )
    result = _run("c1", "--follow", "--json", "--pod", "trainer-0")
    assert result.exit_code == 0, result.output
    assert [json.loads(raw) for raw in result.stdout.splitlines()] == [first, second]
    assert platform.params(STREAM)[0] == {"cluster": "c1", "pod": "trainer-0"}


def test_follow_reconnects_from_the_newest_line_without_repeats(platform):
    a = _line("2026-12-29T12:00:00Z", "a")
    b = _line("2026-12-29T12:00:05.5Z", "b")
    c = _line("2026-12-29T12:00:06Z", "c")
    platform.on(STREAM, _ndjson(a, b), _ndjson(b, c), _interrupt)
    result = _run("c1", "-f", "--since", "10m")
    assert result.exit_code == 0, result.output
    lines = [line.split("  ", 1)[1] for line in strip_ansi(result.stdout).splitlines()]
    assert lines == ["a", "b", "c"]
    sent = platform.params(STREAM)
    assert sent[0] == {"cluster": "c1", "since": "10m"}
    assert sent[1] == {"cluster": "c1", "start": "2026-12-29T12:00:05.5Z"}


def test_follow_keeps_repeated_lines_and_skips_only_the_replay(platform):
    same = _line("2026-12-29T12:00:00Z", "retrying")
    later = _line("2026-12-29T12:00:01Z", "done")
    platform.on(STREAM, _ndjson(same, same), _ndjson(same, same, same, later), _interrupt)
    result = _run("c1", "-f", "--json")
    assert result.exit_code == 0, result.output
    assert [json.loads(raw)["line"] for raw in result.stdout.splitlines()] == [
        "retrying",
        "retrying",
        "retrying",
        "done",
    ]


def test_follow_unparseable_timestamp_does_not_freeze_the_resume_point(platform):
    a = _line("2026-12-29T12:00:00Z", "a")
    bad = _line("not-a-time", "bad")
    b = _line("2026-12-29T12:00:03Z", "b")
    platform.on(STREAM, _ndjson(a, bad, b), _interrupt)
    result = _run("c1", "-f", "--json")
    assert result.exit_code == 0, result.output
    assert [json.loads(raw)["line"] for raw in result.stdout.splitlines()] == ["a", "bad", "b"]
    assert platform.params(STREAM)[1] == {"cluster": "c1", "start": "2026-12-29T12:00:03Z"}


def test_follow_gives_up_on_a_stream_that_keeps_closing(platform):
    platform.on(STREAM, _ndjson())
    result = _run("c1", "-f")
    assert result.exit_code == 1
    assert "keeps closing" in strip_ansi(result.stderr)
    assert len(platform.params(STREAM)) == logs_cmd.MAX_QUICK_RECONNECTS


def test_follow_http_error_is_final(platform):
    platform.on(STREAM, httpx.Response(403, json={"detail": "Not permitted"}))
    result = _run("c1", "-f", "--all", "--json")
    assert result.exit_code == 4
    assert "team admin rights" in json.loads(result.stderr)["error"]["message"]
    assert len(platform.params(STREAM)) == 1


def test_follow_survives_a_dropped_connection(platform):
    def drop(request):
        raise httpx.ReadError("connection reset", request=request)

    line = _line("2026-12-29T12:00:00Z", "after drop")
    platform.on(STREAM, drop, _ndjson(line), _interrupt)
    result = _run("c1", "-f", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == line


def test_follow_rejects_end(platform):
    result = _run("c1", "-f", "--end", "2026-12-29T00:00:00Z")
    assert result.exit_code == 2
    assert platform.requests == []


def test_targets_table(platform):
    platform.on(
        TARGETS,
        httpx.Response(
            200,
            json={
                "cluster": "c1",
                "scope": "own",
                "namespaces": [
                    {
                        "namespace": "res-alice",
                        "pool_id": "pool-a",
                        "user_email": "alice@example.com",
                        "grant_created_at": "2026-12-01T10:30:00Z",
                        "grant_revoked_at": None,
                    }
                ],
            },
        ),
    )
    result = _run("targets", "c1")
    assert result.exit_code == 0, result.output
    out = strip_ansi(result.stdout)
    for text in ("res-alice", "pool-a", "alice@example.com", "2026-12-01 10:30 UTC"):
        assert text in out
    assert "Scope: your own reservations. Logs are kept for 30 days." in out
    assert platform.params(TARGETS) == [{"cluster": "c1"}]


def test_targets_json_defaults_cluster(platform):
    body = {"cluster": "c1", "scope": "team", "namespaces": []}
    platform.on(CLUSTERS, httpx.Response(200, json={"clusters": [{"cluster": "c1"}]}))
    platform.on(TARGETS, httpx.Response(200, json=body))
    result = _run("targets", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == body


def test_help_mentions_scope_and_retention():
    result = runner.invoke(app, ["factory", "k8s", "logs", "show", "--help"], env=TEST_ENV)
    assert result.exit_code == 0
    text = " ".join(strip_ansi(result.stdout).split())
    assert "factory:read" in text
    assert "kept for 30 days" in text

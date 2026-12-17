"""Tests for `prime factory reboot`."""

import json
from typing import Any, Dict, List, Optional

import httpx
import pytest
from prime_cli.client import APIClient
from prime_cli.commands import factory_node_reboot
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

CLUSTER_ID = "cmabc123def456ghi789jkl0"
NODE = "gpu-node-07"
REBOOT_PATH = f"/api/v1/model-factory/clusters/{CLUSTER_ID}/nodes/{NODE}/reboot"
STATUS_PATH = "/api/v1/factory/status"
REQUESTED_AT = "2026-12-02T09:50:00Z"


def _status(
    display_name: str = "research-h100", reboot_supported: Optional[bool] = None
) -> Dict[str, Any]:
    cluster: Dict[str, Any] = {
        "id": CLUSTER_ID,
        "display_name": display_name,
        "allocations": [],
        "sources": [],
    }
    if reboot_supported is not None:
        cluster["reboot_supported"] = reboot_supported
    return {"schema_version": 1, "as_of": "2026-12-02T09:45:00Z", "clusters": [cluster]}


class _StubConfig:
    def __init__(self, team_id: Optional[str]) -> None:
        self.team_id = team_id


class _FakeServer:
    """Serves `/factory/status` and answers reboot requests with ``reboot``."""

    def __init__(self, reboot: httpx.Response) -> None:
        self.reboot = reboot
        self.status = httpx.Response(200, json=_status())
        self.requests: List[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "GET" and request.url.path == STATUS_PATH:
            return self.status
        if request.method == "POST" and request.url.path == REBOOT_PATH:
            return self.reboot
        return httpx.Response(404, json={"detail": "Not Found"})

    @property
    def status_requests(self) -> List[httpx.Request]:
        return [r for r in self.requests if r.url.path == STATUS_PATH]

    @property
    def reboot_requests(self) -> List[httpx.Request]:
        return [r for r in self.requests if r.method == "POST"]


def _install(
    monkeypatch: pytest.MonkeyPatch,
    reboot: Optional[httpx.Response] = None,
    team_id: Optional[str] = "team-1",
) -> _FakeServer:
    server = _FakeServer(
        reboot or httpx.Response(200, json={"nodeName": NODE, "requestedAt": REQUESTED_AT})
    )
    original_init = APIClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(server.handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)
    monkeypatch.setattr(
        "prime_cli.commands.factory_node_reboot.Config", lambda: _StubConfig(team_id)
    )
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))
    monkeypatch.setattr(factory_node_reboot.console, "width", 240)
    return server


def _invoke(args: List[str], input: Optional[str] = None):
    return runner.invoke(app, ["factory", "reboot", *args], env=TEST_ENV, input=input)


def _out(result) -> str:
    return " ".join(strip_ansi(result.output).split())


def test_reboot_with_confirm_sends_request_and_shows_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 0, result.output
    [request] = server.reboot_requests
    assert json.loads(request.content) == {"confirmNodeName": NODE}
    out = _out(result)
    assert "graceful reboot" in out
    assert "drains the node from Slurm and Kubernetes" in out
    assert "up to about 15 minutes" in out
    assert f"Reboot requested for node '{NODE}'" in out
    assert f"State: reboot pending (requested {REQUESTED_AT})" in out


def test_reboot_interactive_prompt_requires_typing_the_node_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE], input=f"{NODE}\n")

    assert result.exit_code == 0, result.output
    assert f"Type the node name ({NODE}) to confirm" in result.output
    assert len(server.reboot_requests) == 1


def test_reboot_resolves_cluster_display_name(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke(["research-h100", NODE, "--confirm", NODE])

    assert result.exit_code == 0, result.output
    assert server.reboot_requests[0].url.path == REBOOT_PATH
    assert f"research-h100 ({CLUSTER_ID})" in _out(result)


def test_reboot_json_keeps_stdout_pure(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE, "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"nodeName": NODE, "requestedAt": REQUESTED_AT}
    assert "15 minutes" in result.stderr


def test_reboot_confirm_mismatch_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", "gpu-node-08"])

    assert result.exit_code == 2
    assert "does not match node 'gpu-node-07'" in _out(result)
    assert "Nothing was requested" in _out(result)
    assert server.requests == []


def test_reboot_prompt_mismatch_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE], input="gpu-node-7\n")

    assert result.exit_code == 2
    assert "does not match node" in _out(result)
    assert server.reboot_requests == []


def test_reboot_confirm_must_match_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", f" {NODE}"])

    assert result.exit_code == 2
    assert server.requests == []


def test_reboot_yes_does_not_bypass_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE, "--yes"])

    assert result.exit_code != 0
    assert server.reboot_requests == []


def test_reboot_without_input_is_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE], input="")

    assert result.exit_code != 0
    assert server.reboot_requests == []


def test_reboot_rejects_invalid_node_name(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, "../nodes", "--confirm", "../nodes"])

    assert result.exit_code == 2
    assert "not a valid node name" in _out(result)
    assert server.requests == []


def test_reboot_server_side_mismatch_shows_api_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        httpx.Response(400, json={"detail": "The typed node name does not match this node."}),
    )

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 2
    assert "The typed node name does not match this node." in _out(result)


def test_reboot_already_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        httpx.Response(409, json={"detail": "A reboot is already pending for this node."}),
    )

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 6
    assert "A reboot is already pending for this node." in _out(result)


def test_reboot_already_pending_json_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        httpx.Response(409, json={"detail": "A reboot is already pending for this node."}),
    )

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE, "--json"])

    assert result.exit_code == 6
    assert result.stdout == ""
    error = json.loads(result.stderr.strip().splitlines()[-1])
    assert error == {
        "error": {
            "code": "already_pending",
            "message": "A reboot is already pending for this node.",
        }
    }


def test_reboot_forbidden_for_non_admin(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch, httpx.Response(403, json={"detail": "Only team admins can reboot nodes."})
    )

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 4
    assert "Only team admins can reboot nodes." in _out(result)


def test_reboot_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, httpx.Response(404, json={"detail": "Node not found"}))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 3
    assert f"node '{NODE}' was not found" in _out(result)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(
            503,
            json={"detail": "ApiException (403) Reason: Forbidden: nodes is forbidden: VAP denied"},
        ),
        httpx.Response(500, text="<html>Traceback (most recent call last): kubernetes</html>"),
    ],
)
def test_reboot_infra_errors_hide_backend_detail(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response
) -> None:
    _install(monkeypatch, response)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 5
    out = _out(result)
    assert "The cluster could not be reached. Try again in a few minutes." in out
    assert "ApiException" not in out
    assert "Traceback" not in out
    assert "kubernetes" not in out


def test_reboot_timeout_says_request_may_have_landed(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=_status())

    monkeypatch.setattr(server, "handle", handle)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 1
    assert "may still have been requested" in _out(result)


def test_reboot_long_4xx_body_is_not_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, httpx.Response(400, text="<html>proxy error</html>"))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 2
    assert "This node can't be rebooted from here." in _out(result)
    assert "proxy" not in _out(result)


def test_reboot_by_cluster_id_skips_status_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 0, result.output
    assert server.status_requests == []
    assert len(server.reboot_requests) == 1


def test_reboot_id_shaped_display_name_resolves_after_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(200, json=_status(display_name="researchclusterhundred"))

    result = _invoke(["researchclusterhundred", NODE, "--confirm", NODE])

    assert result.exit_code == 0, result.output
    assert [r.url.path for r in server.reboot_requests] == [
        f"/api/v1/model-factory/clusters/researchclusterhundred/nodes/{NODE}/reboot",
        REBOOT_PATH,
    ]


def test_reboot_lookup_failure_hides_backend_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(
        502, text="<html>upstream connect error: kubernetes apiserver</html>"
    )

    result = _invoke(["1", NODE, "--confirm", NODE])

    assert result.exit_code == 5
    out = _out(result)
    assert "Could not look up cluster '1'" in out
    assert "upstream" not in out
    assert "kubernetes" not in out
    assert server.reboot_requests == []


def test_reboot_lookup_failure_does_not_send_a_display_name_as_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(503, json={"detail": "Failed to retrieve factory status"})

    result = _invoke(["research-h100", NODE, "--confirm", NODE])

    assert result.exit_code == 5
    assert "Could not look up cluster 'research-h100'" in _out(result)
    assert server.reboot_requests == []


def test_reboot_not_found_without_team_explains_name_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch, team_id=None)

    result = _invoke(["research-h100", NODE, "--confirm", NODE])

    assert result.exit_code == 3
    assert "No team is selected" in _out(result)
    assert "prime switch" in _out(result)
    assert server.status_requests == []


def test_reboot_unauthorized_names_the_write_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, httpx.Response(401, json={"detail": "Insufficient scope"}))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 4
    assert "factory:write" in _out(result)


def test_reboot_rate_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, httpx.Response(429, json={"detail": "Rate limit exceeded"}))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 1
    assert "Too many reboot requests" in _out(result)


UNSUPPORTED_DETAIL = "Node reboot is not available on this cluster."


def test_reboot_fails_fast_when_status_says_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(200, json=_status(reboot_supported=False))

    result = _invoke(["research-h100", NODE])

    assert result.exit_code == 7
    out = _out(result)
    assert "Node reboot is not available on cluster 'research-h100'" in out
    assert "Nothing was requested" in out
    assert "Type the node name" not in out
    assert server.reboot_requests == []


def test_reboot_unsupported_json_error(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(200, json=_status(reboot_supported=False))

    result = _invoke(["1", NODE, "--confirm", NODE, "--json"])

    assert result.exit_code == 7
    assert result.stdout == ""
    error = json.loads(result.stderr.strip().splitlines()[-1])
    assert error["error"]["code"] == "not_supported"
    assert server.reboot_requests == []


def test_reboot_proceeds_when_status_says_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(200, json=_status(reboot_supported=True))

    result = _invoke(["research-h100", NODE], input=f"{NODE}\n")

    assert result.exit_code == 0, result.output
    assert len(server.reboot_requests) == 1


def test_reboot_route_422_is_not_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _install(monkeypatch, httpx.Response(422, json={"detail": UNSUPPORTED_DETAIL}))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 7
    assert f"Node reboot is not available on cluster '{CLUSTER_ID}'" in _out(result)
    assert server.status_requests == []
    assert len(server.reboot_requests) == 1


def test_reboot_route_422_json_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, httpx.Response(422, json={"detail": UNSUPPORTED_DETAIL}))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE, "--json"])

    assert result.exit_code == 7
    error = json.loads(result.stderr.strip().splitlines()[-1])
    assert error["error"]["code"] == "not_supported"


def test_reboot_id_404_on_unsupported_cluster_stays_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch, httpx.Response(404, json={"detail": "Node not found"}))
    server.status = httpx.Response(200, json=_status(reboot_supported=False))

    result = _invoke([CLUSTER_ID, NODE, "--confirm", NODE])

    assert result.exit_code == 3
    assert "not available" not in _out(result)
    assert len(server.reboot_requests) == 1


def test_reboot_id_shaped_display_name_unsupported_after_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _install(monkeypatch)
    server.status = httpx.Response(
        200, json=_status(display_name="researchclusterhundred", reboot_supported=False)
    )

    result = _invoke(["researchclusterhundred", NODE, "--confirm", NODE])

    assert result.exit_code == 7
    assert "Node reboot is not available on cluster 'researchclusterhundred'" in _out(result)
    assert len(server.reboot_requests) == 1

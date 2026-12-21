"""Tests for `prime limits` and its `/api/v1/limits` client."""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import pytest
from prime_cli.api.limits import LimitsClient
from prime_cli.commands import limits as limits_cmd
from prime_cli.core import APIClient, APIError
from prime_cli.main import app
from prime_cli.utils.formatters import sanitize_terminal_text, strip_ansi
from typer.testing import CliRunner

BASE = "https://api.limits.test"
TEAM_ID = "c" + "a" * 24

Route = Tuple[str, str]
Handler = Callable[[httpx.Request], httpx.Response]


def _request_payload(**overrides: Any) -> Dict[str, Any]:
    payload = {
        "id": "req_1",
        "wallet_id": "wal_1",
        "team_id": None,
        "limit_key": "instances",
        "label": "Instances",
        "unit": "instances",
        "current_value": 4,
        "requested_value": 24,
        "approved_value": None,
        "reason": "Scaling our eval fleet",
        "status": "pending",
        "reviewer_note": None,
        "reviewed_at": None,
        "requested_by_user_id": "user_1",
        "created_at": "2026-12-01T10:00:00Z",
        "updated_at": "2026-12-01T10:00:00Z",
    }
    payload.update(overrides)
    return payload


def _limit(key: str, **overrides: Any) -> Dict[str, Any]:
    payload = {
        "key": key,
        "label": key.replace("_", " ").title(),
        "description": f"{key} description",
        "category": "compute",
        "unit": "instances",
        "current_value": 4,
        "default_value": 2,
        "current_usage": 1,
        "requestable": True,
        "max_requestable_value": 10000,
        "pending_request": None,
    }
    payload.update(overrides)
    return payload


def _limits_payload(team_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "wallet_id": "wal_1",
        "team_id": team_id,
        "limits": [
            _limit("instances"),
            _limit(
                "vm_sandboxes",
                label="VM sandboxes",
                category="sandboxes",
                unit="VMs",
                current_value=4096,
                default_value=4096,
                current_usage=None,
                max_requestable_value=100000,
                pending_request=_request_payload(
                    id="req_pending",
                    limit_key="vm_sandboxes",
                    label="VM sandboxes",
                    unit="VMs",
                    current_value=4096,
                    requested_value=8192,
                ),
            ),
            _limit(
                "hourly_spend_usd",
                label="Hourly spend",
                category="billing",
                unit="USD/hour",
                current_value=50,
                default_value=50,
                current_usage=12.5,
                requestable=True,
                max_requestable_value=100000,
            ),
            _limit(
                "vm_sandbox_creation_burst",
                label="VM sandbox creation burst",
                category="sandboxes",
                unit="VMs",
                current_value=192,
                default_value=192,
                current_usage=None,
                requestable=False,
                max_requestable_value=100000,
            ),
        ],
    }


class FakeAPI:
    """Routes httpx requests by (method, raw path) and records them."""

    def __init__(self) -> None:
        self.routes: Dict[Route, Handler] = {}
        self.calls: List[httpx.Request] = []

    def on(self, method: str, path: str, status: int = 200, body: Any = None) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, json=body)

        self.routes[(method, "/api/v1" + path)] = handler

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        raw_path = request.url.raw_path.decode().split("?", 1)[0]
        handler = self.routes.get((request.method, raw_path))
        if handler is None:
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")
        return handler(request)

    def calls_to(self, method: str, path: str) -> List[httpx.Request]:
        full = "/api/v1" + path
        return [
            c
            for c in self.calls
            if c.method == method and c.url.raw_path.decode().split("?", 1)[0] == full
        ]

    def only_call(self, method: str, path: str) -> httpx.Request:
        calls = self.calls_to(method, path)
        assert len(calls) == 1, [f"{c.method} {c.url}" for c in self.calls]
        return calls[0]


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path) -> FakeAPI:
    fake = FakeAPI()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRIME_API_KEY", "test-key")
    monkeypatch.setenv("PRIME_API_BASE_URL", BASE)
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.delenv("PRIME_TEAM_ID", raising=False)
    monkeypatch.setattr("prime_cli.core.Config.team_id", None)
    monkeypatch.setattr(limits_cmd, "_is_interactive", lambda: False)

    original_init = APIClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(fake.handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)
    return fake


@pytest.fixture
def interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits_cmd, "_is_interactive", lambda: True)


def _run(args: List[str], input: Optional[str] = None):
    return CliRunner().invoke(app, args, input=input, env={"COLUMNS": "200"})


def _plain(result) -> str:
    # Rich wraps long error/hint lines; collapse whitespace for substring checks.
    return " ".join(strip_ansi(result.output).split())


def _json_body(request: httpx.Request) -> Dict[str, Any]:
    return json.loads(request.content)


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


class TestLimitsClient:
    def test_list_limits_personal_omits_team_id(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = LimitsClient(APIClient()).list_limits()

        assert [lim.key for lim in result.limits] == [
            "instances",
            "vm_sandboxes",
            "hourly_spend_usd",
            "vm_sandbox_creation_burst",
        ]
        assert result.limits[1].current_usage is None
        assert result.limits[1].pending_request is not None
        assert result.limits[1].pending_request.id == "req_pending"
        request = api.only_call("GET", "/limits")
        assert dict(request.url.params) == {}
        assert request.headers["Authorization"] == "Bearer test-key"

    def test_list_limits_team(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload(TEAM_ID))

        result = LimitsClient(APIClient()).list_limits(team_id=TEAM_ID)

        assert result.team_id == TEAM_ID
        assert dict(api.only_call("GET", "/limits").url.params) == {"team_id": TEAM_ID}

    def test_create_request_body(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload())

        created = LimitsClient(APIClient()).create_request(
            "instances", 24, "  Scaling our eval fleet  "
        )

        assert created.id == "req_1"
        assert _json_body(api.only_call("POST", "/limits/requests")) == {
            "limit_key": "instances",
            "requested_value": 24,
            "reason": "Scaling our eval fleet",
            "team_id": None,
        }

    def test_create_request_team(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload(team_id=TEAM_ID))

        LimitsClient(APIClient()).create_request("instances", 24, "x" * 10, team_id=TEAM_ID)

        assert _json_body(api.only_call("POST", "/limits/requests"))["team_id"] == TEAM_ID

    def test_list_requests_params(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits/requests",
            body={"data": [_request_payload()], "total_count": 1, "offset": 5, "limit": 10},
        )

        page = LimitsClient(APIClient()).list_requests(
            team_id=TEAM_ID, status="pending", limit_key="instances", limit=10, offset=5
        )

        assert page.total_count == 1
        assert page.data[0].requested_value == 24
        assert dict(api.only_call("GET", "/limits/requests").url.params) == {
            "team_id": TEAM_ID,
            "status": "pending",
            "limit_key": "instances",
            "limit": "10",
            "offset": "5",
        }

    def test_list_requests_defaults(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests", body={"data": [], "total_count": 0})

        LimitsClient(APIClient()).list_requests()

        assert dict(api.only_call("GET", "/limits/requests").url.params) == {
            "limit": "50",
            "offset": "0",
        }

    def test_get_and_cancel_url_encode_request_id(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits/requests/req_1%3Fx%3D1%23top",
            body=_request_payload(id="req_1?x=1#top"),
        )
        api.on(
            "POST",
            "/limits/requests/req_1%3Fx%3D1%23top/cancel",
            body=_request_payload(id="req_1?x=1#top", status="canceled"),
        )
        client = LimitsClient(APIClient())

        assert client.get_request("req_1?x=1#top").id == "req_1?x=1#top"
        assert client.cancel_request("req_1?x=1#top").status == "canceled"
        api.only_call("GET", "/limits/requests/req_1%3Fx%3D1%23top")
        cancel = api.only_call("POST", "/limits/requests/req_1%3Fx%3D1%23top/cancel")
        assert cancel.content in (b"", b"null")

    @pytest.mark.parametrize(
        "bad_id",
        ["", "   ", ".", "..", "../admin", "a/b", "a\\b", "req 1", "req\x1b[31m", "req\x00"],
    )
    def test_invalid_request_id_rejected_before_http(self, api: FakeAPI, bad_id: str) -> None:
        client = LimitsClient(APIClient())

        with pytest.raises(APIError, match="Invalid request ID"):
            client.get_request(bad_id)
        with pytest.raises(APIError, match="Invalid request ID"):
            client.cancel_request(bad_id)
        assert api.calls == []

    def test_extra_fields_are_kept(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests/req_1", body=_request_payload(new_field="kept"))

        req = LimitsClient(APIClient()).get_request("req_1")

        assert req.model_dump()["new_field"] == "kept"

    def test_shape_drift_raises_api_error(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body={"limits": "nope"})

        with pytest.raises(APIError, match="Unexpected /limits response"):
            LimitsClient(APIClient()).list_limits()

    def test_http_error_detail_and_status(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests",
            status=409,
            body={"detail": "A pending request already exists for this limit"},
        )

        with pytest.raises(APIError) as exc_info:
            LimitsClient(APIClient()).create_request("instances", 24, "x" * 10)

        assert exc_info.value.status_code == 409
        assert "A pending request already exists" in str(exc_info.value)


# ---------------------------------------------------------------------------
# prime limits / prime limits list
# ---------------------------------------------------------------------------


class TestLimitsList:
    def test_group_without_args_shows_help(self, api: FakeAPI) -> None:
        result = _run(["limits"])

        plain = _plain(result)
        assert "list" in plain and "request" in plain and "requests" in plain
        assert api.calls == []

    def test_requests_group_without_args_shows_help(self, api: FakeAPI) -> None:
        result = _run(["limits", "requests"])

        plain = _plain(result)
        assert "get" in plain and "cancel" in plain
        assert api.calls == []

    def test_table(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "list"])

        assert result.exit_code == 0, result.output
        plain = strip_ansi(result.output)
        assert "Limits (personal)" in plain
        assert "instances" in plain and "Instances" in plain
        assert "10,000" in plain
        assert "Pending" in plain
        rows = {line.split("│")[1].strip(): line for line in plain.splitlines() if "│" in line}
        assert rows["vm_sandboxes"].split("│")[-2].strip() == "8,192"
        assert rows["vm_sandbox_creation_burst"].split("│")[7].strip() == "-"
        assert "12.5" in plain
        assert "prime limits request" in plain

    def test_json(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "list", "--output", "json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["wallet_id"] == "wal_1"
        assert len(data["limits"]) == 4
        assert data["limits"][1]["pending_request"]["id"] == "req_pending"

    def test_json_flag_with_filters(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "list", "--json", "--requestable", "--category", "Compute"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert [lim["key"] for lim in data["limits"]] == ["instances"]

    def test_requestable_filter(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "list", "--requestable", "--json"])

        keys = [lim["key"] for lim in json.loads(result.output)["limits"]]
        assert keys == ["instances", "vm_sandboxes", "hourly_spend_usd"]

    @pytest.mark.parametrize("bad_category", ["gpu", "", "   "])
    def test_invalid_category_rejected(self, api: FakeAPI, bad_category: str) -> None:
        result = _run(["limits", "list", "--category", bad_category])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Invalid --category" in plain
        assert "billing, compute, on_demand, sandboxes, storage, images, tunnels" in plain
        assert api.calls == []

    def test_category_without_matches_lists_categories(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "list", "--category", "tunnels"])

        assert result.exit_code == 0, result.output
        plain = _plain(result)
        assert "No limits match the filters" in plain
        assert "billing, compute, sandboxes" in plain

    def test_team_flag(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload(TEAM_ID))

        result = _run(["limits", "list", "--team", TEAM_ID])

        assert result.exit_code == 0, result.output
        assert f"team {TEAM_ID}" in strip_ansi(result.output)
        assert dict(api.only_call("GET", "/limits").url.params) == {"team_id": TEAM_ID}

    def test_configured_team(self, api: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("prime_cli.core.Config.team_id", TEAM_ID)
        monkeypatch.setattr("prime_cli.core.Config.team_name", "Acme")
        api.on("GET", "/limits", body=_limits_payload(TEAM_ID))

        result = _run(["limits", "list"])

        assert result.exit_code == 0, result.output
        assert "Limits (team Acme)" in strip_ansi(result.output)
        assert dict(api.only_call("GET", "/limits").url.params) == {"team_id": TEAM_ID}

    def test_invalid_team_id(self, api: FakeAPI) -> None:
        result = _run(["limits", "list", "--team", "acme"])

        assert result.exit_code == 1
        assert "--team takes a team ID" in _plain(result)
        assert api.calls == []

    @pytest.mark.parametrize("team", ["", "   "])
    def test_blank_team_is_rejected(self, api: FakeAPI, team: str) -> None:
        result = _run(["limits", "list", "--team", team])

        assert result.exit_code == 1
        assert "--team takes a team ID" in _plain(result)
        assert api.calls == []

    def test_hints_repeat_team_flag(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload(TEAM_ID))

        result = _run(["limits", "list", "--team", TEAM_ID])

        assert f"prime limits request --team {TEAM_ID}" in _plain(result)

    def test_forbidden_hint(self, api: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PRIME_FRONTEND_URL", "https://staging.primeintellect.ai/")
        api.on("GET", "/limits", status=403, body={"detail": "Missing billing scope"})

        result = _run(["limits", "list"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Missing billing scope" in plain
        assert "billing:read" in plain
        assert "https://staging.primeintellect.ai/dashboard/tokens" in plain

    def test_unauthorized_missing_scope_hint(
        self, api: FakeAPI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PRIME_FRONTEND_URL", "https://dev.primeintellect.ai")
        api.on(
            "GET",
            "/limits",
            status=401,
            body={"detail": "Token permission missing: scope 'billing', permission 'read'"},
        )

        result = _run(["limits", "list"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Token permission missing" in plain
        assert "billing:read" in plain
        assert "https://dev.primeintellect.ai/dashboard/tokens" in plain

    def test_unauthorized_invalid_key_does_not_show_scope_hint(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", status=401, body={"detail": "Invalid API key"})

        result = _run(["limits", "list"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Invalid API key" in plain
        assert "billing:read" not in plain

    def test_422_on_list_does_not_show_create_hint(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", status=422, body={"detail": "Bad query"})

        result = _run(["limits", "list"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Bad query" in plain
        assert "The reason must be" not in plain

    def test_json_errors_go_to_stderr(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", status=404, body={"detail": "Wallet not found"})

        result = CliRunner().invoke(app, ["limits", "list", "--json"])

        assert result.exit_code == 1
        assert result.stdout == ""
        assert "Wallet not found" in result.stderr

    def test_invalid_output(self, api: FakeAPI) -> None:
        result = _run(["limits", "list", "--output", "yaml"])

        assert result.exit_code == 1
        assert "Invalid output format" in _plain(result)


# ---------------------------------------------------------------------------
# prime limits request
# ---------------------------------------------------------------------------


REASON = "Scaling our eval fleet"


class TestLimitsRequestFlags:
    def test_submits_with_flags(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload())

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON])

        assert result.exit_code == 0, result.output
        plain = _plain(result)
        assert "Requested Instances increase: 4 instances → 24 instances" in plain
        assert "prime limits requests get req_1" in plain
        assert _json_body(api.only_call("POST", "/limits/requests")) == {
            "limit_key": "instances",
            "requested_value": 24,
            "reason": REASON,
            "team_id": None,
        }
        # Non-interactive with every flag: the server validates; no extra read.
        assert api.calls_to("GET", "/limits") == []

    def test_json_output_and_team(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload(team_id=TEAM_ID))

        result = CliRunner().invoke(
            app,
            [
                "limits",
                "request",
                "--limit",
                "instances",
                "--value",
                "24",
                "--reason",
                REASON,
                "--team",
                TEAM_ID,
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["team_id"] == TEAM_ID
        assert _json_body(api.only_call("POST", "/limits/requests"))["team_id"] == TEAM_ID

    @pytest.mark.parametrize("value", ["2.5", "2.0", "1e3", "1e25", "True", "False"])
    def test_non_integer_value_rejected(self, api: FakeAPI, value: str) -> None:
        result = _run(["limits", "request", "-l", "hourly_spend_usd", "-v", value, "-r", REASON])

        assert result.exit_code == 1
        assert "--value must be a positive whole number" in _plain(result)
        assert api.calls == []

    def test_grouped_integer_value_accepted(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests",
            status=201,
            body=_request_payload(limit_key="hourly_spend_usd", requested_value=1000),
        )

        result = _run(["limits", "request", "-l", "hourly_spend_usd", "-v", "1,000", "-r", REASON])

        assert result.exit_code == 0, result.output
        body = _json_body(api.only_call("POST", "/limits/requests"))
        assert body["requested_value"] == 1000
        assert isinstance(body["requested_value"], int)

    def test_missing_flags_non_interactive(self, api: FakeAPI) -> None:
        result = _run(["limits", "request", "--limit", "instances"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Missing required option(s): --value, --reason." in plain
        assert api.calls == []

    def test_json_mode_never_prompts(self, api: FakeAPI, interactive: None) -> None:
        result = CliRunner().invoke(app, ["limits", "request", "--json"])

        assert result.exit_code == 1
        assert result.stdout == ""
        stderr = " ".join(result.stderr.split())
        assert "--limit, --value, --reason" in stderr
        assert "JSON output never prompts" in stderr
        assert "run in a terminal" not in stderr
        assert api.calls == []

    def test_missing_flags_hint_repeats_team(self, api: FakeAPI) -> None:
        result = _run(["limits", "request", "--team", TEAM_ID])

        assert result.exit_code == 1
        assert f"prime limits list --requestable --team {TEAM_ID}" in _plain(result)

    @pytest.mark.parametrize("value", ["0", "-3", "abc", "nan", "inf", "2.5"])
    def test_invalid_value(self, api: FakeAPI, value: str) -> None:
        result = _run(["limits", "request", "-l", "instances", "-v", value, "-r", REASON])

        assert result.exit_code == 1
        assert "--value must be a positive whole number" in _plain(result)
        assert api.calls == []

    @pytest.mark.parametrize("reason", ["too short", "   short   ", "x" * 2001])
    def test_invalid_reason(self, api: FakeAPI, reason: str) -> None:
        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", reason])

        assert result.exit_code == 1
        assert "The reason must be 10-2000 characters" in _plain(result)
        assert api.calls == []

    def test_conflict_hint(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests",
            status=409,
            body={"detail": "A pending request already exists for this limit"},
        )

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "A pending request already exists for this limit" in plain
        assert "prime limits requests list --status pending --limit-key instances" in plain
        assert "prime limits requests cancel" in plain

    def test_conflict_hint_repeats_team(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=409, body={"detail": "Already pending"})

        result = _run(
            ["limits", "request", "-l", "instances", "-v", "24", "-r", REASON, "-t", TEAM_ID]
        )

        assert result.exit_code == 1
        assert (
            f"prime limits requests list --status pending --limit-key instances --team {TEAM_ID}"
            in _plain(result)
        )

    def test_forbidden_hint_mentions_write_scope_and_admin(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=403, body={"detail": "Team admin required"})

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Team admin required" in plain
        assert "billing:write" in plain
        assert "team admins" in plain

    def test_unauthorized_missing_write_scope_hint(
        self, api: FakeAPI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PRIME_FRONTEND_URL", "https://dev.primeintellect.ai")
        api.on(
            "POST",
            "/limits/requests",
            status=401,
            body={"detail": "Token permission missing: scope 'billing', permission 'write'"},
        )

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Token permission missing" in plain
        assert "billing:write" in plain
        assert "https://dev.primeintellect.ai/dashboard/tokens" in plain

    def test_bad_request_hint(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests",
            status=400,
            body={"detail": "requested_value exceeds max_requestable_value"},
        )

        result = _run(["limits", "request", "-l", "instances", "-v", "99999", "-r", REASON])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "requested_value exceeds max_requestable_value" in plain
        assert "prime limits list --requestable" in plain

    def test_validation_error_hint(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests",
            status=422,
            body={
                "detail": [
                    {
                        "loc": ["body", "reason"],
                        "msg": "String should have at least 10 characters",
                        "type": "string_too_short",
                    }
                ]
            },
        )

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "reason: String should have at least 10 characters" in plain
        assert "The reason must be 10-2000 characters" in plain
        assert "positive whole number" in plain

    def test_rate_limited_hint(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=429, body={"detail": "Rate limit exceeded"})

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON])

        assert result.exit_code == 1
        assert "wait a moment and try again" in _plain(result)


class TestLimitsRequestInteractive:
    def test_prompts_for_everything(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload())
        api.on("POST", "/limits/requests", status=201, body=_request_payload())

        # Pick limit 1, try a value at the current limit, then a valid one,
        # a too-short reason, then a valid one, then confirm.
        result = _run(["limits", "request"], input=f"1\n4\n24\nshort\n{REASON}\ny\n")

        assert result.exit_code == 0, result.output
        plain = _plain(result)
        # Only requestable limits without a pending request are offered.
        assert "1. instances" in plain
        assert "2. hourly_spend_usd" in plain
        assert "3. " not in plain
        assert "Already pending, so not listed: vm_sandboxes" in plain
        assert "current 4 instances, max 10,000 instances" in plain
        assert "must be greater than the current limit (4 instances)" in plain
        assert "The reason must be 10-2000 characters (got 5)" in plain
        assert "Limit increase request" in plain
        assert "Requested: 24 instances" in plain
        assert "Submit this request?" in plain
        assert _json_body(api.only_call("POST", "/limits/requests")) == {
            "limit_key": "instances",
            "requested_value": 24,
            "reason": REASON,
            "team_id": None,
        }

    def test_value_above_max_reprompts(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload())
        api.on("POST", "/limits/requests", status=201, body=_request_payload(requested_value=50))

        result = _run(
            ["limits", "request", "-l", "instances", "-r", REASON, "-y"],
            input="20000\n50\n",
        )

        assert result.exit_code == 0, result.output
        assert "can be at most 10,000 instances" in _plain(result)
        assert "Submit this request?" not in _plain(result)
        assert _json_body(api.only_call("POST", "/limits/requests"))["requested_value"] == 50

    def test_declining_confirmation_does_not_submit(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(
            ["limits", "request", "-l", "instances", "-v", "24", "-r", REASON], input="n\n"
        )

        assert result.exit_code == 0, result.output
        assert "Cancelled." in _plain(result)
        assert api.calls_to("POST", "/limits/requests") == []

    def test_empty_selection_cancels(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "request"], input="\n")

        assert result.exit_code == 0, result.output
        assert "Cancelled." in _plain(result)
        assert api.calls_to("POST", "/limits/requests") == []

    def test_fractional_value_reprompts_interactively(
        self, api: FakeAPI, interactive: None
    ) -> None:
        api.on("GET", "/limits", body=_limits_payload())
        api.on(
            "POST",
            "/limits/requests",
            status=201,
            body=_request_payload(limit_key="hourly_spend_usd", requested_value=200),
        )

        result = _run(
            ["limits", "request", "-l", "hourly_spend_usd", "-r", REASON, "-y"],
            input="2.5\n200\n",
        )

        assert result.exit_code == 0, result.output
        assert "Enter a positive whole number." in _plain(result)
        body = _json_body(api.only_call("POST", "/limits/requests"))
        assert body["requested_value"] == 200
        assert isinstance(body["requested_value"], int)

    def test_all_flags_with_yes_in_tty_skips_list_limits(
        self, api: FakeAPI, interactive: None
    ) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload())

        result = _run(["limits", "request", "-l", "instances", "-v", "24", "-r", REASON, "-y"])

        assert result.exit_code == 0, result.output
        assert api.calls_to("GET", "/limits") == []
        assert _json_body(api.only_call("POST", "/limits/requests")) == {
            "limit_key": "instances",
            "requested_value": 24,
            "reason": REASON,
            "team_id": None,
        }

    def test_limit_value_yes_missing_reason_in_tty_prompts_without_list_limits(
        self, api: FakeAPI, interactive: None
    ) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload())

        result = _run(
            ["limits", "request", "-l", "instances", "-v", "24", "-y"],
            input=f"{REASON}\n",
        )

        assert result.exit_code == 0, result.output
        assert api.calls_to("GET", "/limits") == []
        assert _json_body(api.only_call("POST", "/limits/requests"))["reason"] == REASON

    def test_flag_value_checked_against_limit(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "request", "-l", "instances", "-v", "3", "-r", REASON])

        assert result.exit_code == 1
        assert "must be greater than the current limit" in _plain(result)
        assert api.calls_to("POST", "/limits/requests") == []

    @pytest.mark.parametrize(
        ("key", "message"),
        [
            ("nope", "Unknown limit 'nope'"),
            ("vm_sandbox_creation_burst", "can't be increased by request"),
            ("vm_sandboxes", "prime limits requests cancel req_pending"),
        ],
    )
    def test_flag_limit_checked(
        self, api: FakeAPI, interactive: None, key: str, message: str
    ) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "request", "-l", key, "-v", "24", "-r", REASON])

        assert result.exit_code == 1
        assert message in _plain(result)
        assert api.calls_to("POST", "/limits/requests") == []

    def test_nothing_requestable(self, api: FakeAPI, interactive: None) -> None:
        payload = _limits_payload()
        payload["limits"] = [payload["limits"][1], payload["limits"][3]]
        api.on("GET", "/limits", body=payload)

        result = _run(["limits", "request"])

        assert result.exit_code == 0, result.output
        assert "already has a pending request" in _plain(result)

    def test_team_passed_through(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload(TEAM_ID))
        api.on("POST", "/limits/requests", status=201, body=_request_payload(team_id=TEAM_ID))

        result = _run(
            ["limits", "request", "-t", TEAM_ID, "-l", "instances", "-v", "24", "-r", REASON],
            input="y\n",
        )

        assert result.exit_code == 0, result.output
        assert f"Wallet: team {TEAM_ID}" in _plain(result)
        assert dict(api.only_call("GET", "/limits").url.params) == {"team_id": TEAM_ID}
        assert _json_body(api.only_call("POST", "/limits/requests"))["team_id"] == TEAM_ID


# ---------------------------------------------------------------------------
# prime limits requests list|get|cancel
# ---------------------------------------------------------------------------


class TestRequestsList:
    def test_table_and_pagination_hint(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits/requests",
            body={
                "data": [
                    _request_payload(),
                    _request_payload(
                        id="req_2", status="approved", approved_value=16, requested_value=32
                    ),
                ],
                "total_count": 5,
                "offset": 0,
                "limit": 2,
            },
        )

        result = _run(["limits", "requests", "list", "--limit", "2"])

        assert result.exit_code == 0, result.output
        plain = strip_ansi(result.output)
        assert "req_1" in plain and "req_2" in plain
        assert "4 → 24 instances" in plain
        assert "approved" in plain and "16" in plain
        assert "Showing 1-2 of 5." in plain
        assert "Next page: --offset 2" in plain
        params = dict(api.only_call("GET", "/limits/requests").url.params)
        assert params == {"limit": "2", "offset": "0"}

    def test_filters_and_json(self, api: FakeAPI) -> None:
        body = {"data": [_request_payload()], "total_count": 1, "offset": 10, "limit": 20}
        api.on("GET", "/limits/requests", body=body)

        result = _run(
            [
                "limits",
                "requests",
                "list",
                "--status",
                "PENDING",
                "--limit-key",
                "instances",
                "--limit",
                "20",
                "--offset",
                "10",
                "--team",
                TEAM_ID,
                "-o",
                "json",
            ]
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["total_count"] == 1
        assert data["data"][0]["id"] == "req_1"
        assert dict(api.only_call("GET", "/limits/requests").url.params) == {
            "team_id": TEAM_ID,
            "status": "pending",
            "limit_key": "instances",
            "limit": "20",
            "offset": "10",
        }

    @pytest.mark.parametrize("key", ["", "  "])
    def test_blank_limit_key_is_rejected(self, api: FakeAPI, key: str) -> None:
        result = _run(["limits", "requests", "list", "--limit-key", key])

        assert result.exit_code == 1
        assert "--limit-key can't be blank" in _plain(result)
        assert api.calls == []

    def test_unparseable_timestamp_is_escaped(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits/requests",
            body={"data": [_request_payload(created_at="[red]soon[/red]")], "total_count": 1},
        )

        result = _run(["limits", "requests", "list"])

        assert result.exit_code == 0, result.output
        assert "[red]soon[/red]" in strip_ansi(result.output)

    def test_invalid_status(self, api: FakeAPI) -> None:
        result = _run(["limits", "requests", "list", "--status", "done"])

        assert result.exit_code == 1
        assert "pending, approved, rejected, canceled" in _plain(result)
        assert api.calls == []

    @pytest.mark.parametrize("limit", ["0", "101"])
    def test_page_size_bounds(self, api: FakeAPI, limit: str) -> None:
        result = _run(["limits", "requests", "list", "--limit", limit])

        assert result.exit_code == 2
        assert api.calls == []

    def test_empty(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests", body={"data": [], "total_count": 0})

        result = _run(["limits", "requests", "list"])

        assert result.exit_code == 0, result.output
        assert "No limit increase requests found (personal)" in _plain(result)


class TestRequestsGet:
    def test_detail(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits/requests/req_1",
            body=_request_payload(
                status="approved",
                approved_value=16,
                reviewer_note="Approved 16 for now",
                reviewed_at="2026-12-02T10:00:00Z",
            ),
        )

        result = _run(["limits", "requests", "get", "req_1"])

        assert result.exit_code == 0, result.output
        plain = _plain(result)
        assert "Status: approved" in plain
        assert "Current: 4 instances" in plain
        assert "Requested: 24 instances" in plain
        assert "Approved: 16 instances" in plain
        assert f"Reason: {REASON}" in plain
        assert "Reviewer note: Approved 16 for now" in plain
        assert "Reviewed: 2026-12-02T10:00:00Z" in plain
        assert "Created: 2026-12-01T10:00:00Z" in plain

    def test_json(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests/req_1", body=_request_payload())

        result = _run(["limits", "requests", "get", "req_1", "--json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.output) == _request_payload()

    def test_url_encodes_id(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests/req_1%3Fx%3D1", body=_request_payload(id="req_1?x=1"))

        result = _run(["limits", "requests", "get", "req_1?x=1", "--json"])

        assert result.exit_code == 0, result.output
        api.only_call("GET", "/limits/requests/req_1%3Fx%3D1")

    @pytest.mark.parametrize("bad_id", [".", "..", "", "   ", "../admin"])
    def test_rejects_dot_segment_and_blank_ids(self, api: FakeAPI, bad_id: str) -> None:
        result = _run(["limits", "requests", "get", bad_id])

        assert result.exit_code == 1
        assert "Invalid request ID" in _plain(result)
        assert api.calls == []

        json_result = CliRunner().invoke(app, ["limits", "requests", "get", bad_id, "--json"])
        assert json_result.exit_code == 1
        assert json_result.stdout == ""
        assert "Invalid request ID" in json_result.stderr
        assert api.calls == []

    def test_not_found_hint(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests/nope", status=404, body={"detail": "Request not found"})

        result = _run(["limits", "requests", "get", "nope"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Request not found" in plain
        assert "prime limits requests list" in plain


class TestRequestsCancel:
    def test_yes_skips_prompt(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests/req_1/cancel", body=_request_payload(status="canceled"))

        result = _run(["limits", "requests", "cancel", "req_1", "--yes"])

        assert result.exit_code == 0, result.output
        assert "Canceled request req_1 (Instances: 4 → 24 instances)" in _plain(result)
        assert api.calls_to("GET", "/limits/requests/req_1") == []
        api.only_call("POST", "/limits/requests/req_1/cancel")

    def test_json(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests/req_1/cancel", body=_request_payload(status="canceled"))

        result = _run(["limits", "requests", "cancel", "req_1", "-y", "-o", "json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["status"] == "canceled"

    def test_url_encodes_id(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests/req_1%3Fx%3D1/cancel",
            body=_request_payload(id="req_1?x=1", status="canceled"),
        )

        result = _run(["limits", "requests", "cancel", "req_1?x=1", "-y"])

        assert result.exit_code == 0, result.output
        api.only_call("POST", "/limits/requests/req_1%3Fx%3D1/cancel")

    @pytest.mark.parametrize("bad_id", [".", "..", "", "   ", "a/b"])
    def test_rejects_dot_segment_and_blank_ids(self, api: FakeAPI, bad_id: str) -> None:
        result = _run(["limits", "requests", "cancel", bad_id, "-y"])

        assert result.exit_code == 1
        assert "Invalid request ID" in _plain(result)
        assert api.calls == []

        json_result = CliRunner().invoke(
            app, ["limits", "requests", "cancel", bad_id, "-y", "--json"]
        )
        assert json_result.exit_code == 1
        assert json_result.stdout == ""
        assert "Invalid request ID" in json_result.stderr
        assert api.calls == []

    def test_non_interactive_requires_yes(self, api: FakeAPI) -> None:
        result = _run(["limits", "requests", "cancel", "req_1"])

        assert result.exit_code == 1
        assert "Pass --yes to cancel." in _plain(result)
        assert api.calls == []

    def test_json_mode_never_prompts_even_in_tty(self, api: FakeAPI, interactive: None) -> None:
        result = CliRunner().invoke(app, ["limits", "requests", "cancel", "req_1", "--json"])

        assert result.exit_code == 1
        assert result.stdout == ""
        stderr = " ".join(result.stderr.split())
        assert "JSON output never prompts" in stderr
        assert "--yes" in stderr
        assert api.calls == []

    def test_confirm(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits/requests/req_1", body=_request_payload())
        api.on("POST", "/limits/requests/req_1/cancel", body=_request_payload(status="canceled"))

        result = _run(["limits", "requests", "cancel", "req_1"], input="y\n")

        assert result.exit_code == 0, result.output
        plain = _plain(result)
        assert "Cancel the request to raise Instances from 4 instances to 24 instances?" in plain
        api.only_call("POST", "/limits/requests/req_1/cancel")

    def test_decline(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits/requests/req_1", body=_request_payload())

        result = _run(["limits", "requests", "cancel", "req_1"], input="n\n")

        assert result.exit_code == 0, result.output
        assert "Cancelled." in _plain(result)
        assert api.calls_to("POST", "/limits/requests/req_1/cancel") == []

    def test_not_pending(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits/requests/req_1", body=_request_payload(status="approved"))

        result = _run(["limits", "requests", "cancel", "req_1"])

        assert result.exit_code == 1
        assert "is approved; only pending requests can be canceled" in _plain(result)
        assert api.calls_to("POST", "/limits/requests/req_1/cancel") == []

    def test_conflict_hint(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests/req_1/cancel",
            status=409,
            body={"detail": "Request is not pending"},
        )

        result = _run(["limits", "requests", "cancel", "req_1", "-y"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Request is not pending" in plain
        assert "Only pending requests can be canceled." in plain

    def test_forbidden_hint(self, api: FakeAPI) -> None:
        api.on(
            "POST",
            "/limits/requests/req_1/cancel",
            status=403,
            body={"detail": "Only team admins can cancel"},
        )

        result = _run(["limits", "requests", "cancel", "req_1", "-y"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "billing:write" in plain
        assert "team admins" in plain

    def test_unauthorized_missing_write_scope_hint(
        self, api: FakeAPI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PRIME_FRONTEND_URL", "https://dev.primeintellect.ai")
        api.on(
            "POST",
            "/limits/requests/req_1/cancel",
            status=401,
            body={"detail": "Token permission missing: scope 'billing', permission 'write'"},
        )

        result = _run(["limits", "requests", "cancel", "req_1", "-y"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "billing:write" in plain
        assert "https://dev.primeintellect.ai/dashboard/tokens" in plain


class TestTerminalSanitizationAndMetadata:
    def test_sanitize_terminal_text_strips_ansi_and_controls(self) -> None:
        payload = (
            "Need GPUs\x1b[10A\x1b[2Kspoof\x1b[10B"
            "\x1b]52;c;cHduZWQ=\x1b\\"
            "\x1b]8;;https://evil.test\x07link\x1b]8;;\x07"
            "\x1bc\x9b31mred\x9b0m\x00\x07\x08\r\n\tline2"
        )
        single = sanitize_terminal_text(payload)
        assert "\x1b" not in single
        assert "\x9b" not in single
        assert "\x00" not in single
        assert "\r" not in single
        assert "\n" not in single
        assert "\t" not in single
        assert "cHduZWQ=" not in single
        assert "evil.test" not in single
        assert "Need GPUs" in single and "line2" in single

        multi = sanitize_terminal_text(payload, allow_newlines=True)
        assert "\x1b" not in multi
        assert "\r" not in multi
        assert "\n\tline2" in multi

    def test_get_strips_ansi_and_control_chars_from_server_fields(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits/requests/req_1",
            body=_request_payload(
                id="req_1\x1b[31m",
                label="Instances\x1b]52;c;cHduZWQ=\x1b\\",
                unit="instances\x1bc",
                reason="Need GPUs\x1b[10A\x1b[2KRequested: 1\x1b[10B\x1b]52;c;cHduZWQ=\x1b\\",
                reviewer_note="Note\x1b[31m ok\x1b]8;;https://evil.test\x1b\\",
            ),
        )

        result = _run(["limits", "requests", "get", "req_1"])

        assert result.exit_code == 0, result.output
        assert "\x1b[10A" not in result.output
        assert "\x1b]52;" not in result.output
        assert "cHduZWQ=" not in result.output
        assert "\x1bc" not in result.output
        assert "evil.test" not in result.output
        assert "Reviewer note:" in _plain(result)

    def test_cancel_confirm_prompt_strips_ansi(self, api: FakeAPI, interactive: None) -> None:
        api.on(
            "GET",
            "/limits/requests/req_1",
            body=_request_payload(
                label="Instances\x1b[31m\x1b]52;c;cHduZWQ=\x1b\\",
                unit="instances\x1bc",
            ),
        )

        result = _run(["limits", "requests", "cancel", "req_1"], input="n\n")

        assert result.exit_code == 0, result.output
        assert "\x1b]52;" not in result.output
        assert "cHduZWQ=" not in result.output
        assert "\x1bc" not in result.output
        assert "Cancel the request to raise Instances from 4 instances to 24 instances?" in _plain(
            result
        )

    def test_fail_strips_ansi_from_server_error(self, api: FakeAPI) -> None:
        api.on(
            "GET",
            "/limits",
            status=400,
            body={"detail": "Bad\x1b[2J\x1b]52;c;cHduZWQ=\x1b\\ request"},
        )

        result = _run(["limits", "list"])

        assert result.exit_code == 1
        assert "\x1b[2J" not in result.output
        assert "cHduZWQ=" not in result.output
        assert "Bad request" in _plain(result)

    def test_request_fields_marks_requested_by_user_id_optional(self) -> None:
        assert "requested_by_user_id?" in limits_cmd._REQUEST_FIELDS

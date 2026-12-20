"""Tests for `prime limits` and its `/api/v1/limits` client."""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import pytest
from prime_cli.api.limits import LimitsClient
from prime_cli.commands import limits as limits_cmd
from prime_cli.core import APIClient, APIError
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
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
                "sandboxes",
                label="Sandboxes",
                category="sandboxes",
                unit="sandboxes",
                current_value=20,
                default_value=20,
                current_usage=None,
                max_requestable_value=500,
                pending_request=_request_payload(
                    id="req_pending", limit_key="sandboxes", requested_value=100
                ),
            ),
            _limit(
                "spend_limit",
                label="Spend Limit",
                category="billing",
                unit="USD",
                current_value=1000.0,
                default_value=1000.0,
                current_usage=12.5,
                requestable=False,
                max_requestable_value=None,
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

        assert [lim.key for lim in result.limits] == ["instances", "sandboxes", "spend_limit"]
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
        api.on("GET", "/limits/requests/a%2Fb%20c%3F", body=_request_payload(id="a/b c?"))
        api.on(
            "POST",
            "/limits/requests/a%2Fb%20c%3F/cancel",
            body=_request_payload(id="a/b c?", status="canceled"),
        )
        client = LimitsClient(APIClient())

        assert client.get_request("a/b c?").id == "a/b c?"
        assert client.cancel_request("a/b c?").status == "canceled"
        api.only_call("GET", "/limits/requests/a%2Fb%20c%3F")
        cancel = api.only_call("POST", "/limits/requests/a%2Fb%20c%3F/cancel")
        assert cancel.content in (b"", b"null")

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
        assert rows["sandboxes"].split("│")[-2].strip() == "100"
        assert rows["spend_limit"].split("│")[7].strip() == "-"
        assert "12.5" in plain
        assert "prime limits request" in plain

    def test_json(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "list", "--output", "json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["wallet_id"] == "wal_1"
        assert len(data["limits"]) == 3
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
        assert keys == ["instances", "sandboxes"]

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

    def test_forbidden_hint(self, api: FakeAPI) -> None:
        api.on("GET", "/limits", status=403, body={"detail": "Missing billing scope"})

        result = _run(["limits", "list"])

        assert result.exit_code == 1
        plain = _plain(result)
        assert "Missing billing scope" in plain
        assert "billing:read" in plain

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

    def test_decimal_value(self, api: FakeAPI) -> None:
        api.on("POST", "/limits/requests", status=201, body=_request_payload(requested_value=2.5))

        result = _run(["limits", "request", "-l", "spend", "-v", "2.5", "-r", REASON])

        assert result.exit_code == 0, result.output
        assert _json_body(api.only_call("POST", "/limits/requests"))["requested_value"] == 2.5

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

    @pytest.mark.parametrize("value", ["0", "-3", "abc", "nan", "inf"])
    def test_invalid_value(self, api: FakeAPI, value: str) -> None:
        result = _run(["limits", "request", "-l", "instances", "-v", value, "-r", REASON])

        assert result.exit_code == 1
        assert "--value must be a positive number" in _plain(result)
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
        assert "2. " not in plain
        assert "Already pending, so not listed: sandboxes" in plain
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

    def test_flag_value_checked_against_limit(self, api: FakeAPI, interactive: None) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "request", "-l", "instances", "-v", "3", "-r", REASON, "-y"])

        assert result.exit_code == 1
        assert "must be greater than the current limit" in _plain(result)
        assert api.calls_to("POST", "/limits/requests") == []

    @pytest.mark.parametrize(
        ("key", "message"),
        [
            ("nope", "Unknown limit 'nope'"),
            ("spend_limit", "can't be increased by request"),
            ("sandboxes", "prime limits requests cancel req_pending"),
        ],
    )
    def test_flag_limit_checked(
        self, api: FakeAPI, interactive: None, key: str, message: str
    ) -> None:
        api.on("GET", "/limits", body=_limits_payload())

        result = _run(["limits", "request", "-l", key, "-v", "24", "-r", REASON, "-y"])

        assert result.exit_code == 1
        assert message in _plain(result)
        assert api.calls_to("POST", "/limits/requests") == []

    def test_nothing_requestable(self, api: FakeAPI, interactive: None) -> None:
        payload = _limits_payload()
        payload["limits"] = [payload["limits"][1], payload["limits"][2]]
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
        assert "Reviewer: Approved 16 for now" in plain
        assert "Reviewed: 2026-12-02T10:00:00Z" in plain
        assert "Created: 2026-12-01T10:00:00Z" in plain

    def test_json(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests/req_1", body=_request_payload())

        result = _run(["limits", "requests", "get", "req_1", "--json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.output) == _request_payload()

    def test_url_encodes_id(self, api: FakeAPI) -> None:
        api.on("GET", "/limits/requests/..%2Fadmin", body=_request_payload(id="../admin"))

        result = _run(["limits", "requests", "get", "../admin", "--json"])

        assert result.exit_code == 0, result.output
        api.only_call("GET", "/limits/requests/..%2Fadmin")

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
            "/limits/requests/a%2Fb/cancel",
            body=_request_payload(id="a/b", status="canceled"),
        )

        result = _run(["limits", "requests", "cancel", "a/b", "-y"])

        assert result.exit_code == 0, result.output
        api.only_call("POST", "/limits/requests/a%2Fb/cancel")

    def test_non_interactive_requires_yes(self, api: FakeAPI) -> None:
        result = _run(["limits", "requests", "cancel", "req_1"])

        assert result.exit_code == 1
        assert "Pass --yes to cancel." in _plain(result)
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

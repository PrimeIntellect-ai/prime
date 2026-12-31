"""Tests for `prime factory k8s reserve|reservations|scale|release|members`.

The reservation client is faked at the method level; the team's clusters,
members and the caller's id are stubbed. Interactive runs force the terminal
check on and feed the prompts through stdin.
"""

from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest
from prime_cli.commands import factory_k8s_pools as pools
from prime_cli.core.client import (
    APIClient,
    APIError,
    MethodNotAllowedError,
    NotFoundError,
    UnauthorizedError,
)
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from prime_cli.utils.prompt import parse_selection
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "PRIME_API_KEY": "dummy",
    "PRIME_DISABLE_VERSION_CHECK": "1",
    "COLUMNS": "200",
    "TERM": "xterm",
}

ME = "user-me"
CAROL = "user-carol"


def _node(name, available=True, reason=None, gpus=8):
    return {
        "name": name,
        "gpus": gpus,
        "available": available,
        "unavailableReason": reason,
        "reservation": None,
    }


def _candidates(nodes=None, **flags):
    body = {
        "primeClusterId": "c1",
        "selfServiceEnabled": True,
        "supportsNodePools": True,
        "supportsDevPrimeFactoryOperator": False,
        "nodes": nodes
        if nodes is not None
        else [_node("node-1"), _node("node-2"), _node("node-3", False, "Cordoned")],
    }
    body.update(flags)
    return body


def _reservation(name="alpha", nodes=("node-1",), version=3, grants=None):
    return {
        "pool": {
            "id": f"p-{name}",
            "name": name,
            "primeClusterId": "c1",
            "membershipVersion": version,
            "proxyState": "Ready",
        },
        "nodeNames": list(nodes),
        "grants": grants
        if grants is not None
        else [
            {
                "id": "g-me",
                "userId": ME,
                "userEmail": "me@acme.ai",
                "namespace": "ns-me",
                "revokedAt": None,
            },
            {
                "id": "g-carol",
                "userId": CAROL,
                "userEmail": "carol@acme.ai",
                "namespace": "ns-carol",
                "revokedAt": None,
            },
        ],
    }


class FakeK8s:
    def __init__(self):
        self.calls: List[tuple] = []
        self.candidates: Any = _candidates()
        self.credentials: Any = [{"id": "cred-1", "name": "acme-tailnet"}]
        self.reservations: List[Dict] = [_reservation()]
        self.reserve_response: Dict = {
            "pool": {"id": "p-new", "name": "exp"},
            "memberOutcomes": [{"userId": ME, "status": "granted", "grantId": "g1"}],
        }
        self.errors: Dict[str, APIError] = {}
        self.access: List[List[Dict]] = []

    def _maybe_raise(self, name):
        if name in self.errors:
            raise self.errors[name]

    def candidate_nodes(self, cluster_id):
        self.calls.append(("candidate_nodes", cluster_id))
        self._maybe_raise("candidate_nodes")
        return self.candidates

    def tailscale_credentials(self, team_id):
        self.calls.append(("tailscale_credentials", team_id))
        self._maybe_raise("tailscale_credentials")
        return self.credentials

    def list_reservations(self, team_id):
        self.calls.append(("list_reservations", team_id))
        return self.reservations

    def reserve(self, **kwargs):
        self.calls.append(("reserve", kwargs))
        self._maybe_raise("reserve")
        return self.reserve_response

    def scale(self, pool_id, node_names, expected_version):
        self.calls.append(("scale", pool_id, node_names, expected_version))
        self._maybe_raise("scale")
        return {"id": pool_id, "nodeNames": node_names}

    def release(self, pool_id):
        self.calls.append(("release", pool_id))
        return {"id": pool_id}

    def add_members(self, pool_id, user_ids):
        self.calls.append(("add_members", pool_id, user_ids))
        return {
            "memberOutcomes": [{"userId": u, "status": "granted"} for u in user_ids],
        }

    def remove_member(self, pool_id, grant_id):
        self.calls.append(("remove_member", pool_id, grant_id))
        return {"id": grant_id}

    def login_access(self):
        self.calls.append(("login_access",))
        return self.access.pop(0) if len(self.access) > 1 else self.access[0]

    def called(self, name):
        return [c for c in self.calls if c[0] == name]


def _cluster(cluster_id="c1", name="yttrium"):
    return SimpleNamespace(id=cluster_id, display_name=name, gpu_type="H200", total_gpus=64)


@pytest.fixture
def fake(monkeypatch):
    k8s = FakeK8s()
    state = {"clusters": [_cluster()], "interactive": False}
    monkeypatch.setattr(pools, "_client", lambda: k8s)
    monkeypatch.setattr(
        pools,
        "FactoryClient",
        lambda _client: SimpleNamespace(
            get_status=lambda team_id: SimpleNamespace(clusters=state["clusters"])
        ),
    )
    monkeypatch.setattr(
        pools,
        "fetch_team_members",
        lambda _client, team_id: [
            {"userId": ME, "userName": "Me", "userEmail": "me@acme.ai"},
            {"userId": CAROL, "userName": "Carol", "userEmail": "carol@acme.ai"},
            {"userId": "user-dave", "userName": "Dave", "userEmail": "dave@acme.ai"},
        ],
    )
    monkeypatch.setattr(pools, "Config", lambda: SimpleNamespace(team_id="team-1", user_id=ME))
    monkeypatch.setattr(pools, "_interactive", lambda output: state["interactive"])
    monkeypatch.setattr(pools.time, "sleep", lambda s: None)
    k8s.state = state
    return k8s


def _run(args, input=None):
    result = runner.invoke(app, ["factory", "k8s", *args], env=TEST_ENV, input=input)
    result.clean = strip_ansi(result.output)
    return result


# ---------------------------------------------------------------------------
# reserve, flags only
# ---------------------------------------------------------------------------


def test_reserve_with_flags_grants_yourself_and_resolves_the_credential(fake):
    result = _run(
        [
            "reserve",
            "exp",
            "--cluster",
            "yttrium",
            "--node",
            "node-1",
            "--node",
            "node-2",
            "--member",
            "carol@acme.ai",
            "--tailscale-credential",
            "acme-tailnet",
            "--yes",
        ]
    )
    assert result.exit_code == 0, result.clean
    (call,) = fake.called("reserve")
    assert call[1] == {
        "prime_cluster_id": "c1",
        "pool_name": "exp",
        "node_names": ["node-1", "node-2"],
        "member_user_ids": [ME, CAROL],
        "tailscale_credential_id": "cred-1",
        "dev_prime_factory_operator": False,
    }
    assert "Reserved 'exp'" in result.clean


def test_reserve_no_self_leaves_you_out(fake):
    result = _run(["reserve", "exp", "-n", "node-1", "-m", "carol@acme.ai", "--no-self", "--yes"])
    assert result.exit_code == 0, result.clean
    assert fake.called("reserve")[0][1]["member_user_ids"] == [CAROL]
    assert "not a member" in result.clean


def test_reserve_without_a_terminal_names_the_missing_flags(fake):
    fake.credentials = [{"id": "a", "name": "one"}, {"id": "b", "name": "two"}]
    fake.state["clusters"] = [_cluster(), _cluster("c2", "serval")]
    result = _run(["reserve", "--yes"])
    assert result.exit_code == 1
    assert "Missing --cluster, POOL_NAME, --node, --tailscale-credential" in result.clean
    assert fake.called("reserve") == []


def test_reserve_refuses_an_unavailable_node_with_its_reason(fake):
    result = _run(["reserve", "exp", "-n", "node-3", "--yes"])
    assert result.exit_code == 1
    assert "node-3: Cordoned" in result.clean
    assert fake.called("reserve") == []


def test_reserve_refuses_a_bad_pool_name_before_any_call(fake):
    result = _run(["reserve", "Bad_Name", "-n", "node-1", "--yes"])
    assert result.exit_code == 1
    assert "lowercase" in result.clean
    assert fake.called("reserve") == []


def test_reserve_reports_self_service_disabled(fake):
    fake.candidates = _candidates(selfServiceEnabled=False)
    result = _run(["reserve", "exp", "-n", "node-1", "--yes"])
    assert result.exit_code == 1
    assert "Self-service is turned off" in result.clean


def test_reserve_unknown_credential_lists_the_saved_ones(fake):
    result = _run(["reserve", "exp", "-n", "node-1", "--tailscale-credential", "nope", "--yes"])
    assert result.exit_code == 1
    assert "Saved: acme-tailnet" in result.clean


def test_reserve_with_no_saved_credentials_points_at_the_dashboard(fake):
    fake.credentials = []
    result = _run(["reserve", "exp", "-n", "node-1", "--yes"])
    assert result.exit_code == 1
    assert "no saved Tailscale credentials" in result.clean


def test_reserve_on_a_platform_without_the_discovery_routes(fake):
    fake.errors["candidate_nodes"] = MethodNotAllowedError("Method Not Allowed", status_code=405)
    fake.errors["tailscale_credentials"] = NotFoundError("Not Found", status_code=404)
    result = _run(["reserve", "exp", "-n", "node-9", "--tailscale-credential", "cred-raw", "--yes"])
    assert result.exit_code == 0, result.clean
    call = fake.called("reserve")[0][1]
    # Node checks are left to the platform; the credential is taken as an id.
    assert call["node_names"] == ["node-9"]
    assert call["tailscale_credential_id"] == "cred-raw"


def test_reserve_partial_member_failure_exits_1_with_retry_hint(fake):
    fake.reserve_response = {
        "pool": {"id": "p-new"},
        "memberOutcomes": [
            {"userId": ME, "status": "granted"},
            {"userId": CAROL, "status": "failed", "error": "namespace too long"},
        ],
    }
    result = _run(["reserve", "exp", "-n", "node-1", "-m", "carol@acme.ai", "--yes"])
    assert result.exit_code == 1
    assert "namespace too long" in result.clean
    assert "Run the same reserve again" in result.clean


def test_reserve_scope_error_explains_the_clusters_scope(fake):
    fake.errors["reserve"] = UnauthorizedError("Missing scope clusters:write")
    result = _run(["reserve", "exp", "-n", "node-1", "--yes"])
    assert result.exit_code == 1
    assert "clusters:write" in result.clean


def test_reserve_json_output_is_the_response(fake):
    result = _run(["reserve", "exp", "-n", "node-1", "--yes", "-o", "json"])
    assert result.exit_code == 0, result.output
    assert '"memberOutcomes"' in result.stdout


def test_reserve_wait_polls_until_loginable(fake):
    pending = [
        {
            "cluster": "yttrium-prod",
            "displayName": "yttrium",
            "reservations": [{"pool": "exp", "status": "Provisioning", "server": None}],
        }
    ]
    ready = [
        {
            "cluster": "yttrium-prod",
            "displayName": "yttrium",
            "reservations": [{"pool": "exp", "status": "Ready", "server": "https://p:443"}],
        }
    ]
    fake.access = [pending, ready]
    result = _run(["reserve", "exp", "-n", "node-1", "--yes", "--wait"])
    assert result.exit_code == 0, result.clean
    assert "Provisioning" in result.clean
    assert "prime factory k8s login yttrium-prod --pool exp" in result.clean


def _existing(name="exp", nodes=("node-3",), credential="cred-1", dev=False):
    entry = _reservation(name, nodes=nodes)
    entry["pool"]["tailscaleCredentialId"] = credential
    entry["pool"]["devPrimeFactoryOperator"] = dev
    return entry


def test_reserve_retry_resumes_with_the_reservations_own_nodes_and_tailnet(fake):
    # node-3 reads unavailable (it's the reservation's own); the retry still
    # goes through with it, the stored credential and dev operator setting.
    fake.reservations = [_existing(dev=True)]
    fake.credentials = [{"id": "x", "name": "other"}, {"id": "cred-1", "name": "acme-tailnet"}]
    result = _run(["reserve", "exp", "--node", "node-1", "-m", "carol@acme.ai", "--yes"])
    assert result.exit_code == 0, result.clean
    assert "resuming it" in result.clean
    assert "--node is ignored when resuming" in result.clean
    call = fake.called("reserve")[0][1]
    assert call["node_names"] == ["node-3"]
    assert call["tailscale_credential_id"] == "cred-1"
    assert call["dev_prime_factory_operator"] is True
    assert call["member_user_ids"] == [ME, CAROL]


def test_reserve_refuses_to_resume_a_reservation_being_released(fake):
    entry = _existing()
    entry["pool"]["releaseRequestedAt"] = "2026-12-11T00:00:00Z"
    fake.reservations = [entry]
    result = _run(["reserve", "exp", "--yes"])
    assert result.exit_code == 1
    assert "is being released" in result.clean
    assert "resuming" not in result.clean
    assert fake.called("reserve") == []


def test_reserve_rerun_command_keeps_no_self_when_you_cant_be_identified(fake, monkeypatch):
    fake.state["interactive"] = True
    monkeypatch.setattr(pools, "Config", lambda: SimpleNamespace(team_id="team-1", user_id=None))
    monkeypatch.setattr(pools, "APIClient", lambda: SimpleNamespace(get=lambda path: {}))
    # nodes 1; members: carol (2); confirm.
    result = _run(["reserve", "exp"], input="1\n2\ny\n")
    assert result.exit_code == 0, result.clean
    assert fake.called("reserve")[0][1]["member_user_ids"] == [CAROL]
    assert "--member carol@acme.ai --no-self" in result.clean


def test_reserve_retry_interactive_skips_the_node_picker(fake):
    fake.state["interactive"] = True
    fake.reservations = [_existing()]
    # members: keep the marked one; confirm.
    result = _run(["reserve", "exp"], input="\ny\n")
    assert result.exit_code == 0, result.clean
    assert "Select nodes" not in result.clean
    assert fake.called("reserve")[0][1]["node_names"] == ["node-3"]


def test_reserve_asks_the_platform_who_you_are_when_not_saved(fake, monkeypatch):
    monkeypatch.setattr(pools, "Config", lambda: SimpleNamespace(team_id="team-1", user_id=None))
    monkeypatch.setattr(
        pools, "APIClient", lambda: SimpleNamespace(get=lambda path: {"data": {"id": ME}})
    )
    result = _run(["reserve", "exp", "-n", "node-1", "--yes"])
    assert result.exit_code == 0, result.clean
    assert fake.called("reserve")[0][1]["member_user_ids"] == [ME]


def test_reserve_refuses_when_you_cant_be_identified(fake, monkeypatch):
    monkeypatch.setattr(pools, "Config", lambda: SimpleNamespace(team_id="team-1", user_id=None))
    monkeypatch.setattr(pools, "APIClient", lambda: SimpleNamespace(get=lambda path: {}))
    result = _run(["reserve", "exp", "-n", "node-1", "--yes"])
    assert result.exit_code == 1
    assert "--no-self" in result.clean
    assert fake.called("reserve") == []


def test_reserve_wait_is_skipped_when_your_own_grant_failed(fake):
    fake.reserve_response = {
        "pool": {"id": "p-new"},
        "memberOutcomes": [{"userId": ME, "status": "failed", "error": "quota"}],
    }
    result = _run(["reserve", "exp", "-n", "node-1", "--yes", "--wait"])
    assert result.exit_code == 1
    assert "nothing to wait for" in result.clean
    assert fake.called("login_access") == []


def test_ambiguous_member_name_is_an_error(fake, monkeypatch):
    monkeypatch.setattr(
        pools,
        "fetch_team_members",
        lambda _client, team_id: [
            {"userId": "u1", "userName": "Sam", "userEmail": "sam1@acme.ai"},
            {"userId": "u2", "userName": "Sam", "userEmail": "sam2@acme.ai"},
        ],
    )
    result = _run(["members", "add", "alpha", "Sam"])
    assert result.exit_code == 1
    assert "sam1@acme.ai, sam2@acme.ai" in result.clean
    assert fake.called("add_members") == []
    result = _run(["members", "add", "alpha", "sam2@acme.ai"])
    assert result.exit_code == 0, result.clean
    assert fake.called("add_members") == [("add_members", "p-alpha", ["u2"])]


# ---------------------------------------------------------------------------
# reserve, interactive
# ---------------------------------------------------------------------------


def test_reserve_interactive_walks_every_step(fake):
    fake.state["interactive"] = True
    fake.state["clusters"] = [_cluster("c0", "serval"), _cluster()]
    fake.credentials = [{"id": "a", "name": "one"}, {"id": "cred-2", "name": "two"}]
    answers = "\n".join(
        [
            "2",  # cluster: yttrium
            "Bad_Name",  # re-prompted
            "exp",
            "1-2",  # nodes (node-3 is cordoned, not offered)
            "",  # members: keep the marked one (me)
            "2",  # credential: two
            "y",  # confirm
        ]
    )
    result = _run(["reserve", "--team", "team-9"], input=answers + "\n")
    assert result.exit_code == 0, result.clean
    call = fake.called("reserve")[0][1]
    assert call["prime_cluster_id"] == "c1"
    assert call["pool_name"] == "exp"
    assert call["node_names"] == ["node-1", "node-2"]
    assert call["member_user_ids"] == [ME]
    assert call["tailscale_credential_id"] == "cred-2"
    assert "node-3: Cordoned" in result.clean
    assert "lowercase" in result.clean
    assert (
        "prime factory k8s reserve exp --cluster yttrium --node node-1 --node node-2 "
        "--tailscale-credential two --team team-9" in result.clean
    )


def test_reserve_interactive_without_the_node_route_asks_for_flags(fake):
    fake.state["interactive"] = True
    fake.errors["candidate_nodes"] = MethodNotAllowedError("Method Not Allowed", status_code=405)
    result = _run(["reserve", "exp"])
    assert result.exit_code == 1
    assert "Pass --node instead" in result.clean


def test_reserve_interactive_counts_unavailable_nodes_by_reason_on_big_clusters(fake):
    fake.state["interactive"] = True
    fake.candidates = _candidates(
        nodes=[_node(f"s-{i}", False, "Claimed by Slurm") for i in range(20)]
        + [_node("c-1", False, "Cordoned"), _node("free-1")]
    )
    result = _run(["reserve", "exp"], input="q\n")
    assert "21 node(s) can't be reserved now" in result.clean
    assert "20  Claimed by Slurm (s-0, …)" in result.clean
    assert "1  Cordoned (c-1)" in result.clean
    assert "s-5" not in result.clean


def test_reserve_interactive_cancel_makes_no_call(fake):
    fake.state["interactive"] = True
    result = _run(["reserve", "exp"], input="q\n")
    assert result.exit_code == 0
    assert "Cancelled" in result.clean
    assert fake.called("reserve") == []


# ---------------------------------------------------------------------------
# scale / release / members / reservations
# ---------------------------------------------------------------------------


def test_scale_adds_and_removes_against_the_read_version(fake):
    fake.reservations = [_reservation(nodes=("node-1", "node-2"))]
    result = _run(["scale", "alpha", "--add-node", "node-4", "--remove-node", "node-2", "--yes"])
    # node-4 isn't a known node: refused before any write.
    assert result.exit_code == 1
    assert "node-4: not a node of this cluster" in result.clean
    fake.candidates = _candidates(nodes=[_node("node-1"), _node("node-2"), _node("node-4")])
    result = _run(["scale", "alpha", "--add-node", "node-4", "--remove-node", "node-2", "--yes"])
    assert result.exit_code == 0, result.clean
    assert fake.called("scale") == [("scale", "p-alpha", ["node-1", "node-4"], 3)]


def test_scale_no_change_makes_no_call(fake):
    result = _run(["scale", "alpha", "--node", "node-1", "--yes"])
    assert result.exit_code == 0
    assert "No change" in result.clean
    assert fake.called("scale") == []


def test_scale_interactive_preselects_the_held_nodes(fake):
    fake.state["interactive"] = True
    fake.candidates = _candidates(
        nodes=[_node("node-1", False, "In reservation alpha"), _node("node-2"), _node("node-3")]
    )
    # Held node-1 is choice 1 (marked); add node-3 (choice 3), then confirm.
    result = _run(["scale", "alpha"], input="1,3\ny\n")
    assert result.exit_code == 0, result.clean
    assert fake.called("scale")[0][2] == ["node-1", "node-3"]


def test_scale_conflict_explains_the_retry(fake):
    fake.errors["scale"] = APIError("membership version is stale", status_code=409)
    result = _run(["scale", "alpha", "--node", "node-2", "--yes"])
    assert result.exit_code == 1
    assert "try again" in result.clean


def test_ambiguous_name_needs_the_cluster(fake):
    other = _reservation()
    other["pool"] = dict(other["pool"], id="p-alpha-2", primeClusterId="c2")
    fake.reservations = [_reservation(), other]
    fake.state["clusters"] = [_cluster(), _cluster("c2", "serval")]
    result = _run(["release", "alpha", "--yes"])
    assert result.exit_code == 1
    assert "Pass --cluster" in result.clean
    result = _run(["release", "alpha", "--cluster", "serval", "--yes"])
    assert result.exit_code == 0, result.clean
    assert fake.called("release") == [("release", "p-alpha-2")]


def test_members_add_and_remove(fake):
    result = _run(["members", "add", "alpha", "dave@acme.ai"])
    assert result.exit_code == 0, result.clean
    assert fake.called("add_members") == [("add_members", "p-alpha", ["user-dave"])]
    result = _run(["members", "remove", "alpha", "carol@acme.ai", "--yes"])
    assert result.exit_code == 0, result.clean
    assert fake.called("remove_member") == [("remove_member", "p-alpha", "g-carol")]


def test_members_add_refuses_a_non_member(fake):
    result = _run(["members", "add", "alpha", "stranger@x.ai"])
    assert result.exit_code == 1
    assert "not a member of this team" in result.clean
    assert fake.called("add_members") == []


def test_reservations_table(fake):
    result = _run(["reservations"])
    assert result.exit_code == 0, result.clean
    assert "alpha" in result.clean and "yttrium" in result.clean
    assert "carol@acme.ai" in result.clean


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [("1,3-5", [0, 2, 3, 4]), ("all", [0, 1, 2, 3, 4, 5]), ("4-2", [1, 2, 3]), ("2 2", [1])],
)
def test_parse_selection(text, expected):
    assert parse_selection(text, 6) == expected


@pytest.mark.parametrize("text", ["0", "7", "a", "1-x"])
def test_parse_selection_rejects(text):
    with pytest.raises(ValueError):
        parse_selection(text, 6)


@pytest.mark.parametrize(
    "name,ok",
    [("exp", True), ("a-b-1", True), ("-a", False), ("A", False), ("x" * 23, False), ("", False)],
)
def test_validate_pool_name(name, ok):
    assert (pools.validate_pool_name(name) is None) is ok


def test_api_client_accepts_a_json_array_only_when_asked():
    client = APIClient(api_key="k", require_auth=False)
    client.client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[{"a": 1}]))
    )
    assert client.get("/factory/k8s-pools", allow_list=True) == [{"a": 1}]
    with pytest.raises(APIError, match="not a dictionary"):
        client.get("/factory/k8s-pools")

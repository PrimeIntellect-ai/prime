import asyncio
import inspect
import json

import httpx
import pytest
from fake_hub import API, error

from prime_hub import (
    AsyncHubClient,
    AsyncTasks,
    AsyncTasksets,
    ConflictError,
    HubClient,
    HubError,
    NotFoundError,
    RateLimitedError,
    Tasks,
    Tasksets,
    TransportError,
    UnauthorizedError,
)


@pytest.fixture
def many(client, make_task):
    folders = [make_task(f"t{i:03}") for i in range(120)]
    client.tasks.upload(folders, owner="research").raise_for_failures()
    return [f"t{i:03}" for i in range(120)]


def test_lists_read_every_page(client, hub, many, monkeypatch):
    assert [task.name for task in client.tasks.list(owner="research", sort="name")] == many
    assert hub.calls("GET", "/api/v1/hub/tasks") == 1
    monkeypatch.setattr("prime_hub.client._PAGE", 50)
    assert [task.name for task in client.tasks.list(owner="research", sort="name")] == many
    assert hub.calls("GET", "/api/v1/hub/tasks") == 4
    assert len(client.tasks.list(limit=7)) == 7
    assert client.tasks.list(owner="alice") == []


def test_labels_and_their_filter(client, many):
    result = client.tasks.label("research", many[:3], add=["x"], dry_run=True)
    assert (result.updated, result.dry_run) == (3, True)
    assert client.tasks.list(labels=["x"]) == []
    client.tasks.label("research", many[:3], add=["x"])
    assert [task.name for task in client.tasks.list(labels=["x"])] == many[:3]
    assert client.tasks.label("research", many[:3], remove=["x"]).updated == 3


def test_a_thousand_at_a_time(client, hub, many, monkeypatch):
    monkeypatch.setattr("prime_hub.client.MAX_PER_EDIT", 50)
    assert client.tasks.label("research", many + many, add=["x"]).total == 120
    client.tasksets.create("research", "set")
    added = client.tasksets.add("research", "set", [f"research/{name}" for name in many])
    assert (added.added, added.member_count) == (120, 120)
    members = client.tasksets.members("research", "set")
    assert [member.task.name for member in members] == many
    removed = client.tasksets.remove("research", "set", positions=list(range(1, 61)))
    assert (removed.removed, removed.member_count) == (60, 60)


def test_members_of_several_owners_keep_their_order(client, hub, make_task):
    root = make_task("a")
    for owner, name in (("research", "a"), ("alice", "b"), ("research", "c")):
        client.tasks.upload(root, owner=owner, name=name)
    client.tasksets.get_or_create("research", "set")
    client.tasksets.add("research", "set", ["research/a", "alice/b", "research/c@1"])
    members = client.tasksets.members("research", "set")
    assert [(m.task.owner, m.task.name) for m in members] == [
        ("research", "a"),
        ("alice", "b"),
        ("research", "c"),
    ]
    with pytest.raises(ValueError):
        client.tasksets.add("research", "set", [])


def test_edit_sends_only_what_changes(client, hub, many):
    client.tasks.update("research", "t000", description=None)
    assert hub.bodies[-1] == {"description": None}
    client.tasks.update("research", "t000", new_name="g/new", labels=["a"])
    assert hub.bodies[-1] == {"new_name": "g/new", "labels": ["a"]}
    assert client.tasks.get("research", "g/new").version.version == 1


def test_archive_and_restore(client, many):
    assert client.tasks.archive("research", "t000").archived_at
    assert "t000" not in [task.name for task in client.tasks.list()]
    assert [task.name for task in client.tasks.list(archived=True)] == ["t000"]
    assert client.tasks.restore("research", "t000").archived_at is None


def test_releases(client, many):
    client.tasksets.create("research", "set", description="d")
    with pytest.raises(ConflictError) as caught:
        client.tasksets.release("research", "set")
    assert caught.value.code == "taskset_empty"
    client.tasksets.add("research", "set", ["research/t000"])
    assert client.tasksets.release("research", "set").status == "created"
    assert client.tasksets.release("research", "set").status == "unchanged"
    assert client.tasksets.get_release("research", "set").release == 1
    assert [r.release for r in client.tasksets.releases("research", "set")] == [1]
    manifest = client.tasksets.manifest("research", "set").manifest
    assert [task.name for task in manifest.tasks] == ["t000"]
    with pytest.raises(NotFoundError):
        client.tasksets.get_release("research", "set", 2)


def test_get_or_create_when_the_name_is_a_task(client, many):
    with pytest.raises(ConflictError) as caught:
        client.tasksets.get_or_create("research", "t000")
    assert caught.value.code == "name_taken"


# --- requests ---------------------------------------------------------------------


def test_no_key(hub):
    with HubClient(base_url=API, transport=hub.transport) as client:
        with pytest.raises(UnauthorizedError, match="PRIME_API_KEY"):
            client.tasks.list()
    assert hub.requests == []


def test_the_key_and_address_come_from_the_environment_then_the_file(tmp_path, monkeypatch):
    config = tmp_path / "home" / ".prime" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"api_key": "file", "base_url": "https://file.test/api/v1/"}))
    with HubClient() as client:
        assert (client._http.api_key, client._http.base_url) == ("file", "https://file.test")
    monkeypatch.setenv("PRIME_API_KEY", "env")
    monkeypatch.setenv("PRIME_API_BASE_URL", "https://env.test")
    with HubClient() as client:
        assert (client._http.api_key, client._http.base_url) == ("env", "https://env.test")
    with HubClient(api_key="", base_url="https://given.test") as client:
        assert (client._http.api_key, client._http.base_url) == ("", "https://given.test")


def test_errors_carry_the_hubs_code(client, hub):
    hub.intercept = lambda request: error(418, "odd", "Why")
    with pytest.raises(HubError) as caught:
        client.tasks.list()
    assert (caught.value.status_code, caught.value.code, str(caught.value)) == (418, "odd", "Why")


def test_a_validation_error_says_what_is_wrong(client, hub):
    details = {"errors": [{"loc": ["body", "labels"], "msg": "too many"}]}
    body = {"error": {"code": "invalid_request", "message": "Invalid", "details": details}}
    hub.intercept = lambda request: httpx.Response(422, json=body)
    with pytest.raises(HubError, match="body.labels: too many"):
        client.tasks.list()


def test_an_answer_that_is_not_the_hubs(client, hub):
    hub.intercept = lambda request: httpx.Response(404, text="<html>nope</html>")
    with pytest.raises(NotFoundError) as caught:
        client.tasks.list()
    assert caught.value.code == "http_error" and caught.value.status_code == 404
    assert str(caught.value) == "Not Found"
    hub.intercept = lambda request: httpx.Response(200, text="<html>")
    with pytest.raises(TransportError):
        client.tasks.list()


def test_waiting_ends(client, hub):
    hub.intercept = lambda request: httpx.Response(429)
    with pytest.raises(RateLimitedError):
        client.tasks.list()
    assert len(hub.requests) == 8


def test_no_answer_is_said_without_the_address(client, hub):
    def intercept(request):
        raise httpx.ConnectError("[Errno 61] refused")

    hub.intercept = intercept
    with pytest.raises(TransportError) as caught:
        client.tasks.list()
    assert str(caught.value) == "Couldn't reach the Hub; check your connection and try again."
    assert isinstance(caught.value.__cause__, httpx.ConnectError)


def test_a_rename_is_not_repeated_blindly(client, hub, many):
    hub.requests.clear()
    hub.intercept = lambda request: httpx.Response(502)
    with pytest.raises(HubError):
        client.tasks.update("research", "t000", new_name="other")
    assert len(hub.requests) == 1


# --- asyncio ------------------------------------------------------------------------


def test_the_async_client_does_the_same(hub, make_task, tmp_path):
    async def main():
        async with AsyncHubClient(
            api_key="test-key", base_url=API, transport=hub.transport
        ) as client:
            await client.tasks.upload([make_task("a"), make_task("b")], owner="research")
            await client.tasksets.get_or_create("research", "set")
            await client.tasksets.add("research", "set", ["research/a", "research/b"])
            await client.tasksets.release("research", "set")
            report = await client.tasksets.download("research", "set", tmp_path / "out")
            singles = await asyncio.gather(
                *(client.tasks.download("research/a", tmp_path / f"one-{i}") for i in range(20))
            )
            with pytest.raises(NotFoundError):
                await client.tasks.get("research", "nope")
            return report, singles

    report, singles = asyncio.run(main())
    assert {item.status for item in report.items} == {"downloaded"}
    assert {item.status for item in singles} == {"downloaded"}


@pytest.mark.parametrize("sync, twin", [(Tasks, AsyncTasks), (Tasksets, AsyncTasksets)])
def test_every_method_has_an_async_twin(sync, twin):
    public = {name for name, value in vars(sync).items() if not name.startswith("_")}
    for name in public:
        assert inspect.iscoroutinefunction(getattr(twin, name)), name

import os

import httpx
import pytest
from fake_task_hub import PART, error
from prime_cli.hub import ForbiddenError, TaskFolderError, TransferFailed, folder


def test_small_tasks_share_requests(client, hub, make_task):
    folders = [make_task(f"t{i:02}") for i in range(40)]
    seen = []
    report = client.tasks.upload(
        folders,
        owner="research",
        labels=["b", "a"],
        description="d",
        progress=lambda done, total: seen.append((done, total)),
    )
    assert [item.name for item in report.items] == [f"t{i:02}" for i in range(40)]
    assert {item.status for item in report.items} == {"created"}
    assert report.items[0].version == 1 and report.items[0].owner == "research"
    assert hub.calls("POST", "/tasks/research") == 3
    assert hub.tasks["research/t00"]["labels"] == ["a", "b"]
    assert hub.tasks["research/t00"]["description"] == "d"
    assert seen[-1] == (40, 40)

    again = client.tasks.upload(folders, owner="research")
    assert {item.status for item in again.items} == {"exists"}


def test_new_content_is_a_new_version(client, make_task):
    root = make_task("t")
    assert client.tasks.upload(root, owner="research").items[0].version == 1
    (root / "instruction.md").write_text("Do it better.\n")
    item = client.tasks.upload(str(root), owner="research").items[0]
    assert (item.status, item.version) == ("created", 2)


def test_one_bad_task_fails_alone(client, hub, make_task):
    good, bad = make_task("good"), make_task("bad")
    (bad / "instruction.md").unlink()
    unreadable = make_task("unreadable")
    (unreadable / "task.toml").write_text("not toml")
    report = client.tasks.upload([bad, good, unreadable], owner="research")
    assert [item.status for item in report.items] == ["failed", "created", "failed"]
    assert "instruction.md" in report.items[0].error
    with pytest.raises(TransferFailed, match="2 of 3"):
        report.raise_for_failures()


@pytest.mark.parametrize("name", [".gitignore", ".hubignore"])
@pytest.mark.parametrize("rules", [b"\xff\xfe", b"!\n"])
def test_unreadable_ignore_rules_fail_that_task_alone(client, hub, make_task, name, rules):
    good, bad = make_task("good"), make_task("bad")
    (bad / name).write_bytes(rules)
    report = client.tasks.upload([bad, good], owner="research")
    assert [item.status for item in report.items] == ["failed", "created"]
    assert name in report.items[0].error


def test_a_file_name_that_is_not_utf8_fails_that_task_alone(client, make_task, monkeypatch):
    # Patched, because not every filesystem can hold such a name.
    good, bad = make_task("good"), make_task("bad")
    files_of = folder.files_of

    def with_a_bad_name(root):
        yield from files_of(root)
        if root.name == "bad":
            yield root / "name-\udcff"

    monkeypatch.setattr(folder, "files_of", with_a_bad_name)
    report = client.tasks.upload([bad, good], owner="research")
    assert [item.status for item in report.items] == ["failed", "created"]
    assert "surrogates" in report.items[0].error


def test_the_hub_refusing_a_task_is_that_tasks_failure(client, hub, make_task):
    def intercept(request):
        if request.url.path.endswith("/tasks/research"):
            error = {"code": "name_taken", "message": "'t' is a package"}
            return httpx.Response(200, json={"results": [{"status": "failed", "error": error}]})

    hub.intercept = intercept
    item = client.tasks.upload(make_task("t"), owner="research").items[0]
    assert (item.status, item.error_code, item.error) == (
        "failed",
        "name_taken",
        "'t' is a package",
    )


def test_what_storing_failed_is_sent_again(client, hub, make_task):
    first = []

    def intercept(request):
        if request.url.path.endswith("/tasks/research") and not first:
            first.append(1)
            error = {"code": "storage_error", "message": "send it again"}
            return httpx.Response(200, json={"results": [{"status": "failed", "error": error}]})

    hub.intercept = intercept
    assert client.tasks.upload(make_task("t"), owner="research").items[0].status == "created"


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_refusal_that_passes(client, hub, make_task, status):
    left = [2]

    def intercept(request):
        if request.method == "POST" and left[0]:
            left[0] -= 1
            return httpx.Response(status, text="<html>429</html>")

    hub.intercept = intercept
    assert client.tasks.upload(make_task("t"), owner="research").items[0].status == "created"


def test_a_lost_connection_passes(client, hub, make_task):
    left = [2]

    def intercept(request):
        if request.method == "POST" and left[0]:
            left[0] -= 1
            raise httpx.ReadError("gone")

    hub.intercept = intercept
    assert client.tasks.upload(make_task("t"), owner="research").items[0].status == "created"


def test_not_configured_is_not_waited_for(client, hub, make_task):
    hub.intercept = lambda request: error(503, "tasks_unavailable", "Not here")
    item = client.tasks.upload(make_task("t"), owner="research").items[0]
    assert item.error_code == "tasks_unavailable"
    assert len(hub.requests) == 1


def test_an_owner_you_cannot_upload_under_stops_everything(client, hub, make_task):
    with pytest.raises(ForbiddenError):
        client.tasks.upload([make_task("a"), make_task("b")], owner="someone-else")


def test_two_folders_with_one_name(client, hub, make_task):
    with pytest.raises(TaskFolderError, match="both named 'org/t'"):
        client.tasks.upload(
            [make_task("a", name="org/t"), make_task("b", name="org/t")], owner="research"
        )
    assert hub.requests == []


def test_a_name_for_one_task(client, hub, make_task):
    root = make_task("a", name="org/t")
    client.tasks.upload(root, owner="research", name="other/name")
    assert list(hub.tasks) == ["research/other/name"]
    with pytest.raises(TaskFolderError):
        client.tasks.upload([root, make_task("b")], owner="research", name="x")
    assert client.tasks.upload(root, owner="research", name="no spaces").failures


# --- large tasks ----------------------------------------------------------------


@pytest.fixture
def large(make_task):
    root = make_task("large")
    (root / "environment" / "blob").write_bytes(os.urandom(2 * PART + 1000))
    return root


def test_a_large_task_goes_in_parts(client, hub, large, make_task):
    report = client.tasks.upload([make_task("small"), large], owner="research")
    assert [item.status for item in report.items] == ["created", "created"]
    assert hub.calls("PUT", "/upload-") == 3
    assert client.tasks.upload(large, owner="research").items[0].status == "exists"
    assert hub.calls("PUT", "/upload-") == 3


def test_an_interrupted_large_upload_resumes(client, hub, large):
    def intercept(request):
        if request.method == "PUT" and request.url.path.endswith("/3"):
            return httpx.Response(403)

    hub.intercept = intercept
    item = client.tasks.upload(large, owner="research").items[0]
    assert item.status == "failed" and item.error == "The upload was refused"
    hub.intercept = None
    sent = hub.calls("PUT", "/upload-")
    assert client.tasks.upload(large, owner="research").items[0].status == "created"
    assert hub.calls("PUT", "/upload-") == sent + 1


def test_a_lost_answer_to_complete_is_found_again(client, hub, large):
    left = [1]

    def intercept(request):
        if request.url.path.endswith("/complete") and left[0]:
            left[0] -= 1
            hub._complete(request.url.path.split("/")[-2])
            raise httpx.ReadTimeout("gone")

    hub.intercept = intercept
    item = client.tasks.upload(large, owner="research").items[0]
    assert (item.status, item.version) == ("exists", 1)


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_refusal_to_complete_that_passes(client, hub, large, status):
    left = [2]

    def intercept(request):
        if request.url.path.endswith("/complete") and left[0]:
            left[0] -= 1
            return httpx.Response(status, text="<html>later</html>")

    hub.intercept = intercept
    assert client.tasks.upload(large, owner="research").items[0].status == "created"
    assert hub.calls("POST", "/complete") == 3


def test_a_large_task_the_hub_refuses(client, hub, large):
    hub.intercept = lambda request: (
        error(422, "invalid_task", "No good") if request.url.path.endswith("/complete") else None
    )
    item = client.tasks.upload(large, owner="research").items[0]
    assert (item.status, item.error_code) == ("failed", "invalid_task")
    assert hub.calls("POST", "/complete") == 1

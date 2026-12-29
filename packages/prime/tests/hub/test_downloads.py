import json

import httpx
import pytest
from prime_cli.hub import (
    IntegrityError,
    NotFoundError,
    Ref,
    TaskFolderError,
    content_hash,
    folder_names,
)


def left_behind(path):
    return [p.name for p in path.rglob("*") if p.name.startswith(".prime-hub")]


@pytest.fixture
def stored(client, make_task):
    """Three tasks in a taskset, released once."""
    folders = [make_task(f"src/t{i}", name=f"org/t{i}", text=f"{i}\n") for i in range(3)]
    client.tasks.upload(folders, owner="research").raise_for_failures()
    client.tasksets.get_or_create("research", "set")
    client.tasksets.add("research", "set", [f"research/org/t{i}" for i in range(3)])
    client.tasksets.release("research", "set")
    return folders


def test_one_task(client, stored, tmp_path):
    item = client.tasks.download("research/org/t1", tmp_path / "out")
    assert (item.status, item.version) == ("downloaded", 1)
    assert content_hash(tmp_path / "out") == content_hash(stored[1])
    assert client.tasks.download("research/org/t1@1", tmp_path / "out").status == "skipped"
    by_id = client.tasks.download_version(item.version_id, tmp_path / "again")
    assert by_id.status == "downloaded"


def test_an_old_version(client, stored, tmp_path):
    (stored[0] / "instruction.md").write_text("new\n")
    client.tasks.upload(stored[0], owner="research")
    client.tasks.download("research/org/t0@1", tmp_path / "one")
    client.tasks.download(Ref("research", "org/t0"), tmp_path / "two")
    assert (tmp_path / "one" / "instruction.md").read_text() == "0\n"
    assert (tmp_path / "two" / "instruction.md").read_text() == "new\n"


def test_an_edited_folder_is_never_written_over(client, stored, tmp_path):
    out = tmp_path / "out"
    client.tasks.download("research/org/t1", out)
    (out / "instruction.md").write_text("mine\n")
    with pytest.raises(TaskFolderError, match="left alone"):
        client.tasks.download("research/org/t1", out)
    assert (out / "instruction.md").read_text() == "mine\n"


def test_an_empty_folder_is_filled_and_a_link_is_not_followed(client, stored, tmp_path):
    (tmp_path / "empty").mkdir()
    assert client.tasks.download("research/org/t1", tmp_path / "empty").status == "downloaded"
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(TaskFolderError, match="symbolic link"):
        client.tasks.download("research/org/t1", tmp_path / "link")
    (tmp_path / "file").write_text("x")
    with pytest.raises(TaskFolderError, match="isn't a folder"):
        client.tasks.download("research/org/t1", tmp_path / "file")


@pytest.mark.parametrize("damage", [lambda b: b[:-10], lambda b: b + b"x", lambda b: b"junk" * 100])
def test_a_damaged_download_leaves_nothing(client, hub, stored, tmp_path, damage):
    version = hub.tasks["research/org/t1"]["versions"][0]
    hub.objects[version["id"]] = damage(hub.objects[version["id"]])
    with pytest.raises(IntegrityError):
        client.tasks.download("research/org/t1", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert left_behind(tmp_path) == []


def test_another_archive_than_described(client, hub, stored, tmp_path):
    versions = [hub.tasks[f"research/org/t{i}"]["versions"][0] for i in (0, 1)]
    hub.objects[versions[0]["id"]] = hub.objects[versions[1]["id"]]
    versions[0]["archive_size"] = versions[1]["archive_size"]
    with pytest.raises(IntegrityError, match="isn't the archive"):
        client.tasks.download("research/org/t0", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_interrupted_download_starts_over(client, hub, stored, tmp_path):
    left = [2]

    def intercept(request):
        if request.url.host == "storage.test" and left[0]:
            left[0] -= 1
            raise httpx.ReadError("gone")

    hub.intercept = intercept
    assert client.tasks.download("research/org/t1", tmp_path / "out").status == "downloaded"


def test_no_such_task(client, stored, tmp_path):
    with pytest.raises(NotFoundError) as caught:
        client.tasks.download("research/nope", tmp_path / "out")
    assert caught.value.code == "task_not_found"
    with pytest.raises(NotFoundError):
        client.tasks.download("research/org/t0@9", tmp_path / "out")


# --- a selection ------------------------------------------------------------------


def test_a_selection(client, stored, tmp_path):
    out = tmp_path / "out"
    report = client.tasks.download_many(
        ["research/org/t0", "research/nope", "research/org/t2", "research/org/t0"], out
    )
    assert [item.status for item in report.items] == ["downloaded", "failed", "downloaded"]
    assert report.failures[0].error_code == "task_not_found"
    assert sorted(p.name for p in out.iterdir()) == ["org--t0", "org--t2"]
    again = client.tasks.download_many(["research/org/t0", "research/org/t2"], out)
    assert {item.status for item in again.items} == {"skipped"}


def test_folders_keep_their_names_when_a_lookup_fails(client, hub, stored, make_task, tmp_path):
    client.tasks.upload(stored[0], owner="alice", name="org/t0")
    broken = [True]

    def intercept(request):
        if broken[0] and request.url.path.endswith("/task-archives/alice"):
            return httpx.Response(500, json={"error": {"code": "internal_error", "message": "x"}})

    hub.intercept = intercept
    wanted = ["research/org/t0", "alice/org/t0"]
    out = tmp_path / "out"
    assert len(client.tasks.download_many(wanted, out).failures) == 1
    broken[0] = False
    again = client.tasks.download_many(wanted, out)
    assert [item.status for item in again.items] == ["skipped", "downloaded"]
    assert sorted(p.name for p in out.iterdir()) == ["org--t0--alice", "org--t0--research"]


def test_an_empty_folder_taken_meanwhile(client, hub, stored, tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    import prime_cli.hub.downloads as downloads

    rename = downloads.os.rename

    def beaten(source, target):
        monkeypatch.setattr(downloads.os, "rename", rename)
        client.tasks.download("research/org/t1", tmp_path / "other")
        rename(tmp_path / "other", target)
        rename(source, target)

    monkeypatch.setattr(downloads.os, "rename", beaten)
    assert client.tasks.download("research/org/t1", out).status == "downloaded"


def test_progress_reaches_the_end_whatever_fails(client, hub, stored, tmp_path, monkeypatch):
    seen = []
    tell = lambda done, total: seen.append((done, total))  # noqa: E731
    client.tasks.download_many(["research/a", "research/b"], tmp_path / "x", progress=tell)
    assert seen == [(2, 2)]
    monkeypatch.setattr("prime_cli.hub.downloads._FIRST_LINKS", 1)

    def intercept(request):
        if request.url.path.endswith("/archives") and "cursor" in request.url.params:
            return httpx.Response(500, json={"error": {"code": "internal_error", "message": "x"}})

    hub.intercept = intercept
    client.tasksets.download("research", "set", tmp_path / "out", progress=tell)
    assert seen[-1] == (3, 3)


def test_a_selection_is_looked_up_many_at_once(client, hub, make_task, tmp_path, monkeypatch):
    monkeypatch.setattr("prime_cli.hub.downloads._LINKS_PER_LOOK_UP", 5)
    folders = [make_task(f"src/t{i:02}") for i in range(12)]
    client.tasks.upload(folders, owner="research")
    client.tasks.upload(folders[:2], owner="alice")
    wanted = [f"research/t{i:02}" for i in range(12)] + ["alice/t00", "alice/t01@1"]
    report = client.tasks.download_many(wanted, tmp_path / "out")
    assert {item.status for item in report.items} == {"downloaded"}
    assert [f"{item.owner}/{item.name}" for item in report.items] == [
        ref.partition("@")[0] for ref in wanted
    ]
    assert hub.calls("POST", "/task-archives/") == 4


def test_links_to_many_tasks(client, hub, stored):
    hub.intercept = lambda request: (
        httpx.Response(500, json={"error": {"code": "internal_error", "message": "x"}})
        if request.url.path.endswith("/task-archives/broken")
        else None
    )
    good, missing, no_version, failed = client.tasks.archive_links(
        ["research/org/t1", "research/nope", "research/org/t1@9", "broken/t"]
    )
    assert (good.version.name, good.version.version) == ("org/t1", 1)
    assert isinstance(missing, NotFoundError) and missing.code == "task_not_found"
    assert no_version.code == "task_version_not_found"
    assert failed.code == "internal_error"
    assert client.tasks.archive_links([]) == []


def test_an_answer_for_another_number_of_tasks(client, hub, stored):
    hub.intercept = lambda request: httpx.Response(200, json={"results": [], "expires_at": "x"})
    (failed,) = client.tasks.archive_links(["research/org/t1"])
    assert "another number" in str(failed)


def test_an_empty_selection(client, hub, tmp_path):
    assert client.tasks.download_many([], tmp_path / "out").items == []
    assert hub.requests == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "tasks, names",
    [
        ([("o", "a/b", "1"), ("o", "c", "2")], ["a--b", "c"]),
        ([("o", "a", "1"), ("p", "a", "2")], ["a--o", "a--p"]),
        ([("o", "a/b", "1"), ("o", "a--b", "2")], ["a--b--o--1", "a--b--o--2"]),
        ([("o", "A", "1"), ("o", "a", "2")], ["A--o--1", "a--o--2"]),
        ([("o", "x" * 200, "1")], ["task-1"]),
        ([("o", "con", "1")], ["task-1"]),
        ([("o", "a", "1"), ("p", "a", "2"), ("q", "a--o", "3")], None),
    ],
)
def test_folder_names(tasks, names):
    found = folder_names(tasks)
    assert len({name.casefold() for name in found}) == len(tasks)
    assert names is None or found == names


# --- a release ----------------------------------------------------------------------


def test_a_release(client, hub, stored, tmp_path):
    out = tmp_path / "out"
    seen = []
    report = client.tasksets.download(
        "research", "set", out, progress=lambda done, total: seen.append((done, total))
    )
    assert [item.status for item in report.items] == ["downloaded"] * 3
    assert seen[-1] == (3, 3)
    manifest = json.loads((out / "manifest.json").read_text())
    paths = json.loads((out / "paths.json").read_text())
    for task, folder in zip(manifest["tasks"], stored):
        assert content_hash(out / paths[task["version_id"]]) == task["content_hash"]
        assert task["content_hash"] == content_hash(folder)
    assert left_behind(out) == []


def test_a_release_resumes(client, hub, stored, tmp_path):
    out = tmp_path / "out"
    client.tasksets.download("research", "set", out)
    (out / "tasks" / "org--t1" / "instruction.md").unlink()
    (out / "tasks" / "org--t1").rename(tmp_path / "gone")
    (out / "tasks" / "org--t2" / "instruction.md").write_text("mine\n")
    hub.requests.clear()
    report = client.tasksets.download("research", "set", out, release=1)
    assert [item.status for item in report.items] == ["skipped", "downloaded", "failed"]
    assert (out / "tasks" / "org--t2" / "instruction.md").read_text() == "mine\n"
    archives = [p for m, p in hub.requests if p.startswith("/task-")]
    assert len(archives) == 1


def test_a_whole_release_again_asks_for_no_links(client, hub, stored, tmp_path):
    client.tasksets.download("research", "set", tmp_path / "out")
    hub.requests.clear()
    report = client.tasksets.download("research", "set", tmp_path / "out")
    assert {item.status for item in report.items} == {"skipped"}
    assert hub.calls("GET", "/archives") == 0


def test_a_folder_that_holds_something_else(client, hub, stored, tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x").write_text("x")
    with pytest.raises(TaskFolderError, match="isn't empty"):
        client.tasksets.download("research", "set", tmp_path / "other")
    client.tasksets.download("research", "set", tmp_path / "one")
    (stored[0] / "instruction.md").write_text("new\n")
    client.tasks.upload(stored[0], owner="research")
    client.tasksets.release("research", "set")
    with pytest.raises(TaskFolderError, match="another release"):
        client.tasksets.download("research", "set", tmp_path / "one")
    client.tasksets.download("research", "set", tmp_path / "one", release=1)


def test_links_come_in_pages(client, hub, make_task, tmp_path, monkeypatch):
    monkeypatch.setattr("prime_cli.hub.downloads._FIRST_LINKS", 3)
    monkeypatch.setattr("prime_cli.hub.downloads._LINKS", 4)
    folders = [make_task(f"src/t{i:02}") for i in range(12)]
    client.tasks.upload(folders, owner="research")
    client.tasksets.get_or_create("research", "set")
    client.tasksets.add("research", "set", [f"research/t{i:02}" for i in range(12)])
    client.tasksets.release("research", "set")
    report = client.tasksets.download("research", "set", tmp_path / "out")
    assert {item.status for item in report.items} == {"downloaded"}
    assert hub.calls("GET", "/archives") == 4


def test_an_expired_link_is_renewed(client, hub, stored, tmp_path):
    refused = set()

    def intercept(request):
        path = request.url.path
        if path.startswith("/task-") and request.url.host == "storage.test":
            if path not in refused:
                refused.add(path)
                return httpx.Response(400)

    hub.intercept = intercept
    report = client.tasksets.download("research", "set", tmp_path / "out")
    assert {item.status for item in report.items} == {"downloaded"}
    assert hub.calls("GET", "/task-versions/") == 3


def test_links_that_stop_coming_fail_only_the_rest(client, hub, stored, tmp_path, monkeypatch):
    monkeypatch.setattr("prime_cli.hub.downloads._FIRST_LINKS", 2)

    def intercept(request):
        if request.url.path.endswith("/archives") and "cursor" in request.url.params:
            return httpx.Response(500, json={"error": {"code": "internal_error", "message": "x"}})

    hub.intercept = intercept
    report = client.tasksets.download("research", "set", tmp_path / "out")
    assert [item.status for item in report.items].count("failed") == 1
    hub.intercept = None
    again = client.tasksets.download("research", "set", tmp_path / "out")
    assert [item.status for item in again.items].count("skipped") == 2 and not again.failures


def test_a_changed_manifest_is_refused(client, hub, stored, tmp_path):
    key = hub.tasksets["research/set"]["releases"][0]["key"]
    hub.objects[key] += b" "
    with pytest.raises(IntegrityError, match="manifest"):
        client.tasksets.download("research", "set", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_download_killed_before_its_manifest_can_be_run_again(client, hub, stored, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / ".prime-hub-x1").write_text("{")
    report = client.tasksets.download("research", "set", tmp_path / "out")
    assert {item.status for item in report.items} == {"downloaded"}

import importlib.util
import json
from pathlib import Path

import httpx
import pytest
from prime_cli.commands.tasks import app as tasks_app
from prime_cli.commands.tasksets import app as tasksets_app
from prime_cli.core.client import APIClient
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()

_FAKE = Path(__file__).resolve().parent / "hub" / "fake_task_hub.py"
_spec = importlib.util.spec_from_file_location("fake_task_hub", _FAKE)
assert _spec is not None and _spec.loader is not None
fake_hub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_hub)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    fake = fake_hub.FakeHub()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("PRIME_API_KEY", "test-key")
    monkeypatch.setenv("PRIME_API_BASE_URL", fake_hub.API)
    monkeypatch.setenv("PRIME_TEAM_ID", "team-1")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.delenv("PRIME_CONTEXT", raising=False)
    monkeypatch.chdir(tmp_path)

    from prime_cli.hub import HubClient

    monkeypatch.setattr(
        "prime_cli.commands.tasks.HubClient",
        lambda **options: HubClient(**options, transport=fake.transport),
    )
    original = APIClient.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.client = httpx.Client(transport=fake.transport, headers=self.client.headers)

    monkeypatch.setattr(APIClient, "__init__", init)
    return fake


def run_tasks(*args, input=None, ok=True):
    result = runner.invoke(app, ["tasks", *map(str, args)], input=input)
    assert (result.exit_code == 0) is ok, result.output
    return result


def run_tasksets(*args, input=None, ok=True):
    result = runner.invoke(app, ["tasksets", *map(str, args)], input=input)
    assert (result.exit_code == 0) is ok, result.output
    return result


def tasks_json(*args, **kwargs):
    return json.loads(run_tasks(*args, "--output", "json", **kwargs).stdout)


def tasksets_json(*args, **kwargs):
    return json.loads(run_tasksets(*args, "--output", "json", **kwargs).stdout)


def make(name, count=1):
    folders = [Path(name)] if count == 1 else [Path(name, f"t{i:02}") for i in range(count)]
    for folder in folders:
        for path, text in {
            "task.toml": 'version = "1.0"\n',
            "instruction.md": "Say hello.\n",
            "environment/Dockerfile": "FROM python:3.12-slim\n",
            "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
        }.items():
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text(text)
    return Path(name)


def test_command_surface_uses_separate_tasks_and_tasksets_groups(hub):
    assert {c.name for c in tasks_app.registered_commands} == {
        "push",
        "list",
        "show",
        "annotate",
        "pull",
        "edit",
        "archive",
        "restore",
    }
    assert {c.name for c in tasksets_app.registered_commands} == {
        "list",
        "show",
        "pull",
        "add",
        "remove",
        "release",
        "edit",
        "archive",
        "restore",
    }
    # Both run, but `prime --help` doesn't list them yet.
    hidden = {group.name: group.hidden for group in app.registered_groups}
    assert hidden["tasks"] is True and hidden["tasksets"] is True
    assert "Upload, version, and pull tasks" in run_tasks("--help").stdout
    assert "tasksets" not in runner.invoke(app, ["--help"]).stdout


def test_push_a_task(hub):
    make("deep/hello")
    assert "Uploaded research/hello@1" in run_tasks("push", "deep/hello").stdout


def test_push_again_finds_the_same_version(hub):
    make("hello")
    run_tasks("push", "hello")
    assert "Already uploaded: research/hello@1" in run_tasks("push", "hello").stdout
    Path("hello/instruction.md").write_text("new")
    report = tasks_json("push", "hello", "--name", "org/other", "--owner", "alice")
    assert report["items"][0]["status"] == "created"
    assert "alice/org/other" in hub.tasks


def test_without_a_team_it_is_your_own_name(hub, monkeypatch):
    monkeypatch.delenv("PRIME_TEAM_ID")
    make("hello")
    run_tasks("push", "hello")
    assert list(hub.tasks) == ["alice/hello"]


def test_a_team_that_is_not_yours(hub, monkeypatch):
    monkeypatch.setenv("PRIME_TEAM_ID", "team-2")
    make("hello")
    assert "isn't one of yours" in run_tasks("push", "hello", ok=False).output
    assert "OWNER/NAME" in run_tasks("show", "hello", ok=False).output
    assert hub.tasks == {}


def test_an_owner_without_a_name_is_told_where_to_choose_one(hub, monkeypatch):
    monkeypatch.setenv("PRIME_FRONTEND_URL", "https://app.test")
    make("hello")
    hub.team_slug = None
    result = run_tasks("push", "hello", ok=False)
    assert "has no handle yet" in result.output
    assert "https://app.test/dashboard/team-profile" in result.output
    monkeypatch.delenv("PRIME_TEAM_ID")
    hub.username = None
    assert "https://app.test/dashboard/profile" in run_tasks("push", "hello", ok=False).output
    assert hub.tasks == {}


def test_push_many_into_a_taskset(hub):
    make("all", 12)
    report = tasks_json("push", "all", "--taskset", "my-set", "--label", "x", "--yes")
    assert (report["total"], report["failed"]) == (12, 0)
    assert report["taskset"] == {
        "owner": "research",
        "name": "my-set",
        "added": 12,
        "member_count": 12,
    }
    assert all(task["labels"] == ["x"] for task in hub.tasks.values())
    # Tasks that were there already get the label and the membership too.
    run_tasks("push", "all", "--taskset", "other", "--label", "y", "--yes")
    assert all(task["labels"] == ["x", "y"] for task in hub.tasks.values())
    assert len(hub.tasksets["research/other"]["members"]) == 12


@pytest.mark.parametrize("task", ["my-set", "My_Set", "my.set", "MY-_.set"])
def test_a_push_whose_own_task_has_the_tasksets_name_uploads_nothing(hub, task):
    # Under one owner, the Hub lets none of these be a task beside a taskset `my-set`.
    make(f"named/{task}")
    make("my-set")
    for push in (["push", f"named/{task}"], ["push", "my-set", "--name", task]):
        result = run_tasks(*push, "--taskset", "my-set", ok=False)
        assert "give the taskset another name" in result.output
    assert not any("/hub/" in path for _, path in hub.requests)
    assert hub.tasks == {} and hub.tasksets == {}
    # Named otherwise, or into a taskset of another name, it goes.
    run_tasks("push", "my-set", "--name", "other", "--taskset", "my-set")
    run_tasks("push", "my-set", "--taskset", "second")
    assert sorted(hub.tasksets) == ["research/my-set", "research/second"]


def test_a_push_of_older_files_into_a_taskset_says_what_a_release_takes(hub):
    make("hello")
    first = Path("hello/instruction.md").read_text()
    run_tasks("push", "hello", "--taskset", "before")
    Path("hello/instruction.md").write_text("new")
    assert "Note:" not in run_tasks("push", "hello", "--taskset", "before").output
    Path("hello/instruction.md").write_text(first)

    result = run_tasks("push", "hello", "--taskset", "my-set")

    assert "Already uploaded: research/hello@1" in result.stdout
    assert "takes each task's latest version" in result.stderr
    assert "research/hello@2 (these files are @1)" in result.stderr
    # JSON's stdout stays JSON.
    assert tasks_json("push", "hello", "--taskset", "my-set")["items"][0]["version"] == 1
    run_tasksets("release", "my-set")
    ((_, pinned),) = hub.tasksets["research/my-set"]["releases"][0]["pinned"]
    assert pinned["version"] == 2


def test_ten_tasks_are_asked_about(hub):
    make("all", 10)
    assert "--yes" in run_tasks("push", "all", ok=False).output
    assert hub.tasks == {}
    make("few", 9)
    run_tasks("push", "few")


def test_one_failure_fails_the_push_but_not_the_others(hub):
    make("all", 3)
    Path("all/t01/instruction.md").unlink()
    result = run_tasks("push", "all", "--taskset", "my-set", ok=False)
    assert "1 of 3 tasks failed" in result.output and "instruction.md" in result.output
    assert len(hub.tasks) == 2
    assert hub.tasksets == {}
    report = json.loads(run_tasks("push", "all", "--output", "json", ok=False).stdout)
    assert report["statuses"] == {"exists": 2, "failed": 1}


def test_a_task_whose_name_cannot_be_read_does_not_stop_a_taskset_push(hub):
    make("all", 2)
    Path("all/t00/task.toml").write_text("not toml =")
    # `team-1` is `research`, so the taskset would share the tasks' owner.
    result = run_tasks("push", "all", "--taskset", "my-set", ok=False)
    assert "1 of 2 tasks failed" in result.output
    assert [item["name"] for item in tasks_json("list")["items"]] == ["t01"]


def test_a_package_folder_without_tasks_points_to_env_or_pipelines_push(hub):
    Path("pkg").mkdir()
    Path("pkg/pyproject.toml").write_text("[project]\n")
    result = run_tasks("push", "pkg", ok=False)
    assert "prime env push" in result.output
    assert "prime pipelines push" in result.output


def test_repo_with_pyproject_and_nested_tasks_pushes_tasks_directly(hub):
    make("repo/tasks/hello")
    Path("repo/pyproject.toml").write_text("[project]\n")
    run_tasks("push", "repo")
    assert list(hub.tasks) == ["research/hello"]


def test_push_refuses_before_uploading(hub):
    make("hello")
    run_tasks("push", "hello", "--taskset", "Bad_Name", ok=False)
    run_tasks("push", "hello", "--taskset", "my-set@2", ok=False)
    run_tasks("push", "hello", "--name", "taken")
    assert "is a task" in run_tasks("push", "hello", "--taskset", "taken", ok=False).output
    assert list(hub.tasks) == ["research/taken"]
    assert "isn't a folder" in run_tasks("push", "nowhere", ok=False).output
    Path("empty").mkdir()
    assert "--max-depth" in run_tasks("push", "empty", ok=False).output
    run_tasks("push", "hello", "--taskset", "my-set")
    run_tasksets("archive", "my-set")
    Path("hello/instruction.md").write_text("new")
    result = run_tasks("push", "hello", "--taskset", "my-set", ok=False)
    assert "is archived" in result.output
    assert "prime tasksets restore" in result.output
    assert len(hub.tasks["research/hello"]["versions"]) == 1


def test_list_tasks_and_tasksets(hub):
    make("all", 3)
    run_tasks("push", "all", "--label", "x")
    run_tasks("push", "all/t00", "--owner", "alice", "--name", "mine")
    run_tasksets("add", "my-set", "t00", "t01")
    assert run_tasks("list", "--ids").stdout.split() == [
        "research/t00",
        "research/t01",
        "research/t02",
    ]
    assert len(run_tasks("list", "--ids", "--all").stdout.split()) == 4
    assert run_tasks("list", "--owner", "alice", "--ids").stdout == "alice/mine\n"
    assert run_tasks("list", "--label", "nope", "--ids").stdout == ""
    assert "research/t00" in run_tasks("list").stdout
    assert tasksets_json("list")["items"][0]["member_count"] == 2
    assert "my-set" in run_tasksets("list").stdout
    assert run_tasksets("list", "--ids").stdout == "research/my-set\n"


def test_list_caps_tables_by_default_but_not_ids_or_json(hub, monkeypatch):
    monkeypatch.setattr("prime_cli.commands.tasks_views.LIST_LIMIT", 2)
    make("all", 4)
    run_tasks("push", "all")
    for name in ("set-a", "set-b", "set-c"):
        run_tasksets("add", name, "t00")

    tasks_table = run_tasks("list").stdout
    assert "Showing first 2." in tasks_table
    assert "research/t01" in tasks_table
    assert "research/t02" not in tasks_table

    tasks_explicit = run_tasks("list", "--limit", "3").stdout
    assert "Showing first" not in tasks_explicit
    assert "research/t02" in tasks_explicit

    assert len(run_tasks("list", "--ids").stdout.split()) == 4
    assert len(tasks_json("list")["items"]) == 4

    sets_table = run_tasksets("list").stdout
    assert "Showing first 2." in sets_table
    assert "set-b" in sets_table
    assert "set-c" not in sets_table
    assert len(run_tasksets("list", "--ids").stdout.split()) == 3
    assert len(tasksets_json("list")["items"]) == 3


def test_show_tasks_and_tasksets(hub):
    make("all", 2)
    run_tasks("push", "all", "--taskset", "my-set")
    assert tasks_json("show", "t00")["task"]["version"]["version"] == 1
    assert "Content hash" in run_tasks("show", "research/t00@1").stdout
    shown = tasksets_json("show", "my-set")
    assert [m["task"]["name"] for m in shown["members"]] == ["t00", "t01"]
    assert "research/t01" in run_tasksets("show", "my-set").stdout
    run_tasksets("release", "my-set")
    Path("all/t00/instruction.md").write_text("new")
    run_tasks("push", "all/t00")
    run_tasksets("remove", "my-set", "t01")
    sealed = tasksets_json("show", "my-set@1")
    assert sealed["release"]["member_count"] == 2
    assert [(t["name"], t["version"]) for t in sealed["tasks"]] == [("t00", 1), ("t01", 1)]
    assert "research/t01" in run_tasksets("show", "my-set@1").stdout
    run_tasksets("release", "my-set")
    assert tasksets_json("show", "my-set@latest")["release"]["release"] == 2
    run_tasksets("show", "my-set@3", ok=False)
    run_tasks("show", "t00@3", ok=False)


def test_show_shortens_tables_and_not_json(hub):
    make("all", 25)
    run_tasks("push", "all", "--taskset", "my-set", "--yes")
    run_tasksets("release", "my-set")
    for name in ("my-set", "my-set@1"):
        assert "5 more" in run_tasksets("show", name).stdout
        assert "5 more" not in run_tasksets("show", name, "--members").stdout
    assert len(tasksets_json("show", "my-set")["members"]) == 25
    assert len(tasksets_json("show", "my-set@1")["tasks"]) == 25


def test_show_says_when_older_releases_are_left_out(hub):
    make("all", 12)
    run_tasks("push", "all/t00", "--taskset", "my-set")
    run_tasksets("release", "my-set")
    for number in range(1, 10):
        run_tasks("push", f"all/t{number:02}", "--taskset", "my-set")
        run_tasksets("release", "my-set")
    assert "older" not in run_tasksets("show", "my-set").stdout
    for number in (10, 11):
        run_tasks("push", f"all/t{number:02}", "--taskset", "my-set")
        run_tasksets("release", "my-set")
    assert "2 older. Use --output json for all." in run_tasksets("show", "my-set").stdout
    assert len(tasksets_json("show", "my-set")["releases"]) == 12


def test_a_name_that_is_not_there_explains_owners(hub):
    result = run_tasks("show", "org/task", ok=False)
    assert "write research/org/task" in result.output
    assert "write" not in run_tasks("show", "nothing", ok=False).output
    ts_result = run_tasksets("show", "org/set", ok=False)
    assert "no taskset 'org/set'" in ts_result.output
    # A taskset's name can't hold `/`, so yours would be the part after it.
    assert "write research/set." in ts_result.output
    assert "research/org/set" not in ts_result.output


def test_not_found_is_said_even_when_your_team_is_unknown(hub, monkeypatch):
    monkeypatch.setenv("PRIME_TEAM_ID", "team-2")
    result = run_tasks("show", "org/task", ok=False)
    assert "no task 'org/task'" in result.output
    assert "isn't one of yours" not in result.output


def test_pull_a_task(hub):
    make("hello")
    run_tasks("push", "hello", "--name", "org/hello")
    run_tasks("pull", "research/org/hello", "out")
    assert Path("out/instruction.md").read_text() == Path("hello/instruction.md").read_text()
    run_tasks("pull", "research/org/hello@1", "out")
    Path("out/instruction.md").write_text("mine")
    assert "left alone" in run_tasks("pull", "research/org/hello", "out", ok=False).output
    Path("hello").rename("original")
    run_tasks("pull", "research/org/hello")
    assert Path("hello/task.toml").is_file()


def test_pull_a_release(hub):
    make("all", 3)
    run_tasks("push", "all", "--taskset", "my-set")
    run_tasksets("release", "my-set", "--description", "first")
    Path("all/t00/instruction.md").write_text("new")
    run_tasks("push", "all")
    run_tasksets("release", "my-set")
    run_tasksets("pull", "my-set@1", "one")
    report = tasksets_json("pull", "my-set", "two", "--jobs", "4")
    assert report["statuses"] == {"downloaded": 3}
    assert Path("one/tasks/t00/instruction.md").read_text() != "new"
    assert Path("two/tasks/t00/instruction.md").read_text() == "new"
    assert "(3 already there)" in run_tasksets("pull", "my-set", "two").stdout


def test_pull_a_selection_from_stdin(hub):
    make("all", 3)
    run_tasks("push", "all")
    ids = run_tasks("list", "--ids").stdout
    run_tasks("pull", "-", "by-id", input=ids)
    assert sorted(p.name for p in Path("by-id").iterdir()) == ["t00", "t01", "t02"]
    listed = run_tasks("list", "--output", "json").stdout
    Path("all/t00/instruction.md").write_text("new")
    run_tasks("push", "all")
    run_tasks("pull", "-", "by-json", input=listed)
    assert Path("by-json/t00/instruction.md").read_text() != "new"
    run_tasks("pull", "-", "by-name", input="t01 research/t02@1\n")
    assert sorted(p.name for p in Path("by-name").iterdir()) == ["t01", "t02"]
    run_tasks("pull", "-", "nothing", input="")
    assert not Path("nothing").exists()
    run_tasks("pull", "-", input=ids, ok=False)
    assert "task_not_found" in json.dumps(
        json.loads(run_tasks("pull", "-", "x", "-o", "json", input="nope", ok=False).stdout)
    )


def test_members(hub):
    make("all", 3)
    run_tasks("push", "all")
    assert (
        "Added 2 tasks to research/my-set"
        in run_tasksets("add", "my-set", "t00", "research/t01").stdout
    )
    ids = run_tasks("list", "--ids").stdout
    assert tasksets_json("add", "my-set", "-", input=ids)["member_count"] == 3
    assert tasksets_json("remove", "my-set", "t00")["removed"] == 1
    assert tasksets_json("remove", "my-set", "--position", "2")["member_count"] == 1
    run_tasksets("remove", "my-set", ok=False)
    assert "not versions" in run_tasksets("add", "my-set", "t00@1", ok=False).output
    run_tasksets("add", "my-set", "nope", ok=False)
    run_tasks("push", "all/t00", "--owner", "alice", "--name", "other")
    run_tasksets("add", "my-set", "alice/other", "nope", ok=False)
    assert tasksets_json("show", "my-set")["taskset"]["member_count"] == 1
    run_tasksets("add", "new-set", "t00", "nope", ok=False)
    run_tasksets("add", "new-set", "-", input="t00 nope", ok=False)
    assert list(hub.tasksets) == ["research/my-set"]


def test_release_says_when_nothing_changed(hub):
    make("hello")
    run_tasks("push", "hello", "--taskset", "my-set")
    assert "Released research/my-set@1 with 1 task" in run_tasksets("release", "my-set").stdout
    assert "Nothing changed since research/my-set@1" in run_tasksets("release", "my-set").stdout
    assert tasksets_json("release", "my-set")["status"] == "unchanged"
    for at in ("my-set@1", "my-set@latest"):
        assert "without @" in run_tasksets("release", at, ok=False).output
        assert "without @" in run_tasksets("archive", at, ok=False).output
        run_tasks("push", "hello", "--taskset", at, ok=False)
        run_tasksets("add", at, "hello", ok=False)
        run_tasksets("edit", at, "--description", "x", ok=False)
    run_tasksets("add", "my-set", "hello@latest", ok=False)
    assert hub.tasksets["research/my-set"]["archived_at"] is None


def test_edit_tasks_and_tasksets(hub):
    make("all", 2)
    run_tasks("push", "all", "--taskset", "my-set")
    run_tasks("edit", "t00", "--name", "org/new", "--description", "d")
    assert hub.tasks["research/org/new"]["description"] == "d"
    run_tasks("edit", "research/org/new", "--description", "")
    assert hub.tasks["research/org/new"]["description"] is None
    run_tasksets("edit", "my-set", "--description", "a set")
    assert hub.tasksets["research/my-set"]["description"] == "a set"
    run_tasksets("edit", "my-set", "--description", "")
    assert hub.tasksets["research/my-set"]["description"] is None
    assert "no task 'research/nope'" in run_tasks("edit", "nope", "--name", "x", ok=False).output
    assert (
        "no taskset 'research/nope'"
        in run_tasksets("edit", "nope", "--description", "x", ok=False).output
    )
    run_tasks("edit", "t01", ok=False)
    run_tasksets("edit", "my-set", ok=False)
    run_tasks("edit", "t01", "research/org/new", "--description", "d", ok=False)
    run_tasks("edit", "t01@1", "--label", "x", ok=False)


def test_labels_on_many(hub):
    make("all", 3)
    run_tasks("push", "all")
    ids = run_tasks("list", "--ids").stdout
    dry = tasks_json("edit", "-", "--label", "x", "--dry-run", input=ids)["labels"]
    assert (dry["updated"], len(dry["changes"])) == (3, 3)
    assert hub.tasks["research/t00"]["labels"] == []
    run_tasks("push", "all/t00", "--owner", "alice", "--name", "other")
    run_tasks("edit", "t00", "alice/other", "alice/nope", "--label", "z", ok=False)
    assert hub.tasks["research/t00"]["labels"] == []
    run_tasks("edit", "t00", "alice/other", "--label", "z")
    run_tasks("edit", "t00", "alice/other", "--remove-label", "z")
    del hub.tasks["alice/other"]
    run_tasks("edit", "-", "--label", "x", input=ids)
    run_tasks("edit", "t00", "t01", "--remove-label", "x", "--label", "y")
    assert [task["labels"] for task in hub.tasks.values()] == [["y"], ["y"], ["x"]]


def test_versions_on_stdin_are_refused_where_they_mean_nothing(hub):
    make("all", 2)
    run_tasks("push", "all", "--taskset", "my-set")
    listed = run_tasks("list", "--output", "json").stdout
    for text in ("t00@1", "research/t00@latest"):
        assert (
            "leave out the @" in run_tasks("edit", "-", "--label", "x", input=text, ok=False).output
        )
        assert (
            "leave out the @" in run_tasksets("remove", "my-set", "-", input=text, ok=False).output
        )
        run_tasksets("add", "new-set", "-", input=text, ok=False)
    assert list(hub.tasksets) == ["research/my-set"]
    assert len(hub.tasksets["research/my-set"]["members"]) == 2
    run_tasks("edit", "-", "--label", "x", input=listed)
    assert all(task["labels"] == ["x"] for task in hub.tasks.values())


def test_a_failed_task_does_not_cost_the_others_their_labels(hub):
    make("all", 3)
    run_tasks("push", "all")
    Path("all/t01/instruction.md").unlink()
    run_tasks("push", "all", "--label", "x", ok=False)
    assert [task["labels"] for task in hub.tasks.values()] == [["x"], [], ["x"]]


def test_rename_and_label_in_one_edit(hub):
    make("hello")
    run_tasks("push", "hello")
    run_tasks("edit", "hello", "--name", "renamed", "--label", "x")
    assert hub.tasks["research/renamed"]["labels"] == ["x"]
    hub.intercept = lambda request: (
        fake_hub.error(409, "name_taken")
        if request.method == "PATCH" and request.url.path.endswith("/renamed")
        else None
    )
    run_tasks("edit", "renamed", "--name", "taken", "--label", "y", ok=False)
    assert hub.tasks["research/renamed"]["labels"] == ["x"]


def test_the_json_of_a_combined_edit_has_the_labels_it_set(hub):
    make("hello")
    run_tasks("push", "hello", "--label", "old")
    edit = ["--description", "Updated", "--label", "ci", "--remove-label", "old"]
    # Nothing is read once the task is changed, so nothing can fail after it.
    hub.intercept = lambda request: (
        fake_hub.error(500, "internal_error")
        if request.method == "GET" and "/hub/" in request.url.path
        else None
    )

    edited = tasks_json("edit", "hello", "--name", "renamed", *edit)

    assert (edited["task"]["name"], edited["task"]["description"]) == ("renamed", "Updated")
    assert edited["task"]["labels"] == edited["labels"]["changes"][0]["after"] == ["ci"]


def test_a_combined_edit_whose_label_answer_was_lost_still_has_the_labels(hub):
    make("hello")
    run_tasks("push", "hello", "--label", "old")
    lost = []

    def intercept(request):
        if request.method != "PATCH" or lost or "/hub/" not in request.url.path:
            return None
        body = json.loads(request.content)
        if body.get("dry_run") is not False:
            return None
        lost.append(hub._labels("research", body))
        raise httpx.ReadTimeout("gone")

    hub.intercept = intercept
    edited = tasks_json("edit", "hello", "--description", "d", "--label", "ci")
    assert lost and edited["task"]["labels"] == ["ci", "old"]


def test_archive_and_restore(hub):
    make("all", 2)
    run_tasks("push", "all", "--taskset", "my-set")
    task_result = run_tasks("archive", "t00")
    assert "Archived the task research/t00" in task_result.stdout
    ts_result = run_tasksets("archive", "my-set")
    assert "Archived the taskset research/my-set" in ts_result.stdout
    assert run_tasks("list", "--ids").stdout == "research/t01\n"
    assert run_tasks("list", "--archived", "--ids").stdout == "research/t00\n"
    assert run_tasksets("list", "--ids").stdout == ""
    assert run_tasksets("list", "--archived", "--ids").stdout == "research/my-set\n"
    assert tasks_json("restore", "t00")["items"] == [
        {"owner": "research", "name": "t00", "archived": False}
    ]
    assert tasksets_json("restore", "my-set")["items"] == [
        {"owner": "research", "name": "my-set", "archived": False}
    ]


def annotate_eval(name, passes, *more, model="m", attempts=8):
    measured = ("--model", model, "--harness", "h", "--passes", passes, "--attempts", attempts)
    return run_tasks("annotate", name, *measured, *more)


def test_annotate_records_on_the_latest_version_or_the_one_named(hub):
    make("hello")
    run_tasks("push", "hello")
    Path("hello/instruction.md").write_text("new")
    run_tasks("push", "hello")

    said = annotate_eval("hello", 3).stdout
    assert "Recorded on research/hello@2: m with h passed 3 of 8" in said
    args = ("annotate", "hello@1", "--check", "audit", "--failed", "--note", "leaks")
    assert "Recorded on research/hello@1: audit failed" in run_tasks(*args).stdout

    evals = tasks_json("show", "hello")["results"]
    assert [(r["kind"], r["version"], r["passes"], r["attempts"]) for r in evals] == [
        ("eval", 2, 3, 8)
    ]
    checks = tasks_json("show", "hello@1")["results"]
    assert [(r["check"], r["passed"], r["note"]) for r in checks] == [("audit", False, "leaks")]


def test_annotate_zero_passes_is_a_result(hub):
    make("hello")
    run_tasks("push", "hello")
    assert "passed 0 of 8" in annotate_eval("hello", 0).stdout
    assert run_tasks("list", "--max-passes", "0", "--ids").stdout == "research/hello\n"


def test_annotate_again_with_a_retry_key_records_once(hub):
    make("hello")
    run_tasks("push", "hello")
    args = ("annotate", "hello", "--check", "audit", "--retry-key", "k1")
    assert tasks_json(*args, "--passed")["status"] == "created"
    assert "Already recorded on" in run_tasks(*args, "--passed").stdout
    assert "retry_key_reused" in run_tasks(*args, "--failed", ok=False).output
    # An empty one, as from an unset variable, is refused rather than left out.
    empty = ("annotate", "hello", "--check", "audit", "--passed", "--retry-key", "")
    assert "invalid_request" in run_tasks(*empty, ok=False).output
    assert len(hub.results) == 1
    # Without a key of your own, each run is another result.
    for _ in range(2):
        run_tasks("annotate", "hello", "--check", "audit", "--passed")
    assert len(hub.results) == 3


@pytest.mark.parametrize(
    "options, said",
    [
        ((), "Give one result"),
        (("--model", "m", "--check", "audit"), "Give one result"),
        (("--passes", "3", "--note", "x"), "Give one result"),
        (("--model", "m", "--passes", "3", "--attempts", "8"), "needs all of"),
        (
            ("--model", "m", "--harness", "h", "--passes", "9", "--attempts", "8"),
            "can't be more than",
        ),
        (("--check", "audit"), "--passed or --failed"),
        (("--passed",), "needs --check"),
    ],
)
def test_annotate_takes_one_whole_result(hub, options, said):
    make("hello")
    run_tasks("push", "hello")
    assert said in run_tasks("annotate", "hello", *options, ok=False).output
    assert hub.results == []


def test_annotate_a_task_or_version_that_is_not_there(hub):
    make("hello")
    run_tasks("push", "hello")
    result = ("--check", "audit", "--passed")
    assert "There is no task" in run_tasks("annotate", "nope", *result, ok=False).output
    missing = run_tasks("annotate", "hello@9", *result, ok=False).output
    assert "task_version_not_found" in missing
    assert hub.results == []


def test_show_has_the_results_that_count_and_the_history_on_request(hub, monkeypatch):
    make("hello")
    run_tasks("push", "hello")
    empty = run_tasks("show", "hello").stdout
    assert "Evals of" not in empty and "Checks of" not in empty
    annotate_eval("hello", 3)
    annotate_eval("hello", 5)
    run_tasks("annotate", "hello", "--check", "audit", "--passed")

    shown = run_tasks("show", "hello").stdout
    assert "Evals of version 1" in shown and "5 of 8" in shown and "3 of 8" not in shown
    assert "Checks of version 1" in shown and "passed" in shown
    assert "3 of 8" in run_tasks("show", "hello", "--history").stdout
    assert len(tasks_json("show", "hello", "--history")["results"]) == 3

    monkeypatch.setattr("prime_cli.commands.tasks_views.RESULTS_SHOWN", 1)
    shortened = run_tasks("show", "hello").stdout
    assert "newest 1 results" in shortened and "5 of 8" not in shortened
    assert len(tasks_json("show", "hello")["results"]) == 2


def test_list_by_results(hub):
    make("all", 4)
    run_tasks("push", "all")
    for name, passes in (("t00", 0), ("t01", 3), ("t02", 8)):
        annotate_eval(name, passes)
    run_tasks("annotate", "t01", "--check", "audit", "--passed")
    run_tasks("annotate", "t02", "--check", "audit", "--failed")

    def found(*filters):
        names = run_tasks("list", "--ids", *filters).stdout.split()
        return [name.rpartition("/")[2] for name in names]

    some = ("--model", "m", "--harness", "h", "--attempts", "8")
    assert found(*some) == ["t00", "t01", "t02"]
    assert found(*some, "--min-passes", "1", "--max-passes", "7") == ["t01"]
    assert found("--min-passes", "0") == ["t00", "t01", "t02"]
    assert found("--model", "other") == []
    assert found("--check", "audit") == ["t01", "t02"]
    assert found("--check", "audit", "--passed") == ["t01"]
    assert found("--check", "audit", "--failed") == ["t02"]
    assert found("--author", "alice") == ["t00", "t01", "t02"]
    assert found("--author", "bob") == []
    assert "research/t01" in run_tasks("list", "--check", "audit", "--passed").stdout
    # A newer result of the same author is the one that counts.
    run_tasks("annotate", "t01", "--check", "audit", "--failed")
    assert found("--check", "audit", "--passed") == []
    assert "are for a --check" in run_tasks("list", "--failed", ok=False).output
    backwards = ("--min-passes", "5", "--max-passes", "2")
    assert "can't be more than" in run_tasks("list", *backwards, ok=False).output


def test_errors_are_one_line_with_the_code(hub):
    hub.intercept = lambda request: (
        fake_hub.error(401, "unauthenticated", "Bad key") if "/hub/" in request.url.path else None
    )
    result = run_tasks("list", ok=False)
    assert "Bad key (unauthenticated)" in result.output and "prime login" in result.output


def test_no_key_is_said_plainly(hub, monkeypatch):
    monkeypatch.delenv("PRIME_API_KEY")
    assert "prime login" in run_tasks("list", "--all", ok=False).output


def test_plain_output(hub):
    make("hello")
    run_tasks("push", "hello")
    plain = runner.invoke(app, ["tasks", "list", "--plain"]).stdout
    assert "research/hello" in plain and "┃" not in plain

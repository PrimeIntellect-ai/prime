import importlib.util
import json
from pathlib import Path

import httpx
import pytest
from prime_cli.commands.hub import app as hub_app
from prime_cli.commands.hub import taskset_app as hub_taskset_app
from prime_cli.core.client import APIClient
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()

_FAKE = Path(__file__).resolve().parents[2] / "prime-hub" / "tests" / "fake_hub.py"
_spec = importlib.util.spec_from_file_location("prime_hub_fake_hub", _FAKE)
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

    from prime_hub import HubClient

    monkeypatch.setattr(
        "prime_cli.commands.hub.HubClient",
        lambda **options: HubClient(**options, transport=fake.transport),
    )
    original = APIClient.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.client = httpx.Client(transport=fake.transport, headers=self.client.headers)

    monkeypatch.setattr(APIClient, "__init__", init)
    return fake


def run(*args, input=None, ok=True):
    result = runner.invoke(app, ["hub", *map(str, args)], input=input)
    assert (result.exit_code == 0) is ok, result.output
    return result


def data(*args, **kwargs):
    return json.loads(run(*args, "--output", "json", **kwargs).stdout)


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


def test_push_a_task(hub):
    make("deep/hello")
    assert "Uploaded research/hello@1" in run("push", "deep/hello").stdout


def test_top_level_verbs_are_for_anything_on_the_hub(hub):
    top = {c.name for c in hub_app.registered_commands}
    assert top == {"push", "list", "show", "pull", "edit", "archive", "restore"}
    of_tasksets = {c.name for c in hub_taskset_app.registered_commands}
    assert of_tasksets == {"add", "remove", "release"}


def test_push_again_finds_the_same_version(hub):
    make("hello")
    run("push", "hello")
    assert "Already on the Hub: research/hello@1" in run("push", "hello").stdout
    Path("hello/instruction.md").write_text("new")
    report = data("push", "hello", "--name", "org/other", "--owner", "alice")
    assert report["items"][0]["status"] == "created"
    assert "alice/org/other" in hub.tasks


def test_without_a_team_it_is_your_own_name(hub, monkeypatch):
    monkeypatch.delenv("PRIME_TEAM_ID")
    make("hello")
    run("push", "hello")
    assert list(hub.tasks) == ["alice/hello"]


def test_a_team_that_is_not_yours(hub, monkeypatch):
    monkeypatch.setenv("PRIME_TEAM_ID", "team-2")
    make("hello")
    assert "isn't one of yours" in run("push", "hello", ok=False).output
    assert hub.tasks == {}


def test_an_owner_without_a_name_is_told_where_to_choose_one(hub, monkeypatch):
    monkeypatch.setenv("PRIME_FRONTEND_URL", "https://app.test")
    make("hello")
    hub.team_slug = None
    result = run("push", "hello", ok=False)
    assert "has no handle yet" in result.output
    assert "https://app.test/dashboard/team-profile" in result.output
    monkeypatch.delenv("PRIME_TEAM_ID")
    hub.username = None
    assert "https://app.test/dashboard/profile" in run("push", "hello", ok=False).output
    assert hub.tasks == {}


def test_push_many_into_a_taskset(hub):
    make("all", 12)
    report = data("push", "all", "--taskset", "my-set", "--label", "x", "--yes")
    assert (report["total"], report["failed"]) == (12, 0)
    assert report["taskset"] == {
        "owner": "research",
        "name": "my-set",
        "added": 12,
        "member_count": 12,
    }
    assert all(task["labels"] == ["x"] for task in hub.tasks.values())
    # Tasks that were there already get the label and the membership too.
    run("push", "all", "--taskset", "other", "--label", "y", "--yes")
    assert all(task["labels"] == ["x", "y"] for task in hub.tasks.values())
    assert len(hub.tasksets["research/other"]["members"]) == 12


def test_ten_tasks_are_asked_about(hub):
    make("all", 10)
    assert "--yes" in run("push", "all", ok=False).output
    assert hub.tasks == {}
    make("few", 9)
    run("push", "few")


def test_one_failure_fails_the_push_but_not_the_others(hub):
    make("all", 3)
    Path("all/t01/instruction.md").unlink()
    result = run("push", "all", "--taskset", "my-set", ok=False)
    assert "1 of 3 tasks failed" in result.output and "instruction.md" in result.output
    assert len(hub.tasks) == 2
    assert hub.tasksets == {}
    report = json.loads(run("push", "all", "--output", "json", ok=False).stdout)
    assert report["statuses"] == {"exists": 2, "failed": 1}


@pytest.mark.parametrize("has_task", [True, False])
def test_a_package_is_not_taken_for_tasks(hub, has_task):
    make("thing/inner" if not has_task else "thing")
    Path("thing/pyproject.toml").write_text("[project]\n")
    result = run("push", "thing", ok=False)
    assert "prime env push" in result.output and "--kind task" in result.output
    run("push", "thing", "--kind", "task")
    assert len(hub.tasks) == 1


def test_push_refuses_before_uploading(hub):
    make("hello")
    run("push", "hello", "--taskset", "Bad_Name", ok=False)
    run("push", "hello", "--taskset", "my-set@2", ok=False)
    run("push", "hello", "--name", "taken")
    assert "is a task" in run("push", "hello", "--taskset", "taken", ok=False).output
    assert list(hub.tasks) == ["research/taken"]
    assert "isn't a folder" in run("push", "nowhere", ok=False).output
    Path("empty").mkdir()
    assert "--max-depth" in run("push", "empty", ok=False).output
    run("push", "hello", "--taskset", "my-set")
    run("archive", "my-set")
    Path("hello/instruction.md").write_text("new")
    assert "is archived" in run("push", "hello", "--taskset", "my-set", ok=False).output
    assert len(hub.tasks["research/hello"]["versions"]) == 1


def test_list(hub):
    make("all", 3)
    run("push", "all", "--label", "x")
    run("push", "all/t00", "--owner", "alice", "--name", "mine")
    run("taskset", "add", "my-set", "t00", "t01")
    assert run("list", "--kind", "task", "--ids").stdout.split() == [
        "research/t00",
        "research/t01",
        "research/t02",
    ]
    assert len(run("list", "--kind", "task", "--ids", "--all").stdout.split()) == 4
    assert run("list", "--kind", "task", "--owner", "alice", "--ids").stdout == "alice/mine\n"
    assert run("list", "--kind", "task", "--label", "nope", "--ids").stdout == ""
    assert "research/t00" in run("list", "--kind", "task").stdout
    assert data("list", "--kind", "taskset")["items"][0]["member_count"] == 2
    assert "my-set" in run("list", "--kind", "taskset").stdout
    run("list", "--kind", "dataset", ok=False)
    run("list", ok=False)


def test_show_finds_out_what_a_name_is(hub):
    make("all", 2)
    run("push", "all", "--taskset", "my-set")
    assert data("show", "t00")["task"]["version"]["version"] == 1
    assert "Content hash" in run("show", "research/t00@1").stdout
    shown = data("show", "my-set")
    assert [m["task"]["name"] for m in shown["members"]] == ["t00", "t01"]
    assert "research/t01" in run("show", "my-set").stdout
    run("taskset", "release", "my-set")
    Path("all/t00/instruction.md").write_text("new")
    run("push", "all/t00")
    run("taskset", "remove", "my-set", "t01")
    sealed = data("show", "my-set@1")
    assert (sealed["kind"], sealed["release"]["member_count"]) == ("release", 2)
    assert [(t["name"], t["version"]) for t in sealed["tasks"]] == [("t00", 1), ("t01", 1)]
    assert "research/t01" in run("show", "my-set@1").stdout
    run("taskset", "release", "my-set")
    assert data("show", "my-set@latest")["release"]["release"] == 2
    run("show", "my-set@3", ok=False)
    run("show", "t00@3", ok=False)


def test_show_shortens_tables_and_not_json(hub):
    make("all", 25)
    run("push", "all", "--taskset", "my-set", "--yes")
    run("taskset", "release", "my-set")
    for name in ("my-set", "my-set@1"):
        assert "5 more" in run("show", name).stdout
        assert "5 more" not in run("show", name, "--members").stdout
    assert len(data("show", "my-set")["members"]) == 25
    assert len(data("show", "my-set@1")["tasks"]) == 25


def test_a_name_that_is_not_there_explains_owners(hub):
    result = run("show", "org/task", ok=False)
    assert "write research/org/task" in result.output
    assert "write" not in run("show", "nothing", ok=False).output


def test_not_found_is_said_even_when_your_team_is_unknown(hub, monkeypatch):
    monkeypatch.setenv("PRIME_TEAM_ID", "team-2")
    result = run("show", "org/task", ok=False)
    assert "no task or taskset 'org/task'" in result.output
    assert "isn't one of yours" not in result.output


def test_pull_a_task(hub):
    make("hello")
    run("push", "hello", "--name", "org/hello")
    run("pull", "research/org/hello", "out")
    assert Path("out/instruction.md").read_text() == Path("hello/instruction.md").read_text()
    run("pull", "research/org/hello@1", "out")
    Path("out/instruction.md").write_text("mine")
    assert "left alone" in run("pull", "research/org/hello", "out", ok=False).output
    Path("hello").rename("original")
    run("pull", "research/org/hello")
    assert Path("hello/task.toml").is_file()


def test_pull_a_release(hub):
    make("all", 3)
    run("push", "all", "--taskset", "my-set")
    run("taskset", "release", "my-set", "--description", "first")
    Path("all/t00/instruction.md").write_text("new")
    run("push", "all")
    run("taskset", "release", "my-set")
    run("pull", "my-set@1", "one")
    report = data("pull", "my-set", "two", "--jobs", "4")
    assert report["statuses"] == {"downloaded": 3}
    assert Path("one/tasks/t00/instruction.md").read_text() != "new"
    assert Path("two/tasks/t00/instruction.md").read_text() == "new"
    assert "(3 already there)" in run("pull", "my-set", "two").stdout


def test_pull_a_selection_from_stdin(hub):
    make("all", 3)
    run("push", "all")
    ids = run("list", "--kind", "task", "--ids").stdout
    run("pull", "-", "by-id", input=ids)
    assert sorted(p.name for p in Path("by-id").iterdir()) == ["t00", "t01", "t02"]
    listed = run("list", "--kind", "task", "--output", "json").stdout
    Path("all/t00/instruction.md").write_text("new")
    run("push", "all")
    run("pull", "-", "by-json", input=listed)
    assert Path("by-json/t00/instruction.md").read_text() != "new"
    run("pull", "-", "by-name", input="t01 research/t02@1\n")
    assert sorted(p.name for p in Path("by-name").iterdir()) == ["t01", "t02"]
    run("pull", "-", "nothing", input="")
    assert not Path("nothing").exists()
    run("pull", "-", input=ids, ok=False)
    assert "task_not_found" in json.dumps(
        json.loads(run("pull", "-", "x", "-o", "json", input="nope", ok=False).stdout)
    )


def test_members(hub):
    make("all", 3)
    run("push", "all")
    assert (
        "Added 2 tasks to research/my-set"
        in run("taskset", "add", "my-set", "t00", "research/t01").stdout
    )
    ids = run("list", "--kind", "task", "--ids").stdout
    assert data("taskset", "add", "my-set", "-", input=ids)["member_count"] == 3
    assert data("taskset", "remove", "my-set", "t00")["removed"] == 1
    assert data("taskset", "remove", "my-set", "--position", "2")["member_count"] == 1
    run("taskset", "remove", "my-set", ok=False)
    assert "not versions" in run("taskset", "add", "my-set", "t00@1", ok=False).output
    run("taskset", "add", "my-set", "nope", ok=False)
    run("push", "all/t00", "--owner", "alice", "--name", "other")
    run("taskset", "add", "my-set", "alice/other", "nope", ok=False)
    assert data("show", "my-set")["taskset"]["member_count"] == 1
    run("taskset", "add", "new-set", "t00", "nope", ok=False)
    run("taskset", "add", "new-set", "-", input="t00 nope", ok=False)
    assert list(hub.tasksets) == ["research/my-set"]


def test_release_says_when_nothing_changed(hub):
    make("hello")
    run("push", "hello", "--taskset", "my-set")
    assert "Released research/my-set@1 with 1 task" in run("taskset", "release", "my-set").stdout
    assert "Nothing changed since research/my-set@1" in run("taskset", "release", "my-set").stdout
    assert data("taskset", "release", "my-set")["status"] == "unchanged"
    for at in ("my-set@1", "my-set@latest"):
        assert "without @" in run("taskset", "release", at, ok=False).output
        assert "without @" in run("archive", at, ok=False).output
        run("push", "hello", "--taskset", at, ok=False)
        run("taskset", "add", at, "hello", ok=False)
        run("edit", at, "--description", "x", ok=False)
    run("taskset", "add", "my-set", "hello@latest", ok=False)
    assert hub.tasksets["research/my-set"]["archived_at"] is None


def test_edit(hub):
    make("all", 2)
    run("push", "all", "--taskset", "my-set")
    run("edit", "t00", "--name", "org/new", "--description", "d")
    assert hub.tasks["research/org/new"]["description"] == "d"
    run("edit", "research/org/new", "--description", "")
    assert hub.tasks["research/org/new"]["description"] is None
    run("edit", "my-set", "--description", "a set")
    assert hub.tasksets["research/my-set"]["description"] == "a set"
    assert "can't be renamed" in run("edit", "my-set", "--name", "x", ok=False).output
    assert "no task or taskset" in run("edit", "nope", "--name", "x", ok=False).output
    run("edit", "t01", ok=False)
    run("edit", "t01", "research/org/new", "--description", "d", ok=False)
    run("edit", "t01@1", "--label", "x", ok=False)


def test_labels_on_many(hub):
    make("all", 3)
    run("push", "all")
    ids = run("list", "--kind", "task", "--ids").stdout
    dry = data("edit", "-", "--label", "x", "--dry-run", input=ids)["labels"]
    assert (dry["updated"], len(dry["changes"])) == (3, 3)
    assert hub.tasks["research/t00"]["labels"] == []
    run("push", "all/t00", "--owner", "alice", "--name", "other")
    run("edit", "t00", "alice/other", "alice/nope", "--label", "z", ok=False)
    assert hub.tasks["research/t00"]["labels"] == []
    run("edit", "t00", "alice/other", "--label", "z")
    run("edit", "t00", "alice/other", "--remove-label", "z")
    del hub.tasks["alice/other"]
    run("edit", "-", "--label", "x", input=ids)
    run("edit", "t00", "t01", "--remove-label", "x", "--label", "y")
    assert [task["labels"] for task in hub.tasks.values()] == [["y"], ["y"], ["x"]]


def test_versions_on_stdin_are_refused_where_they_mean_nothing(hub):
    make("all", 2)
    run("push", "all", "--taskset", "my-set")
    listed = run("list", "--kind", "task", "--output", "json").stdout
    for text in ("t00@1", "research/t00@latest"):
        for command in (["edit", "-", "--label", "x"], ["taskset", "remove", "my-set", "-"]):
            assert "leave out the @" in run(*command, input=text, ok=False).output
        run("taskset", "add", "new-set", "-", input=text, ok=False)
    assert list(hub.tasksets) == ["research/my-set"]
    assert len(hub.tasksets["research/my-set"]["members"]) == 2
    run("edit", "-", "--label", "x", input=listed)
    assert all(task["labels"] == ["x"] for task in hub.tasks.values())


def test_a_failed_task_does_not_cost_the_others_their_labels(hub):
    make("all", 3)
    run("push", "all")
    Path("all/t01/instruction.md").unlink()
    run("push", "all", "--label", "x", ok=False)
    assert [task["labels"] for task in hub.tasks.values()] == [["x"], [], ["x"]]


def test_rename_and_label_in_one_edit(hub):
    make("hello")
    run("push", "hello")
    run("edit", "hello", "--name", "renamed", "--label", "x")
    assert hub.tasks["research/renamed"]["labels"] == ["x"]
    hub.intercept = lambda request: (
        fake_hub.error(409, "name_taken")
        if request.method == "PATCH" and request.url.path.endswith("/renamed")
        else None
    )
    run("edit", "renamed", "--name", "taken", "--label", "y", ok=False)
    assert hub.tasks["research/renamed"]["labels"] == ["x"]


def test_archive_and_restore(hub):
    make("all", 2)
    run("push", "all", "--taskset", "my-set")
    result = run("archive", "t00", "my-set")
    assert "Archived the task research/t00" in result.stdout
    assert "Archived the taskset research/my-set" in result.stdout
    assert run("list", "--kind", "task", "--ids").stdout == "research/t01\n"
    assert run("list", "--kind", "task", "--archived", "--ids").stdout == "research/t00\n"
    assert data("restore", "t00", "my-set")["items"][1] == {
        "kind": "taskset",
        "owner": "research",
        "name": "my-set",
        "archived": False,
    }


def test_errors_are_one_line_with_the_code(hub):
    hub.intercept = lambda request: (
        fake_hub.error(401, "unauthenticated", "Bad key") if "/hub/" in request.url.path else None
    )
    result = run("list", "--kind", "task", ok=False)
    assert "Bad key (unauthenticated)" in result.output and "prime login" in result.output


def test_no_key_is_said_plainly(hub, monkeypatch):
    monkeypatch.delenv("PRIME_API_KEY")
    assert "prime login" in run("list", "--kind", "task", "--all", ok=False).output


def test_plain_output(hub):
    make("hello")
    run("push", "hello")
    plain = runner.invoke(app, ["hub", "list", "--kind", "task", "--plain"]).stdout
    assert "research/hello" in plain and "┃" not in plain

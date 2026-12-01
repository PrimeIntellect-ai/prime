import importlib.util
import json
from pathlib import Path
from unittest.mock import create_autospec

import httpx
import pytest
from prime_cli.commands import env as env_commands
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
    fake.intercept = lambda request: (
        fake_hub.error(404, "package_not_found") if "/hub/packages" in request.url.path else None
    )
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
    from prime_hub.http import HubHTTP

    monkeypatch.setattr(
        "prime_cli.commands.hub.HubClient",
        lambda **options: HubClient(**options, transport=fake.transport),
    )
    monkeypatch.setattr(
        "prime_cli.commands.hub.HubHTTP",
        lambda **options: HubHTTP(**options, transport=fake.transport),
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


def make_package(folder, name="my-pkg"):
    Path(folder).mkdir(parents=True, exist_ok=True)
    Path(folder, "pyproject.toml").write_text(f'[project]\nname = "{name}"\n')


@pytest.fixture
def env(monkeypatch):
    calls = {}
    for name in ("push", "pull"):
        real = getattr(env_commands, name)
        calls[name] = create_autospec(real)
        monkeypatch.setattr(env_commands, name, calls[name])
    return calls


@pytest.fixture
def packages(hub):
    """Two packages of research's and one of alice's. The first has two releases."""
    rows = {}
    for owner, name in (("research", "my-pkg"), ("research", "other_pkg"), ("alice", "hers")):
        release = {
            "id": f"{name}-2",
            "version": "0.2.0",
            "display_version": "0.2.0",
            "content_hash": "b" * 64,
            "framework": "v1",
            "components": [{"kind": "harness", "name": "H", "source": "declared"}],
            "yanked": False,
            "created_at": "2026-11-30T17:01:30.518000",
        }
        rows[f"{owner}/{name}"] = {
            "id": name,
            "owner": {"slug": owner, "name": owner.title(), "kind": "team"},
            "name": name,
            "description": f"About {name}",
            "license": "MIT",
            "tags": ["t"],
            "visibility": "private",
            "framework": "v1",
            "kinds": ["harness"],
            "bookmark_count": 3,
            "install_count": 7,
            "latest": release,
            "release_count": 2,
            "created_at": "2026-11-18T16:51:04.912000",
            "updated_at": "2026-11-30T17:01:37.780000",
            "releases": [
                release,
                {
                    **release,
                    "id": f"{name}-1",
                    "display_version": "0.1.0",
                    "components": [],
                    "yanked": True,
                },
            ],
        }

    def page(items, params):
        start, limit = int(params.get("cursor", 0)), int(params["limit"])
        more = str(start + limit) if start + limit < len(items) else None
        return httpx.Response(
            200, json={"items": items[start : start + limit], "next_cursor": more}
        )

    def answer(request):
        path = request.url.path.removeprefix("/api/v1/hub/packages")
        if path == request.url.path:
            return None
        params = request.url.params
        if not path:
            owner = params.get("owner")
            return page([r for r in rows.values() if owner in (None, r["owner"]["slug"])], params)
        owner, name, *rest = path.strip("/").split("/")
        row = rows.get(f"{owner}/{name.lower()}")
        if row is None:
            return fake_hub.error(404, "package_not_found")
        if not rest:
            return httpx.Response(200, json=row)
        if len(rest) == 1:
            return page(row["releases"], params)
        for release in row["releases"]:
            if rest[1] in ("latest", release["display_version"]):
                return httpx.Response(200, json=release)
        return fake_hub.error(404, "release_not_found", "No release matches")

    hub.intercept = answer
    return rows


def test_push_a_package(hub, env):
    make_package("pkg")
    run("push", "pkg", "--owner", "alice", "--visibility", "PRIVATE", "--auto-bump")
    env["push"].assert_called_once_with(
        env_id=None,
        path="pkg",
        name=None,
        owner="alice",
        team=None,
        visibility="PRIVATE",
        runtime=None,
        auto_bump=True,
        rc=False,
        post=False,
    )
    assert hub.tasks == {}


@pytest.mark.parametrize("inside", ["", "tasks/one"])
def test_a_folder_that_could_be_both_is_not_guessed(hub, env, inside):
    make_package("thing")
    make(f"thing/{inside}")
    result = run("push", "thing", ok=False)
    assert "--kind package" in result.output and "--kind task" in result.output
    assert hub.tasks == {} and not env["push"].called
    run("push", "thing", "--kind", "package")
    assert env["push"].call_count == 1 and hub.tasks == {}
    run("push", "thing", "--kind", "task")
    assert env["push"].call_count == 1 and len(hub.tasks) == 1


def test_a_pyproject_of_tool_settings_is_not_a_package(hub, env):
    make("all", 2)
    Path("all/pyproject.toml").write_text("[tool.ruff]\n")
    run("push", "all")
    assert len(hub.tasks) == 2 and not env["push"].called
    assert "isn't a package" in run("push", "all", "--kind", "package", ok=False).output


def test_push_refuses_the_other_kinds_options(hub, env):
    make_package("pkg")
    make("hello")
    for extra in (["--label", "x"], ["--taskset", "s"], ["--output", "json"]):
        assert f"{extra[0]}" in run("push", "pkg", *extra, ok=False).output
    assert "for packages only" in run("push", "hello", "--auto-bump", ok=False).output
    assert "no task.toml" in run("push", "pkg", "--kind", "task", ok=False).output
    run("push", "pkg", "--kind", "nope", ok=False)
    assert hub.tasks == {} and not env["push"].called


def test_list_packages(hub, packages):
    assert run("list", "--kind", "package", "--ids").stdout.split() == [
        "research/my-pkg",
        "research/other_pkg",
    ]
    assert len(data("list", "--kind", "package", "--all")["items"]) == 3
    assert len(data("list", "--kind", "package", "--limit", "1")["items"]) == 1
    item = data("list", "--kind", "package", "--owner", "alice")["items"][0]
    assert (item["owner"], item["name"], item["latest_version"]) == ("alice", "hers", "0.2.0")
    shown = run("list", "--kind", "package").stdout
    assert "research/my-pkg" in shown and "harness" in shown
    for extra in (["--sort", "name"], ["--archived"], ["--label", "x"]):
        run("list", "--kind", "package", *extra, ok=False)


def test_packages_are_listed_to_the_end(hub, packages, monkeypatch):
    monkeypatch.setattr("prime_cli.utils.hub_packages._PAGE", 1)
    assert len(data("list", "--kind", "package", "--all")["items"]) == 3
    assert hub.calls("GET", "/hub/packages") == 3


def test_show_a_package(hub, packages):
    shown = data("show", "my-pkg")
    assert (shown["kind"], shown["package"]["installs"]) == ("package", 7)
    assert [r["version"] for r in shown["releases"]] == ["0.2.0", "0.1.0"]
    text = run("show", "research/my-pkg").stdout
    assert "yanked" in text and "prime env install research/my-pkg" in text
    assert [r["version"] for r in data("show", "my-pkg@0.1.0")["releases"]] == ["0.1.0"]
    assert hub.calls("GET", "/hub/tasks") == 4
    assert [r["version"] for r in data("show", "my-pkg@latest")["releases"]] == ["0.2.0"]
    assert "0.1.0" not in run("show", "my-pkg@latest").stdout
    assert "No release matches" in run("show", "my-pkg@9.9", ok=False).output
    assert "are numbers" in run("show", "nope@v1", ok=False).output
    assert "no task, taskset or package" in run("show", "nope", ok=False).output
    assert "can't be a version" in run("show", "my-pkg@0/1", ok=False).output


@pytest.mark.parametrize("version", ["0", "20261130000000", "2026"])
def test_a_package_version_may_be_a_number_no_task_has(hub, packages, env, version):
    packages["research/my-pkg"]["releases"][1]["display_version"] = version
    assert data("show", f"my-pkg@{version}")["releases"][0]["version"] == version
    run("pull", f"my-pkg@{version}", "out")
    env["pull"].assert_called_once_with(env_id="research/my-pkg", target="out", version=version)


def test_a_task_is_not_looked_for_as_a_package(hub, packages):
    make("hello")
    run("push", "hello")
    run("show", "hello@1")
    assert hub.calls("GET", "/hub/packages") == 0


def test_pull_a_package(hub, packages, env):
    run("pull", "my-pkg")
    env["pull"].assert_called_with(env_id="research/my-pkg", target="my-pkg", version="latest")
    run("pull", "research/My-Pkg@0.1.0", "there")
    env["pull"].assert_called_with(env_id="research/my-pkg", target="there", version="0.1.0")
    env["pull"].side_effect = lambda **_: print("working")
    pulled = data("pull", "my-pkg", "out")
    assert pulled == {
        "kind": "package",
        "package": {"owner": "research", "name": "my-pkg", "version": "0.2.0"},
        "destination": "out",
    }
    calls = env["pull"].call_count
    Path("mine").mkdir()
    Path("mine/file").write_text("x")
    assert "already exists" in run("pull", "my-pkg", "mine", ok=False).output
    assert env["pull"].call_count == calls


def test_a_package_is_not_edited_or_archived(hub, packages):
    result = run("edit", "my-pkg", "--description", "x", ok=False)
    assert "/dashboard/environments/research/my-pkg" in result.output
    assert "packages can't be archived" in run("archive", "my-pkg", ok=False).output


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
    assert "no task, taskset or package 'org/task'" in result.output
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
    assert "no task, taskset or package" in run("edit", "nope", "--name", "x", ok=False).output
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

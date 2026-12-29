import json
from typing import Any, Dict, Optional

import pytest
from prime_cli.main import app
from prime_cli.utils import strip_ansi
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "COLUMNS": "200",
    "LINES": "50",
    "PRIME_DISABLE_VERSION_CHECK": "1",
    "PRIME_API_KEY": "test-key",
}
# A team ID, as the platform makes them (a cuid).
TEAM = "c" + "t" * 24
RUN = {
    "id": "run1",
    "pipeline_id": "p1",
    "version": "a" * 64,
    "package": "acme/triage@0.2.0",
    "status": "RUNNING",
    "error": None,
    "stopped": False,
    "outputs": [{"name": "report.md", "node": "report", "bytes": 3}],
    "state": {
        "jobs": {"terminal": 3, "held": 1},
        "stages": {"scout": {"terminal": 3}, "review": {"held": 1}},
        "waiting_on_people": [
            {"job": "batch", "stage": "review", "reason": "Keep these ideas?", "by": "review"}
        ],
        "failures": [],
    },
    "created_at": "2026-11-05T00:00:00",
}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    calls: Dict[str, Any] = {}

    def post(
        self: Any, endpoint: str, json: Optional[Dict[str, Any]] = None, timeout: Any = None
    ) -> Dict[str, Any]:
        calls["post"] = (endpoint, json)
        return RUN

    def get(self: Any, endpoint: str, params: Any = None, timeout: Any = None) -> Dict[str, Any]:
        calls["get"] = endpoint
        return RUN

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    monkeypatch.setattr("prime_cli.client.APIClient.get", get)
    return calls


def test_board_commands_pass_through_unknown_methods_and_json(api: Dict[str, Any]) -> None:
    path = "/pipelines/runs/run1/board"
    listed = runner.invoke(app, ["pipelines", "calls", "run1"], env=TEST_ENV)
    assert json.loads(listed.stdout) == RUN and api["get"] == path + "/calls"
    described = runner.invoke(app, ["pipelines", "describe", "run1", "futureMethod"], env=TEST_ENV)
    assert json.loads(described.stdout) == RUN
    assert api["post"] == (path + "/call", {"method": "describe", "args": ["futureMethod"]})
    args = ["012", None, True, {"nested": [1, "[red]café[/red]"]}]
    cmd = ["pipelines", "call", "run1", "futureMethod", "--args"]
    payload = json.dumps(args, ensure_ascii=False)
    for value in (payload, "-"):
        result = CliRunner(charset="cp1252").invoke(
            app, cmd + [value], input=payload.encode(), env=TEST_ENV
        )
        assert json.loads(result.stdout) == RUN
        assert api["post"] == (path + "/call", {"method": "futureMethod", "args": args})


def test_board_rejects_non_array_and_non_finite_arguments_locally(api: Dict[str, Any]) -> None:
    for args in ("{}", "[NaN]", "[1e999]", "bad"):
        result = runner.invoke(
            app, ["pipelines", "call", "run1", "jobs", "--args", args], env=TEST_ENV
        )
        assert result.exit_code == 1 and json.loads(result.stderr)["error"]
        assert not api


def test_run_submits_the_package_with_the_secrets_it_names(api: Dict[str, Any]) -> None:
    env = {**TEST_ENV, "GITHUB_TOKEN": "gh"}
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage@0.2.0", "--secret", "GITHUB_TOKEN"], env=env
    )
    assert result.exit_code == 0, result.output
    endpoint, body = api["post"]
    assert endpoint == "/pipelines/runs"
    assert body["package"] == "acme/triage@0.2.0"
    assert body["config"] == {} and body["capabilities"] == {}
    assert body["secrets"] == {"GITHUB_TOKEN": "gh"} and body["network"] == {"allow": []}
    assert body["pipeline_id"] is None and body["run_package"] is False
    assert body["name"] is None
    assert "Package: acme/triage@0.2.0" in result.output
    assert "prime pipelines get run1" in result.output


def test_run_names_the_pipeline_it_saves(api: Dict[str, Any]) -> None:
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--name", "nightly", "-t", TEAM], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    body = api["post"][1]
    assert (body["name"], body["team_id"], body["pipeline_id"]) == ("nightly", TEAM, None)
    assert "Pipeline: p1" in result.output


LAUNCH_TOML = """
[config]
items = 3
ask = true

[capabilities]
spend_limit = 20

[capabilities.publish.release]
name = "triage-tasks"
version = "0.1.0"

[capabilities.traces]
personal = true
"""
LAUNCH = {
    "config": {"items": 3, "ask": True},
    "capabilities": {
        "spend_limit": 20,
        "publish": {"release": {"name": "triage-tasks", "version": "0.1.0"}},
        "traces": {"personal": True},
    },
}


@pytest.mark.parametrize("name", ["launch.toml", "launch.json", "launch"])
def test_run_sends_the_launch_files_config_and_capabilities(
    api: Dict[str, Any], tmp_path, name
) -> None:
    file = tmp_path / name
    file.write_text(json.dumps(LAUNCH) if name.endswith(".json") else LAUNCH_TOML)
    hosts = ["--allow-host", "api.github.com", "--allow-host", "*.example.com"]
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--launch", str(file), *hosts], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    body = api["post"][1]
    assert (body["config"], body["capabilities"]) == (LAUNCH["config"], LAUNCH["capabilities"])
    assert body["network"] == {"allow": ["api.github.com", "*.example.com"]}


def test_run_sets_the_spend_limit_over_the_launch_files(api: Dict[str, Any], tmp_path) -> None:
    file = tmp_path / "launch.toml"
    file.write_text(LAUNCH_TOML)
    result = runner.invoke(
        app,
        ["pipelines", "run", "acme/triage", "--launch", str(file), "--spend-limit", "5"],
        env=TEST_ENV,
    )
    assert result.exit_code == 0, result.output
    assert api["post"][1]["capabilities"] == {**LAUNCH["capabilities"], "spend_limit": 5.0}
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--spend-limit", "5"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert api["post"][1]["capabilities"] == {"spend_limit": 5.0}


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_run_refuses_a_spend_limit_that_is_not_a_number_of_dollars(
    api: Dict[str, Any], value
) -> None:
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", f"--spend-limit={value}"], env=TEST_ENV
    )
    assert result.exit_code == 1 and "number of dollars" in result.output
    assert "Traceback" not in result.output and "post" not in api


@pytest.mark.parametrize(
    ("name", "text", "error"),
    [
        ("launch.toml", "[config\n", "is not TOML"),
        ("launch.json", "{", "is not JSON"),
        ("launch.json", "[]", "two tables, config and capabilities"),
        ("launch.toml", 'package = "acme/triage"\n', "two tables, config and capabilities"),
        ("launch.toml", "config = 3\n", "config is a table"),
        ("launch.toml", "[config]\nsince = 2026-01-01\n", "dates and times as strings"),
        ("launch.toml", "[config]\nrate = inf\n", "dates and times as strings"),
        ("launch.json", '{"config": {"rate": NaN}}', "dates and times as strings"),
        ("launch.json", '{"config": {"rate": 1e999}}', "dates and times as strings"),
    ],
)
def test_run_refuses_a_launch_file_it_cannot_send(
    api: Dict[str, Any], tmp_path, name, text, error
) -> None:
    file = tmp_path / name
    file.write_text(text)
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--launch", str(file)], env=TEST_ENV
    )
    assert result.exit_code == 1 and error in result.output
    assert "Traceback" not in result.output and "post" not in api


TEAM_RUN = (
    "This team run would, as you: publish triage-tasks@0.1.0 to the Hub (release); read your "
    "personal traces. Agree to run the package and what it declares with run_package."
)


@pytest.fixture
def team_run(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """A team run's start: refused, with what it would do, until its starter agrees."""
    from prime_cli.client import APIError

    calls: Dict[str, Any] = {"posts": [], "detail": TEAM_RUN}

    def post(self: Any, endpoint: str, json: Any = None, timeout: Any = None) -> Dict[str, Any]:
        calls["posts"].append(json)
        if not json["run_package"] or calls.get("always"):
            raise APIError(f"HTTP 422: {calls['detail']}")
        return RUN

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    return calls


def test_a_team_run_shows_what_it_would_do_and_asks_once(team_run: Dict[str, Any]) -> None:
    env = {**TEST_ENV, "COLUMNS": "2000"}
    result = runner.invoke(app, ["pipelines", "run", "acme/triage"], env=env, input="y\n")
    assert result.exit_code == 0, result.output
    assert "publish triage-tasks@0.1.0 to the Hub (release); read your personal traces" in (
        result.output
    )
    assert "Agree, and start the run?" in result.output
    assert "To agree without being asked, pass --run-package." in result.output
    assert [body["run_package"] for body in team_run["posts"]] == [False, True]
    assert "prime pipelines get run1" in result.output


def test_a_team_run_not_agreed_to_starts_nothing(team_run: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "run", "acme/triage"], env=TEST_ENV, input="n\n")
    assert result.exit_code == 0 and "Cancelled." in result.output
    assert [body["run_package"] for body in team_run["posts"]] == [False]
    # No answer to read: it ends, rather than waiting, and nothing starts.
    team_run["posts"].clear()
    result = runner.invoke(app, ["pipelines", "--plain", "run", "acme/triage"], env=TEST_ENV)
    assert result.exit_code == 1
    assert [body["run_package"] for body in team_run["posts"]] == [False]


def test_run_package_agrees_without_being_asked(team_run: Dict[str, Any]) -> None:
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--run-package", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["id"] == "run1"
    assert [body["run_package"] for body in team_run["posts"]] == [True]
    # Agreed to already: a refusal is about something else, and nothing is asked.
    team_run["always"], team_run["detail"] = True, "run_package is not available here"
    result = runner.invoke(app, ["pipelines", "run", "acme/triage", "--run-package"], env=TEST_ENV)
    assert result.exit_code == 1 and "Agree, and start the run?" not in result.output


def test_a_refusal_about_something_else_asks_nothing(team_run: Dict[str, Any]) -> None:
    team_run["detail"] = "The publish release: version 0.1.0 of acme/triage-tasks is taken"
    result = runner.invoke(app, ["pipelines", "run", "acme/triage"], env=TEST_ENV, input="y\n")
    assert result.exit_code == 1 and "is taken" in result.output
    assert "Agree, and start the run?" not in result.output and len(team_run["posts"]) == 1


def test_asking_keeps_json_output_to_the_run_alone(team_run: Dict[str, Any]) -> None:
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "-o", "json"], env=TEST_ENV, input="y\n"
    )
    assert result.exit_code == 0, result.output
    # The test runner echoes the typed answer to stdout; a terminal doesn't.
    assert json.loads(result.stdout.removeprefix(" y\n"))["id"] == "run1"
    assert "This team run would, as you" in result.stderr
    assert "Agree, and start the run?" in result.stderr


def test_run_help_says_what_the_agreement_is(api: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "run", "--help"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    # CI renders help in colour, which splits an option's name with escape codes.
    text = " ".join(strip_ansi(result.output).replace("│", " ").split())
    for expected in ("--launch", "--spend-limit", "--allow-host", "--run-package"):
        assert expected in text
    for gone in ("--sample", "--run-code", "--read-personal-traces"):
        assert gone not in text
    assert "can use your key and the secrets you pass" in text


def test_run_refuses_a_secret_missing_from_the_environment(api: Dict[str, Any]) -> None:
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--secret", "NOPE"], env=TEST_ENV
    )
    assert result.exit_code == 1 and "NOPE" in result.output and "post" not in api


def test_get_shows_counts_what_waits_and_outputs(api: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "get", "run1"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert api["get"] == "/pipelines/runs/run1"
    for text in (
        "Package: acme/triage@0.2.0",
        "scout",
        "Waiting on you at review (job batch): Keep these ideas?",
        "prime pipelines reply run1 --job batch --patch JSON",
        "report/report.md",
    ):
        assert text in result.output


def test_get_as_json_is_the_run_with_what_waits(api: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "get", "run1", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    found = json.loads(result.output)
    assert found["id"] == "run1"
    assert found["state"]["waiting_on_people"] == RUN["state"]["waiting_on_people"]


def test_get_shows_what_failed_and_what_the_run_started_and_spent(
    api: Dict[str, Any], monkeypatch
) -> None:
    run = {
        **RUN,
        "state": {
            "stages": {"grade": {"terminal": 2, "held": 1, "odd": 1}},
            "waiting_on_people": [],
            "failures": [
                {"job": "t3", "stage": "grade", "reason": "no reply", "error": "TimeoutError"}
            ],
        },
        "evaluations": [
            {"node": "grade", "evaluation_id": "ev1", "taskset": "acme/qa", "model": "m1"}
        ],
        "trainings": [{"node": "tune", "training_id": "tr1"}],
        "deployments": [{"node": "tune", "training_id": "tr1", "deployment_id": "dep1"}],
        "spend_limit": 20.0,
        "spent": 1.5,
    }
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )
    result = runner.invoke(app, ["pipelines", "get", "run1"], env={**TEST_ENV, "COLUMNS": "2000"})
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.replace("│", " ").replace("┃", " ").split())
    for expected in (
        "stage held done odd",
        "grade 1 2 1",
        "Failed at grade (job t3): TimeoutError no reply",
        "Evaluation ev1 (grade): acme/qa with m1",
        "Training tr1 (tune)",
        "Deployment dep1 (tune)",
        "Spend limit: $20.00, $1.50 spent",
    ):
        assert expected in text
    assert "Waiting on you" not in text


def test_stop_asks_first(api: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "stop", "run1"], env=TEST_ENV, input="n\n")
    assert result.exit_code == 0 and "Stop run run1?" in result.output and "post" not in api
    result = runner.invoke(app, ["pipelines", "stop", "run1"], env=TEST_ENV, input="y\n")
    assert result.exit_code == 0 and api["post"] == ("/pipelines/runs/run1/stop", None)


def test_stop_without_a_terminal_stops_nothing_unless_told_yes(api: Dict[str, Any]) -> None:
    # No answer to read: it ends, rather than waiting, and nothing is stopped.
    result = runner.invoke(app, ["pipelines", "--plain", "stop", "run1"], env=TEST_ENV, input="")
    assert result.exit_code == 1 and "post" not in api
    result = runner.invoke(app, ["pipelines", "--plain", "stop", "run1", "--yes"], env=TEST_ENV)
    assert result.exit_code == 0 and api["post"] == ("/pipelines/runs/run1/stop", None)


def test_the_group_is_these_commands(api: Dict[str, Any]) -> None:
    from prime_cli.commands.pipelines import app as pipelines

    assert [command.name for command in pipelines.registered_commands] == [
        "push",
        "run",
        "list",
        "runs",
        "get",
        "calls",
        "describe",
        "call",
        "reply",
        "launch",
        "outputs",
        "stop",
        "delete",
    ]


@pytest.mark.parametrize("command", ["run", "get", "list", "runs"])
def test_help_documents_the_json_output(api: Dict[str, Any], command) -> None:
    result = runner.invoke(app, ["pipelines", command, "--help"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    text = " ".join(strip_ansi(result.output).replace("│", " ").split())
    assert "JSON output (--output json):" in text and "pipeline_id" in text
    assert "package?" in text and "sample" not in text
    assert (".state.waiting_on_people[]" in text) == (command == "get")
    assert (".total = number" in text) == (command in ("list", "runs"))


def test_get_shows_bracketed_text_as_written(api: Dict[str, Any], monkeypatch) -> None:
    run = {
        **RUN,
        "error": "bad [type=missing]",
        "state": {
            **RUN["state"],
            "waiting_on_people": [
                {**RUN["state"]["waiting_on_people"][0], "reason": "Choose [keep/drop]"}
            ],
        },
        "outputs": [{"name": "[/red].md", "node": "report", "bytes": 3}],
    }
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )
    result = runner.invoke(app, ["pipelines", "get", "run1"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert "bad [type=missing]" in result.output and "Choose [keep/drop]" in result.output
    assert "report/[/red].md" in result.output


@pytest.mark.parametrize(
    ("node", "name"),
    [
        ("report", "../evil"),
        ("report", "D:evil"),
        ("report", ".."),
        # To Windows these are `..`: it drops a component's trailing dots and spaces.
        (".. ", "evil"),
        ("report", ".. ."),
        ("", "evil"),
    ],
)
def test_outputs_refuse_a_name_that_leaves_the_directory(monkeypatch, tmp_path, node, name) -> None:
    run = {**RUN, "outputs": [{"name": name, "node": node, "bytes": 1}]}
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path)], env=TEST_ENV
    )
    assert result.exit_code == 1 and "refusing" in result.output
    assert not (tmp_path.parent / "evil").exists()


def test_errors_with_markup_print_as_written(api: Dict[str, Any]) -> None:
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--secret", "[/red]"], env=TEST_ENV
    )
    assert result.exit_code == 1 and "[/red]" in result.output


def test_outputs_never_write_through_a_planted_symlink(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    from contextlib import contextmanager

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield b"# R"

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        yield Response()

    monkeypatch.setattr("httpx.Client.stream", stream)
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (tmp_path / "out" / "report").mkdir(parents=True)
    (tmp_path / "out" / "report" / ".report.md.part").symlink_to(victim)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path / "out")], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert victim.read_text() == "keep"
    assert (tmp_path / "out" / "report" / "report.md").read_text() == "# R"


def test_outputs_never_write_through_a_symlinked_node_folder(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    from contextlib import contextmanager

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield b"# R"

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        yield Response()

    monkeypatch.setattr("httpx.Client.stream", stream)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report").symlink_to(elsewhere, target_is_directory=True)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path / "out")], env=TEST_ENV
    )
    assert result.exit_code == 1 and "refusing" in result.output
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize(
    ("part", "refused"),
    [
        ("report?v=1#x.md", True),
        ("a*b", True),
        ('say"hi"', True),
        ("a<b>c", True),
        ("pipe|d", True),
        ("tab\tname", True),
        ("CON", True),
        ("nul.txt", True),
        ("Com1.log", True),
        ("lpt9", True),
        ("aux. ", True),
        ("report.", True),
        ("report ", True),
        ("report. .", True),
        ("report.md", False),
        ("console.md", False),
        ("com10", False),
        ("x#y.md", False),
    ],
)
def test_names_windows_cannot_save(part: str, refused: bool) -> None:
    from prime_cli.commands.pipelines import _not_a_windows_name

    assert _not_a_windows_name(part) is refused


def test_outputs_encode_names_in_the_download_url(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    from contextlib import contextmanager

    run = {**RUN, "outputs": [{"name": "report?v=1#x.md", "node": "report", "bytes": 3}]}
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )
    urls = []

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield b"# R"

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        urls.append(url)
        yield Response()

    monkeypatch.setattr("httpx.Client.stream", stream)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path)], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert urls[0].endswith("/api/v1/pipelines/runs/run1/outputs/report/report%3Fv%3D1%23x.md")


def test_an_output_with_a_name_near_the_filesystems_limit_is_saved(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    """The file a download is written to first has a short name of its own: one built on the
    output's name would pass the limit the output's own name fits in."""
    from contextlib import contextmanager

    name = "r" * 247 + ".md"
    run = {**RUN, "outputs": [{"name": name, "node": "report", "bytes": 3}]}
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield b"# R"

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        yield Response()

    monkeypatch.setattr("httpx.Client.stream", stream)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path)], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "report" / name).read_text() == "# R"
    assert [path.name for path in (tmp_path / "report").iterdir()] == [name]


def test_outputs_of_the_same_name_in_two_folders_are_both_saved(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    from contextlib import contextmanager

    run = {
        **RUN,
        "outputs": [
            {"name": "report.md", "node": "a", "bytes": 1},
            {"name": "report.md", "node": "b", "bytes": 1},
        ],
    }
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )

    class Response:
        def __init__(self, body: bytes) -> None:
            self.body = body

        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield self.body

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        yield Response(url.rsplit("/", 2)[1].encode())

    monkeypatch.setattr("httpx.Client.stream", stream)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path)], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "a" / "report.md").read_text() == "a"
    assert (tmp_path / "b" / "report.md").read_text() == "b"


WAITING = [
    {"job": "review.t1", "stage": "review", "reason": "3 ideas: keep or drop each", "by": "review"},
    {"job": "batch", "stage": "gate", "reason": "Ship it?", "by": "gate"},
    {"job": "t9", "stage": "gate", "reason": "", "by": "operator"},
]


@pytest.fixture
def review(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    calls: Dict[str, Any] = {"posts": []}
    run = {**RUN, "state": {**RUN["state"], "waiting_on_people": WAITING}}

    def post(
        self: Any, endpoint: str, json: Optional[Dict[str, Any]] = None, timeout: Any = None
    ) -> Dict[str, Any]:
        calls["posts"].append((endpoint, json))
        return {"seq": 7}

    def get(self: Any, endpoint: str, params: Any = None, timeout: Any = None) -> Dict[str, Any]:
        calls["get"] = endpoint
        return calls.get("run", run)

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    monkeypatch.setattr("prime_cli.client.APIClient.get", get)
    return calls


def _reply(review: Dict[str, Any], *args: str) -> Any:
    result = runner.invoke(app, ["pipelines", "reply", "run1", *args], env=TEST_ENV)
    sent = [body["control"] for endpoint, body in review["posts"]]
    assert all(endpoint == "/pipelines/runs/run1/control" for endpoint, _ in review["posts"])
    return result, sent


def test_get_lists_what_waits_and_how_to_answer_each(review: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "get", "run1"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert review["get"] == "/pipelines/runs/run1"
    for text in (
        "Waiting on you at review (job review.t1): 3 ideas: keep or drop each",
        "Waiting on you at gate (job batch): Ship it?",
        "Waiting on you at gate (job t9): no reason given",
        "prime pipelines reply run1 --job review.t1 --patch JSON",
    ):
        assert text in result.output
    assert review["posts"] == []


def test_get_says_why_a_reply_was_not_applied(review: Dict[str, Any]) -> None:
    review["run"] = {
        **RUN,
        "state": {
            "waiting_on_people": [],
            "skipped_controls": [{"seq": 3, "error": "KeyError: [job]"}],
        },
    }
    result = runner.invoke(app, ["pipelines", "get", "run1"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert "Not applied (control 3): KeyError: [job]" in result.output
    assert "Waiting on you" not in result.output


def test_reply_sends_the_patch_as_an_answer_to_the_job(review: Dict[str, Any]) -> None:
    patch = '{"approved": true, "note": "fine"}'
    result, sent = _reply(review, "--job", "batch", "--patch", patch)
    assert result.exit_code == 0, result.output
    assert sent == [{"type": "answer", "job": "batch", "patch": {"approved": True, "note": "fine"}}]
    assert "Sent (control 7)" in result.output
    assert "prime pipelines get run1 says why" in result.output


def test_reply_needs_no_job_while_only_one_waits(review: Dict[str, Any]) -> None:
    review["run"] = {**RUN, "state": {"waiting_on_people": WAITING[:1]}}
    result, sent = _reply(review, "--patch", "{}")
    assert result.exit_code == 0, result.output
    assert sent == [{"type": "answer", "job": "review.t1", "patch": {}}]


@pytest.mark.parametrize(
    "args, error",
    [
        (["--patch", "{}"], "3 jobs wait on you"),
        (["--job", "nope", "--patch", "{}"], "nothing waiting matches"),
        (["--job", "batch", "--patch", "{"], "--patch is not JSON"),
        (["--job", "batch", "--patch", "[1]"], "--patch is a JSON object"),
        (["--job", "batch", "--patch", '"yes"'], "--patch is a JSON object"),
        (["--job", "batch", "--patch", '{"score": NaN}'], "--patch is not JSON"),
        (["--job", "batch", "--patch", '{"score": -Infinity}'], "--patch is not JSON"),
        (["--job", "batch", "--patch", '{"score": 1e999}'], "--patch is not JSON"),
    ],
)
def test_a_reply_that_cannot_be_sent_sends_nothing(review: Dict[str, Any], args, error) -> None:
    result, sent = _reply(review, *args)
    assert result.exit_code == 1 and error in result.output and sent == []


def test_reply_without_a_patch_sends_nothing(review: Dict[str, Any]) -> None:
    result, sent = _reply(review, "--job", "batch")
    assert result.exit_code == 2 and sent == []


def test_a_refused_reply_says_why(review: Dict[str, Any], monkeypatch) -> None:
    from prime_cli.client import APIError

    def post(self: Any, endpoint: str, json: Any = None, timeout: Any = None) -> Any:
        raise APIError("HTTP 409: This run has finished")

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    result = runner.invoke(
        app, ["pipelines", "reply", "run1", "--job", "batch", "--patch", "{}"], env=TEST_ENV
    )
    assert result.exit_code == 1 and "This run has finished" in result.output


def test_stop_with_drain_lets_running_work_finish(review: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "stop", "run1", "--drain"], env=TEST_ENV, input="n\n")
    assert result.exit_code == 0 and "Wind down run run1?" in result.output
    assert review["posts"] == []
    result = runner.invoke(app, ["pipelines", "stop", "run1", "--drain", "-y"], env=TEST_ENV)
    assert result.exit_code == 0 and "Sent (control 7)" in result.output
    assert review["posts"] == [("/pipelines/runs/run1/control", {"control": {"type": "drain"}})]
    assert "get" not in review


@pytest.mark.parametrize("gone", ["status", "cards", "drain", "refresh"])
def test_the_commands_folded_away_are_gone(review: Dict[str, Any], gone) -> None:
    result = runner.invoke(app, ["pipelines", gone, "run1"], env=TEST_ENV)
    assert result.exit_code == 2 and review["posts"] == [] and "get" not in review


def test_control_paths_encode_the_run_id(review: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "stop", "r/1", "--drain", "--yes"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert review["posts"][0][0] == "/pipelines/runs/r%2F1/control"


@pytest.mark.parametrize("second", ["report.md", "REPORT.md"])
def test_an_output_never_replaces_another_output_of_the_run(
    api: Dict[str, Any], monkeypatch, tmp_path, second
) -> None:
    from contextlib import contextmanager

    run = {
        **RUN,
        "outputs": [
            {"name": "report.md", "node": "a", "bytes": 1},
            {"name": second, "node": "a", "bytes": 1},
        ],
    }
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: run
    )
    bodies = iter([b"first", b"second"])

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield next(bodies)

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        yield Response()

    monkeypatch.setattr("httpx.Client.stream", stream)
    (tmp_path / "Probe").touch()
    one_file = second == "report.md" or (tmp_path / "probe").exists()

    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path)], env=TEST_ENV
    )

    assert (tmp_path / "a" / "report.md").read_bytes() == b"first"
    if one_file:
        assert result.exit_code == 1
        assert "another output of this run" in strip_ansi(result.output).replace("\n", " ")
        assert [path.name for path in (tmp_path / "a").iterdir()] == ["report.md"]
    else:
        assert result.exit_code == 0, result.output
        assert (tmp_path / "a" / second).read_bytes() == b"second"


@pytest.mark.parametrize(
    "command",
    [["run", "acme/triage"], ["list"], ["runs"]],
)
def test_a_team_slug_is_refused_where_a_team_id_is_taken(
    monkeypatch: pytest.MonkeyPatch, command
) -> None:
    def never(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise AssertionError("nothing is sent")

    monkeypatch.setattr("prime_cli.client.APIClient.get", never)
    monkeypatch.setattr("prime_cli.client.APIClient.post", never)
    result = runner.invoke(app, ["pipelines", *command, "--team", "prime-compute"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), output
    assert "--team takes a team ID here" in output and "prime-compute" in output
    assert "prime teams list" in output


@pytest.mark.parametrize("command", ["run", "list", "runs"])
def test_help_says_team_is_an_id(command) -> None:
    result = runner.invoke(app, ["pipelines", command, "--help"], env=TEST_ENV)
    assert "Team ID" in " ".join(strip_ansi(result.output).split())


def test_outputs_say_when_the_folder_cannot_be_made(api: Dict[str, Any], tmp_path) -> None:
    (tmp_path / "file").write_text("in the way")
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path / "file" / "out")], env=TEST_ENV
    )
    assert result.exit_code == 1 and "downloading report.md" in result.output
    assert "Traceback" not in result.output


def test_outputs_say_when_the_directory_is_a_symlink_loop(api: Dict[str, Any], tmp_path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    result = runner.invoke(app, ["pipelines", "outputs", "run1", "--dir", str(loop)], env=TEST_ENV)
    # Before Python 3.13 resolving the path raises; from 3.13 on, making the folder does.
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "Error:" in result.output and "loop" in strip_ansi(result.output)


def test_an_interrupted_download_leaves_no_partial_file(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    from contextlib import contextmanager

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield b"# R"
            raise KeyboardInterrupt

    @contextmanager
    def stream(self: Any, method: str, url: str, **kwargs: Any):
        yield Response()

    monkeypatch.setattr("httpx.Client.stream", stream)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--dir", str(tmp_path)], env=TEST_ENV
    )
    assert result.exit_code != 0
    assert list((tmp_path / "report").iterdir()) == []


def test_reply_quotes_the_names_it_suggests_when_several_match(
    review: Dict[str, Any],
) -> None:
    waiting = [
        {"job": "a; rm -rf ~", "stage": "ask", "reason": "Which?"},
        {"job": "b", "stage": "ask", "reason": "Which?"},
    ]
    review["run"] = {**RUN, "state": {"waiting_on_people": waiting}}
    env = {**TEST_ENV, "COLUMNS": "2000"}
    result = runner.invoke(app, ["pipelines", "reply", "run1", "--patch", "{}"], env=env)
    assert result.exit_code == 1 and review["posts"] == []
    assert "--job 'a; rm -rf ~', --job b" in result.output


PIPELINES = {
    "pipelines": [
        {
            "id": "p1",
            "name": "nightly [draft]",
            "team_id": TEAM,
            "version": "a" * 64,
            "package": "acme/triage",
            "updated_at": "2026-11-11T10:20:30Z",
            "runs": 2,
            "latest_run": {**RUN, "state": None},
        },
        {
            "id": "p2",
            "name": "idle",
            "team_id": TEAM,
            "version": "b" * 64,
            "package": "acme/idle@1.0",
            "updated_at": "2026-11-10T08:00:00Z",
            "runs": 0,
            "latest_run": None,
        },
    ],
    "total": 2,
    "page": 1,
    "per_page": 20,
}
RUNS = {
    "runs": [
        {**RUN, "state": None, "started_at": "2026-11-11T10:21:00Z"},
        {**RUN, "id": "run0", "status": "FAILED", "stopped": True, "state": None},
    ],
    "total": 41,
    "page": 1,
    "per_page": 2,
}


@pytest.fixture
def saved(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """The platform's routes for saved pipelines: every request, and what each answers."""
    calls: Dict[str, Any] = {"requests": [], "refuse": None}

    def request(
        self: Any,
        method: str,
        endpoint: str,
        params: Any = None,
        json: Any = None,
        timeout: Any = None,
    ) -> Dict[str, Any]:
        calls["requests"].append((method, endpoint, params or json))
        if calls["refuse"] and method == calls["refuse"][0]:
            raise calls["refuse"][1]
        if method == "DELETE":
            return {"id": "p1", "name": "nightly [draft]", "runs": 2}
        if endpoint == "/pipelines":
            return calls.get("pipelines", PIPELINES)
        if endpoint == "/pipelines/runs":
            return RUN if method == "POST" else calls.get("runs", RUNS)
        return PIPELINES["pipelines"][0]

    monkeypatch.setattr("prime_cli.client.APIClient.request", request)
    # The team picked with `prime switch`: none, unless a test sets one.
    monkeypatch.setattr(
        "prime_cli.commands.pipelines.Config",
        lambda: type("Picked", (), {"team_id": calls.get("team")})(),
    )
    return calls


def test_list_shows_each_pipeline_with_its_latest_run(saved: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "list", "-t", TEAM], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert saved["requests"] == [
        ("GET", "/pipelines", {"team_id": TEAM, "page": 1, "per_page": 20})
    ]
    for text in (
        "p1",
        "nightly [draft]",
        "acme/triage",
        "acme/idle@1.0",
        "run1",
        "RUNNING",
        "2026-11-11 10:20",
    ):
        assert text in result.output
    assert "Total: 2 pipelines" in result.output


def test_list_pages_and_prints_json_as_the_platform_sent_it(saved: Dict[str, Any]) -> None:
    result = runner.invoke(
        app, ["pipelines", "list", "-n", "5", "-p", "3", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    # No team picked: the caller's own pipelines.
    assert saved["requests"] == [("GET", "/pipelines", {"page": 3, "per_page": 5})]
    assert json.loads(result.output) == PIPELINES


def test_list_says_when_there_is_nothing(saved: Dict[str, Any]) -> None:
    saved["pipelines"] = {"pipelines": [], "total": 0, "page": 1, "per_page": 20}
    result = runner.invoke(app, ["pipelines", "list"], env=TEST_ENV)
    assert result.exit_code == 0 and "No pipelines yet." in result.output
    result = runner.invoke(app, ["pipelines", "list", "--page", "2"], env=TEST_ENV)
    assert result.exit_code == 0 and "No more pipelines." in result.output


@pytest.mark.parametrize("command", ["list", "runs"])
@pytest.mark.parametrize("paging", [["--num", "0"], ["--num", "101"], ["--page", "0"]])
def test_a_page_the_platform_would_refuse_is_refused_first(
    saved: Dict[str, Any], command, paging
) -> None:
    result = runner.invoke(app, ["pipelines", command, *paging], env=TEST_ENV)
    assert result.exit_code == 1 and saved["requests"] == []
    assert "--num must be from 1 to 100, and --page at least 1" in result.output


@pytest.mark.parametrize("command", ["list", "runs"])
def test_the_largest_page_is_asked_for_as_given(saved: Dict[str, Any], command) -> None:
    result = runner.invoke(app, ["pipelines", command, "--num", "100"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert saved["requests"][0][2]["per_page"] == 100


def test_runs_lists_one_pipelines_or_the_accounts(saved: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "runs", "-t", TEAM, "-n", "2"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert saved["requests"] == [
        ("GET", "/pipelines/runs", {"team_id": TEAM, "page": 1, "per_page": 2})
    ]
    for text in (
        "run1",
        "acme/triage@0.2.0",
        "RUNNING",
        "2026-11-11 10:21",
        "run0",
        "STOPPED",
        "aaaaaaaaaaaa",
    ):
        assert text in result.output
    assert "2 of 41 runs. Use --page 2 to see more." in result.output

    # A pipeline has its own account: no team is sent with it.
    saved["requests"].clear()
    result = runner.invoke(app, ["pipelines", "runs", "p1", "-t", TEAM], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert saved["requests"] == [
        ("GET", "/pipelines/runs", {"pipeline_id": "p1", "page": 1, "per_page": 20})
    ]
    # Without --team, the team picked with `prime switch`.
    saved["requests"].clear()
    saved["team"] = "picked"
    result = runner.invoke(app, ["pipelines", "runs", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0 and json.loads(result.output) == RUNS
    assert saved["requests"][0][2]["team_id"] == "picked"


def test_run_of_a_pipeline_id_starts_its_latest_version(saved: Dict[str, Any]) -> None:
    env = {**TEST_ENV, "GITHUB_TOKEN": "gh"}
    args = ["--secret", "GITHUB_TOKEN", "--run-package", "--allow-host", "api.github.com"]
    result = runner.invoke(app, ["pipelines", "run", "p1", *args, "-t", TEAM], env=env)
    assert result.exit_code == 0, result.output
    ((method, endpoint, body),) = saved["requests"]
    assert (method, endpoint) == ("POST", "/pipelines/runs")
    # No package, and no team: the pipeline runs the launch it was saved with, as its own account.
    assert body == {
        "pipeline_id": "p1",
        "secrets": {"GITHUB_TOKEN": "gh"},
        "network": {"allow": ["api.github.com"]},
        "run_package": True,
    }
    assert "prime pipelines get run1" in result.output


def test_run_saves_a_new_version_of_a_pipeline_under_the_name_it_has(
    saved: Dict[str, Any],
) -> None:
    from prime_cli.client import APIError

    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--pipeline", "p/1"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    # Read first: a save names the pipeline, and it keeps the name it has.
    assert [request[:2] for request in saved["requests"]] == [
        ("GET", "/pipelines/p%2F1"),
        ("POST", "/pipelines/runs"),
    ]
    body = saved["requests"][1][2]
    assert (body["pipeline_id"], body["name"]) == ("p/1", "nightly [draft]")

    saved["requests"].clear()
    args = ["pipelines", "run", "acme/triage", "--pipeline", "p1", "--name", "weekly"]
    result = runner.invoke(app, args, env=TEST_ENV)
    assert result.exit_code == 0, result.output
    ((method, _, body),) = saved["requests"]
    assert method == "POST" and (body["pipeline_id"], body["name"]) == ("p1", "weekly")

    saved["requests"].clear()
    saved["refuse"] = ("GET", APIError("HTTP 404: Pipeline not found"))
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--pipeline", "p9"], env=TEST_ENV
    )
    assert result.exit_code == 1 and "Pipeline not found" in result.output
    assert [request[0] for request in saved["requests"]] == ["GET"]


def test_run_tells_a_package_from_a_pipeline_id(saved: Dict[str, Any], tmp_path) -> None:
    saved["team"] = "picked"
    result = runner.invoke(app, ["pipelines", "run", "acme/p1@latest"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    body = saved["requests"][0][2]
    assert body["package"] == "acme/p1@latest" and body["pipeline_id"] is None
    # Without --team, the team picked with `prime switch`.
    assert body["team_id"] == "picked"

    saved["requests"].clear()
    # A file is neither: the launch file goes with --launch, after the package.
    file = tmp_path / "launch.toml"
    file.write_text("")
    for target in (str(file), "a/b/c", "acme/", "acme/p1@", "two words"):
        neither = runner.invoke(app, ["pipelines", "run", target], env=TEST_ENV)
        assert neither.exit_code == 1 and "neither a package" in neither.output, target
    options = (
        ["--pipeline", "p2"],
        ["--launch", str(file)],
        ["--spend-limit", "5"],
        ["--name", "nightly"],
    )
    for option in options:
        both = runner.invoke(app, ["pipelines", "run", "p1", *option], env=TEST_ENV)
        assert both.exit_code == 1 and "go with a package" in both.output
    assert saved["requests"] == []


def test_run_says_how_to_choose_between_pipelines_of_one_name(saved: Dict[str, Any]) -> None:
    from prime_cli.client import APIError

    detail = (
        "Several pipelines are named 'triage': p1, p2. Name the one to add this version to "
        "with pipeline_id."
    )
    saved["refuse"] = ("POST", APIError(f"HTTP 409: {detail}"))
    env = {**TEST_ENV, "COLUMNS": "2000"}
    result = runner.invoke(app, ["pipelines", "run", "acme/triage"], env=env)
    assert result.exit_code == 1 and "p1, p2" in result.output
    assert "Pass one of these ids with --pipeline." in result.output


def test_delete_asks_first_naming_the_pipeline_and_its_runs(saved: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "delete", "p1"], env=TEST_ENV, input="n\n")
    assert result.exit_code == 0, result.output
    assert 'Delete pipeline "nightly [draft]" (p1)?' in result.output
    assert "Its 2 runs and their outputs are deleted with it." in result.output
    assert "Cancelled." in result.output
    assert saved["requests"] == [("GET", "/pipelines/p1", None)]

    result = runner.invoke(app, ["pipelines", "delete", "p1"], env=TEST_ENV, input="y\n")
    assert result.exit_code == 0, result.output
    assert saved["requests"][-1] == ("DELETE", "/pipelines/p1", None)
    assert "Deleted pipeline nightly [draft] (p1) with 2 runs." in result.output


def test_delete_with_yes_asks_nothing_and_encodes_the_id(saved: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "--plain", "delete", "p/1", "--yes"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert [request[:2] for request in saved["requests"]] == [
        ("GET", "/pipelines/p%2F1"),
        ("DELETE", "/pipelines/p%2F1"),
    ]
    assert "[y/N]" not in result.output


def test_delete_without_an_answer_deletes_nothing(saved: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "delete", "p1"], env=TEST_ENV, input="")
    assert result.exit_code == 1
    assert [request[0] for request in saved["requests"]] == ["GET"]


def test_delete_refused_for_a_live_run_says_how_to_stop_it(saved: Dict[str, Any]) -> None:
    from prime_cli.client import APIError

    saved["refuse"] = (
        "DELETE",
        APIError("HTTP 409: Run run9 of this pipeline is still running. Stop it first."),
    )
    env = {**TEST_ENV, "COLUMNS": "2000"}
    result = runner.invoke(app, ["pipelines", "delete", "p1", "-y"], env=env)
    assert result.exit_code == 1
    assert "Run run9 of this pipeline is still running." in result.output
    assert "Stop it with: prime pipelines stop run9" in result.output


def test_delete_of_a_pipeline_that_is_not_yours_is_not_found(saved: Dict[str, Any]) -> None:
    from prime_cli.client import APIError

    saved["refuse"] = ("GET", APIError("HTTP 404: Pipeline not found"))
    result = runner.invoke(app, ["pipelines", "delete", "p1", "-y"], env=TEST_ENV)
    assert result.exit_code == 1 and "Pipeline not found" in result.output
    assert [request[0] for request in saved["requests"]] == ["GET"]


def test_run_reads_the_launch_file_as_utf8_whatever_the_locale(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    file = tmp_path / "launch.json"
    text = json.dumps({"config": {"name": "café ✓"}}, ensure_ascii=False)
    file.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))  # with a BOM, as Notepad saves it
    monkeypatch.setattr("locale.getpreferredencoding", lambda *args: "cp1252")
    monkeypatch.setattr("locale.getencoding", lambda: "cp1252", raising=False)
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--launch", str(file)], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert api["post"][1]["config"] == {"name": "café ✓"}


def test_run_says_when_the_launch_file_is_not_utf8(api: Dict[str, Any], tmp_path) -> None:
    file = tmp_path / "launch.toml"
    file.write_bytes(b'[config]\nname = "caf\xe9"\n')
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--launch", str(file)], env=TEST_ENV
    )
    assert result.exit_code == 1 and "is not UTF-8 text" in result.output
    assert "Traceback" not in result.output and "post" not in api


def test_run_says_when_the_launch_file_cannot_be_read(
    api: Dict[str, Any], monkeypatch, tmp_path
) -> None:
    file = tmp_path / "launch.toml"
    file.write_text("")

    def read_text(self: Any, *args: Any, **kwargs: Any) -> str:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("pathlib.Path.read_text", read_text)
    result = runner.invoke(
        app, ["pipelines", "run", "acme/triage", "--launch", str(file)], env=TEST_ENV
    )
    assert result.exit_code == 1 and "can't read" in result.output
    assert "Traceback" not in result.output and "post" not in api


IDLE = {
    **RUN,
    "idle": True,
    "idle_until": "2026-11-25T19:29:12Z",
    "launches": [{"n": 1, "ended_at": "2026-11-25T19:19:12Z", "ok": True}],
}


def _get(review: Dict[str, Any], run: Dict[str, Any], *args: str) -> str:
    review["run"] = run
    result = runner.invoke(
        app, ["pipelines", "get", "run1", *args], env={**TEST_ENV, "COLUMNS": "2000"}
    )
    assert result.exit_code == 0, result.output
    return " ".join(result.output.split())


def test_get_says_an_idle_run_is_idle_until_when_and_how_to_launch_it(
    review: Dict[str, Any],
) -> None:
    text = _get(review, IDLE)
    for expected in (
        "Run run1: RUNNING (idle)",
        "Idle: its process has finished, and its machine stays up until 2026-11-25 19:29 UTC.",
        "Launch it again: prime pipelines launch run1",
        "Launch 1 (with the run): succeeded 2026-11-25 19:19",
    ):
        assert expected in text, text


def test_get_shows_why_an_idle_runs_process_failed(review: Dict[str, Any]) -> None:
    failed = {"n": 1, "ended_at": "2026-11-25T19:19:12Z", "ok": False, "error": "no [tasks]"}
    text = _get(review, {**IDLE, "launches": [failed]})
    assert "its process has failed" in text and "no [tasks]" in text
    assert "Launch 1 (with the run): failed 2026-11-25 19:19" in text


def test_get_gives_someone_who_didnt_start_the_run_no_launch_command(
    review: Dict[str, Any],
) -> None:
    text = _get(review, {**IDLE, "may_operate": False})
    assert "The person who started it can launch it again." in text
    assert "prime pipelines launch" not in text


def test_get_lists_each_launch_and_who_started_it(review: Dict[str, Any]) -> None:
    launches = [
        {"n": 1, "ended_at": "2026-11-25T19:19:12Z", "ok": True},
        {
            "n": 2,
            "started_at": "2026-11-25T19:20:00Z",
            "ended_at": "2026-11-25T19:24:00Z",
            "ok": False,
            "error": "boom",
        },
        {
            "n": 3,
            "started_at": "2026-11-25T19:25:00Z",
            "from_machine": True,
            "settings": ["flow.seconds"],
        },
    ]
    text = _get(review, {**RUN, "launches": launches})
    for expected in (
        "Launch 1 (with the run): succeeded 2026-11-25 19:19",
        "Launch 2 (by its starter): failed 2026-11-25 19:24",
        "Launch 3 (from its machine, with flow.seconds): running",
    ):
        assert expected in text, text
    # A run that was launched again is running, not idle.
    assert "(idle)" not in text and "Idle:" not in text


def test_a_run_that_says_nothing_of_idling_reads_as_before(review: Dict[str, Any]) -> None:
    text = _get(review, RUN)
    assert "Run run1: RUNNING Pipeline" in text and "Launch" not in text


def test_a_stopped_run_is_not_called_idle(review: Dict[str, Any]) -> None:
    text = _get(review, {**IDLE, "status": "FAILED", "stopped": True})
    assert "Run run1: FAILED (stopped)" in text and "Idle:" not in text


def test_runs_lists_an_idle_run_as_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    found = {"runs": [IDLE, {**RUN, "id": "run2"}], "total": 2, "page": 1, "per_page": 20}
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: found
    )
    result = runner.invoke(app, ["pipelines", "runs"], env={**TEST_ENV, "COLUMNS": "2000"})
    assert result.exit_code == 0, result.output
    rows = {line.split()[1]: line for line in result.output.splitlines() if "run" in line}
    assert "IDLE" in rows["run1"] and "RUNNING" in rows["run2"]


def test_launch_sends_the_launch_control(review: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert review["posts"] == [("/pipelines/runs/run1/control", {"control": {"type": "launch"}})]
    assert "Sent (control 7)" in result.output and "prime pipelines get run1" in result.output


def test_launch_says_why_the_platform_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from prime_cli.client import APIError

    def refuse(self: Any, endpoint: str, json: Any = None, timeout: Any = None) -> Any:
        raise APIError("This run is running: it can be launched again once it has ended")

    monkeypatch.setattr("prime_cli.client.APIClient.post", refuse)
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: RUN
    )
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "it can be launched again once it has ended" in " ".join(result.output.split())


# -- a run that has ended is launched again on a machine of its own -------------

ENDED = {
    **RUN,
    "status": "SUCCEEDED",
    "secret_names": ["HF_TOKEN", "GITHUB_TOKEN"],
    "launches": [{"n": 1, "ended_at": "2026-11-25T19:19:12Z", "ok": True, "version": "0.2.0"}],
    "may_operate": True,
}
COMING_UP = {**ENDED, "status": "RUNNING", "restoring": True}


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """The platform, for the commands that act on a run's machine. `reads` is what each read of
    the run gives, in turn, the last one from then on; `refuse` is an error a post raises."""
    calls: Dict[str, Any] = {"posts": [], "gets": [], "reads": [ENDED], "slept": []}

    def post(
        self: Any, endpoint: str, json: Optional[Dict[str, Any]] = None, timeout: Any = None
    ) -> Dict[str, Any]:
        calls["posts"].append((endpoint, json))
        if (refusal := calls.get("refuse")) is not None:
            raise refusal
        return {"seq": 7} if endpoint.endswith("/control") else COMING_UP

    def get(self: Any, endpoint: str, params: Any = None, timeout: Any = None) -> Dict[str, Any]:
        calls["gets"].append(endpoint)
        if endpoint.endswith("/snapshot"):
            return calls["snapshot"]
        reads = calls["reads"]
        return reads.pop(0) if len(reads) > 1 else reads[0]

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    monkeypatch.setattr("prime_cli.client.APIClient.get", get)
    monkeypatch.setattr("prime_cli.commands.pipelines.time.sleep", calls["slept"].append)
    return calls


def _flat(result: Any) -> str:
    return " ".join(strip_ansi(result.output).split())


def test_launch_brings_a_machine_up_on_an_ended_run_waits_for_it_then_starts_it(
    machine: Dict[str, Any],
) -> None:
    # Ended; then coming up, twice; then idle on its new machine.
    machine["reads"] = [ENDED, COMING_UP, COMING_UP, {**COMING_UP, "restoring": False}]
    env = {**TEST_ENV, "HF_TOKEN": "hf", "GITHUB_TOKEN": "gh", "OTHER": "x", "COLUMNS": "2000"}
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=env)
    assert result.exit_code == 0, result.output
    # The run's secrets again, from the environment by name, and nothing else of it.
    assert machine["posts"] == [
        ("/pipelines/runs/run1/up", {"secrets": {"HF_TOKEN": "hf", "GITHUB_TOKEN": "gh"}}),
        ("/pipelines/runs/run1/control", {"control": {"type": "launch"}}),
    ]
    assert machine["slept"] == [5.0, 5.0]
    text = _flat(result)
    assert "Run run1 had ended: a machine is coming up on it." in text
    assert "Waiting for its machine to have the run's saved files" in text
    assert "Sent (control 7). The run starts again in a few seconds" in text
    # Never a value.
    assert "hf" not in text.replace("which", "") and "gh" not in text


def test_launch_names_the_secrets_that_are_missing_and_sends_nothing(
    machine: Dict[str, Any],
) -> None:
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env={**TEST_ENV, "HF_TOKEN": "hf"})
    assert result.exit_code == 1
    assert "set GITHUB_TOKEN in your environment" in _flat(result)
    assert machine["posts"] == []


# A run with one registered secret bound to it, and one given from its starter's environment.
BOUND = {
    **ENDED,
    "secret_bindings": [
        {"name": "HF_TOKEN", "source": "account", "secret_id": "s1", "environment_id": None}
    ],
}


@pytest.mark.parametrize(
    "command, endpoint, rest",
    [
        (["launch", "run1", "--hold"], "/pipelines/runs/run1/up", {}),
        (
            ["run", "--from", "run1", "--run-package"],
            "/pipelines/runs/run1/fork",
            {"run_package": True},
        ),
    ],
)
def test_a_registered_secret_is_left_to_the_platform(
    machine: Dict[str, Any], command: list, endpoint: str, rest: Dict[str, Any]
) -> None:
    machine["reads"] = [BOUND]
    # Not asked for when it isn't set here.
    env = {**TEST_ENV, "GITHUB_TOKEN": "gh"}
    result = runner.invoke(app, ["pipelines", *command], env=env)
    assert result.exit_code == 0, result.output
    # And not sent when it is: a value given inline would replace the registered one.
    result = runner.invoke(app, ["pipelines", *command], env={**env, "HF_TOKEN": "other"})
    assert result.exit_code == 0, result.output
    assert machine["posts"] == [(endpoint, {"secrets": {"GITHUB_TOKEN": "gh"}, **rest})] * 2


def test_a_run_with_registered_secrets_still_asks_for_the_others(machine: Dict[str, Any]) -> None:
    machine["reads"] = [BOUND]
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "set GITHUB_TOKEN in your environment: the run started with it" in _flat(result)
    assert machine["posts"] == []


def test_launch_with_hold_brings_the_machine_up_and_starts_nothing(
    machine: Dict[str, Any],
) -> None:
    machine["reads"] = [{**ENDED, "secret_names": []}]
    result = runner.invoke(
        app, ["pipelines", "launch", "run1", "--hold"], env={**TEST_ENV, "COLUMNS": "2000"}
    )
    assert result.exit_code == 0, result.output
    assert machine["posts"] == [("/pipelines/runs/run1/up", {"secrets": {}})]
    assert machine["slept"] == []
    text = _flat(result)
    assert "It waits there with nothing running" in text
    assert "Start it with: prime pipelines launch run1" in text


def test_launch_with_hold_leaves_a_run_that_has_a_machine_alone(machine: Dict[str, Any]) -> None:
    for run in (IDLE, COMING_UP, RUN):
        machine["reads"] = [run]
        result = runner.invoke(app, ["pipelines", "launch", "run1", "--hold"], env=TEST_ENV)
        assert result.exit_code == 0, result.output
        assert "has a machine already" in _flat(result)
    assert machine["posts"] == []


def test_launch_of_a_run_that_is_coming_up_waits_and_brings_no_second_machine(
    machine: Dict[str, Any],
) -> None:
    machine["reads"] = [COMING_UP, COMING_UP, {**COMING_UP, "restoring": False}]
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert machine["posts"] == [("/pipelines/runs/run1/control", {"control": {"type": "launch"}})]


def test_launch_says_why_no_machine_was_brought_up(machine: Dict[str, Any]) -> None:
    from prime_cli.client import APIError

    machine["reads"] = [{**ENDED, "secret_names": []}]
    machine["refuse"] = APIError("HTTP 409: This run has no saved folder to bring a machine up on")
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=TEST_ENV)
    assert result.exit_code == 1
    assert machine["posts"] == [("/pipelines/runs/run1/up", {"secrets": {}})]
    assert "no saved folder" in _flat(result)


def test_launch_says_when_the_machine_never_came_up(machine: Dict[str, Any]) -> None:
    failed = {**ENDED, "secret_names": [], "status": "FAILED", "error": "2 jobs held by an error"}
    machine["reads"] = [{**ENDED, "secret_names": []}, COMING_UP, failed]
    result = runner.invoke(
        app, ["pipelines", "launch", "run1"], env={**TEST_ENV, "COLUMNS": "2000"}
    )
    assert result.exit_code == 1
    text = _flat(result)
    assert "its machine didn't come up, and the run has ended again: 2 jobs held" in text
    # Nothing is launched.
    assert [endpoint for endpoint, _ in machine["posts"]] == ["/pipelines/runs/run1/up"]


def test_launch_starts_nothing_on_a_run_stopped_while_its_machine_came_up(
    machine: Dict[str, Any],
) -> None:
    machine["reads"] = [COMING_UP, COMING_UP, {**COMING_UP, "stopping": True}]
    result = runner.invoke(
        app, ["pipelines", "launch", "run1"], env={**TEST_ENV, "COLUMNS": "2000"}
    )
    assert result.exit_code == 1
    assert "the run was stopped while its machine came up: nothing is launched" in _flat(result)
    assert machine["posts"] == []


def test_launch_gives_up_waiting_and_says_how_to_look(
    machine: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    machine["reads"] = [COMING_UP]
    clock = iter(range(0, 100_000, 600))
    monkeypatch.setattr("prime_cli.commands.pipelines.time.monotonic", lambda: next(clock))
    result = runner.invoke(
        app, ["pipelines", "launch", "run1"], env={**TEST_ENV, "COLUMNS": "2000"}
    )
    assert result.exit_code == 1
    assert "its machine is still coming up; prime pipelines get run1" in _flat(result)
    assert machine["posts"] == []


def test_get_lists_a_runs_machines_and_how_long_they_may_still_be_up(
    review: Dict[str, Any],
) -> None:
    machines = [
        {
            "n": 1,
            "vm": "vm-1",
            "up_at": "2026-11-25T15:00:00Z",
            "down_at": "2026-11-25T17:05:00Z",
            "seconds": 7500,
            "cost": 0.375,
        },
        {"n": 3, "vm": "vm-2", "up_at": "2026-11-25T18:00:00Z", "seconds": 1800, "cost": 0.09},
    ]
    run = {**IDLE, "machines": machines, "machine_seconds_limit": 4 * 3600}
    text = _get(review, run)
    for expected in (
        "Machine 1: up 2026-11-25 15:00, down 2026-11-25 17:05 (2h 5m, $0.38 at list price, "
        "not billed)",
        # Counted in the order they came up, whatever the platform numbers them.
        "Machine 2: up 2026-11-25 18:00, up still (30m 0s, $0.09 at list price, not billed)",
        "Machine time: 2h 35m of 4h 0m",
    ):
        assert expected in text, text
    # With none left, it says what that means.
    text = _get(review, {**run, "machine_seconds_limit": 3600})
    assert "Machine time: 2h 35m of 1h 0m; none is brought up on it again" in text
    # A run from a platform that lists none reads as before.
    assert "Machine" not in _get(review, RUN)


def test_get_says_a_run_is_coming_up_and_which_run_a_fork_came_from(
    review: Dict[str, Any],
) -> None:
    text = _get(review, {**COMING_UP, "forked_from": "run0", "may_operate": False})
    assert "Run run1: RUNNING (coming up)" in text and "Forked from: run run0" in text
    assert "The person who started it can launch it then." in text
    assert "prime pipelines launch" not in text and "Idle:" not in text
    # The version each launch ran.
    assert "Launch 1 (with the run, version 0.2.0): succeeded" in text


def test_runs_lists_a_run_that_is_coming_up(monkeypatch: pytest.MonkeyPatch) -> None:
    found = {"runs": [COMING_UP], "total": 1, "page": 1, "per_page": 20}
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, endpoint, params=None, timeout=None: found
    )
    result = runner.invoke(app, ["pipelines", "runs"], env={**TEST_ENV, "COLUMNS": "2000"})
    assert result.exit_code == 0, result.output
    assert "COMING UP" in result.output


# -- a fork of a run, and a download of its files --------------------------------


def test_run_from_forks_the_run_with_its_secrets_from_the_environment(
    machine: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "prime_cli.client.APIClient.post",
        lambda self, endpoint, json=None, timeout=None: (
            machine["posts"].append((endpoint, json))
            or {**COMING_UP, "id": "fork1", "forked_from": "run1"}
        ),
    )
    # Your own run: its names are the ones you gave it, so they are shown and not asked about.
    machine["reads"] = [ENDED]
    env = {**TEST_ENV, "HF_TOKEN": "mine", "GITHUB_TOKEN": "also mine", "COLUMNS": "2000"}
    result = runner.invoke(app, ["pipelines", "run", "--from", "run1", "--run-package"], env=env)
    assert result.exit_code == 0, result.output
    assert "The fork takes from your environment: HF_TOKEN, GITHUB_TOKEN" in _flat(result)
    assert machine["posts"] == [
        (
            "/pipelines/runs/run1/fork",
            {"secrets": {"HF_TOKEN": "mine", "GITHUB_TOKEN": "also mine"}, "run_package": True},
        )
    ]
    text = _flat(result)
    assert "Run fork1: RUNNING (coming up)" in text and "Forked from: run run1" in text
    assert "Follow it with: prime pipelines get fork1" in text


def test_run_from_asks_for_the_agreement_a_team_run_needs_once(
    machine: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from prime_cli.client import APIError

    machine["reads"] = [{**ENDED, "secret_names": []}]

    def post(
        self: Any, endpoint: str, json: Optional[Dict[str, Any]] = None, timeout: Any = None
    ) -> Dict[str, Any]:
        machine["posts"].append((endpoint, json))
        if len(machine["posts"]) == 1:
            raise APIError("HTTP 422: A team pipeline runs its package's code. run_package.")
        return {**COMING_UP, "id": "fork1"}

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    result = runner.invoke(app, ["pipelines", "run", "--from", "run1"], input="y\n", env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert "Agree, and fork the run?" in result.output
    assert [body["run_package"] for _, body in machine["posts"]] == [False, True]
    assert all(endpoint == "/pipelines/runs/run1/fork" for endpoint, _ in machine["posts"])


FORK = ["pipelines", "run", "--from", "run1"]
SECRETS = {"HF_TOKEN": "hf-value", "GITHUB_TOKEN": "gh-value"}
FORK_ENV = {**TEST_ENV, **SECRETS, "COLUMNS": "2000"}


@pytest.fixture
def teammates(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """The platform, with an ended run a teammate started: a fork is refused without the
    agreement a team run needs, before its secrets are looked at. `team_id` None makes the
    pipeline a personal one, which needs none."""
    calls: Dict[str, Any] = {
        "posts": [],
        "run": {**ENDED, "may_operate": False},
        "pipeline": {"id": "p1", "name": "triage", "team_id": TEAM},
    }

    def post(
        self: Any, endpoint: str, json: Optional[Dict[str, Any]] = None, timeout: Any = None
    ) -> Dict[str, Any]:
        from prime_cli.client import APIError

        body = json or {}
        calls["posts"].append((endpoint, body))
        if calls["pipeline"].get("team_id", TEAM) and not body["run_package"]:
            raise APIError("HTTP 422: A team pipeline runs its package's code. run_package.")
        assert set(body["secrets"]) == set(calls["run"]["secret_names"])
        return {**COMING_UP, "id": "fork1", "forked_from": "run1"}

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get",
        lambda self, endpoint, params=None, timeout=None: (
            calls["run"] if endpoint == "/pipelines/runs/run1" else calls["pipeline"]
        ),
    )
    return calls


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Someone at a terminal, whose answers the test runner's input is."""
    monkeypatch.setattr("prime_cli.commands.pipelines._can_ask", lambda: True)


def _sent(calls: Dict[str, Any]) -> list:
    return [(body["run_package"], body["secrets"]) for _, body in calls["posts"]]


@pytest.mark.parametrize("extra", [[], ["--run-package"]])
@pytest.mark.parametrize("answer", ["n\n", ""])
@pytest.mark.usefixtures("terminal")
def test_a_fork_of_someone_elses_run_sends_nothing_until_its_secrets_are_agreed_to(
    teammates: Dict[str, Any], extra: list, answer: str
) -> None:
    result = runner.invoke(app, [*FORK, *extra], input=answer, env=FORK_ENV)
    text = _flat(result)
    assert "The fork takes from your environment: HF_TOKEN, GITHUB_TOKEN" in text
    assert "Give the fork your HF_TOKEN, GITHUB_TOKEN?" in text
    assert "pass --secret HF_TOKEN --secret GITHUB_TOKEN" in text
    assert "-value" not in text
    assert teammates["posts"] == []


@pytest.mark.usefixtures("terminal")
def test_a_fork_not_agreed_to_was_never_sent_a_secret(teammates: Dict[str, Any]) -> None:
    result = runner.invoke(app, FORK, input="y\nn\n", env=FORK_ENV)
    assert result.exit_code == 0, result.output
    assert "Agree, and fork the run?" in result.output and "Cancelled." in result.output
    assert _sent(teammates) == [(False, {})]


@pytest.mark.usefixtures("terminal")
def test_a_fork_agreed_to_is_sent_the_secrets_after_the_agreement(
    teammates: Dict[str, Any],
) -> None:
    result = runner.invoke(app, FORK, input="y\ny\n", env=FORK_ENV)
    assert result.exit_code == 0, result.output
    assert _sent(teammates) == [(False, {}), (True, SECRETS)]


def test_a_fork_of_your_own_team_run_sends_no_secret_before_the_agreement(
    teammates: Dict[str, Any],
) -> None:
    teammates["run"] = {**ENDED, "may_operate": True}
    result = runner.invoke(app, FORK, input="n\n", env=FORK_ENV)
    assert result.exit_code == 0, result.output
    assert "Give the fork" not in result.output
    assert _sent(teammates) == [(False, {})]


def test_a_fork_of_a_personal_run_is_sent_its_secrets_at_once(teammates: Dict[str, Any]) -> None:
    teammates["run"] = {**ENDED, "may_operate": True}
    teammates["pipeline"]["team_id"] = None
    result = runner.invoke(app, FORK, env=FORK_ENV)
    assert result.exit_code == 0, result.output
    assert _sent(teammates) == [(False, SECRETS)]


@pytest.mark.usefixtures("terminal")
def test_a_fork_withholds_secrets_when_the_platform_does_not_say_whose_the_run_is(
    teammates: Dict[str, Any],
) -> None:
    del teammates["run"]["may_operate"]
    del teammates["pipeline"]["team_id"]
    result = runner.invoke(app, FORK, input="y\nn\n", env=FORK_ENV)
    assert "Give the fork your HF_TOKEN, GITHUB_TOKEN?" in _flat(result)
    assert _sent(teammates) == [(False, {})]


def test_naming_each_secret_agrees_to_it_without_being_asked(teammates: Dict[str, Any]) -> None:
    named = ["--secret", "HF_TOKEN", "--secret", "GITHUB_TOKEN"]
    result = runner.invoke(app, [*FORK, "--run-package", *named, "-o", "json"], env=FORK_ENV)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == "fork1"
    assert _sent(teammates) == [(True, SECRETS)]


@pytest.mark.usefixtures("terminal")
def test_naming_some_secrets_still_asks_about_the_others(teammates: Dict[str, Any]) -> None:
    command = [*FORK, "--run-package", "--secret", "HF_TOKEN"]
    result = runner.invoke(app, command, input="n\n", env=FORK_ENV)
    assert "Give the fork your GITHUB_TOKEN?" in _flat(result)
    assert teammates["posts"] == []


@pytest.mark.parametrize(
    "named, missing",
    [
        ([], "--secret HF_TOKEN --secret GITHUB_TOKEN"),
        (["--secret", "HF_TOKEN"], "--secret GITHUB_TOKEN"),
    ],
)
@pytest.mark.parametrize("extra", [[], ["--run-package"], ["--run-package", "-o", "json"]])
def test_a_piped_yes_does_not_agree_to_secrets_a_script_did_not_name(
    teammates: Dict[str, Any], named: list, missing: str, extra: list
) -> None:
    result = runner.invoke(app, [*FORK, *extra, *named], input="y\ny\n", env=FORK_ENV)
    assert result.exit_code == 1
    text = _flat(result)
    assert text.endswith(f"To give the fork these secrets, add {missing}")
    assert "Give the fork your" not in text and "-value" not in text
    assert teammates["posts"] == []
    if "json" in extra:
        assert result.stdout == ""


def test_a_fork_refuses_a_secret_the_run_did_not_start_with(teammates: Dict[str, Any]) -> None:
    env = {**FORK_ENV, "OTHER": "x"}
    result = runner.invoke(app, [*FORK, "--secret", "OTHER"], env=env)
    assert result.exit_code == 1
    assert "only the secrets the run started with (HF_TOKEN, GITHUB_TOKEN)" in _flat(result)
    assert teammates["posts"] == []


def test_launch_of_someone_elses_ended_run_sends_no_secret(teammates: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "launch", "run1"], env=FORK_ENV)
    assert result.exit_code == 1
    text = _flat(result)
    assert "only the person who started this run can launch it again" in text
    assert "prime pipelines run --from run1" in text
    assert teammates["posts"] == []


@pytest.mark.parametrize("said", [{}, {"may_operate": None}])
@pytest.mark.parametrize("hold", [[], ["--hold"]])
def test_launch_sends_no_secret_when_the_platform_does_not_say_whose_the_run_is(
    teammates: Dict[str, Any], said: Dict[str, Any], hold: list
) -> None:
    del teammates["run"]["may_operate"]
    teammates["run"] |= said
    result = runner.invoke(app, ["pipelines", "launch", "run1", *hold], env=FORK_ENV)
    assert result.exit_code == 1
    text = _flat(result)
    assert "didn't say whether you started this run" in text
    assert "HF_TOKEN, GITHUB_TOKEN" in text and "-value" not in text
    assert teammates["posts"] == []


def test_get_names_the_secrets_a_run_started_with(review: Dict[str, Any]) -> None:
    assert "Secrets: HF_TOKEN (registered), GITHUB_TOKEN" in _get(review, BOUND)
    assert "Secrets:" not in _get(review, RUN)


@pytest.mark.parametrize(
    "extra",
    [
        ["acme/triage"],
        ["--launch", "launch.toml"],
        ["--name", "n"],
        ["--allow-host", "example.com"],
        ["--spend-limit", "5"],
    ],
)
def test_run_from_takes_nothing_a_fork_gets_from_the_run(
    machine: Dict[str, Any], extra: list
) -> None:
    result = runner.invoke(app, ["pipelines", "run", "--from", "run1", *extra], env=TEST_ENV)
    assert result.exit_code == 1
    assert "--from forks a run as it is" in _flat(result)
    assert machine["posts"] == [] and machine["gets"] == []


def test_run_with_nothing_to_run_says_what_it_takes(machine: Dict[str, Any]) -> None:
    result = runner.invoke(app, ["pipelines", "run"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "or a run to fork with --from" in _flat(result)


class _Download:
    """A streamed answer of `chunks`, or one with `status`."""

    def __init__(self, chunks: list, status: int = 200) -> None:
        self._chunks, self.status_code = chunks, status

    def __enter__(self) -> "_Download":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def raise_for_status(self) -> None:
        import httpx

        if self.status_code >= 400:
            request = httpx.Request("GET", "https://storage.test/signed?X-Goog-Signature=secret")
            raise httpx.HTTPStatusError(
                "refused", request=request, response=httpx.Response(self.status_code)
            )

    def iter_bytes(self) -> Any:
        yield from self._chunks


SNAPSHOT = {
    "url": "https://storage.test/signed?X-Goog-Signature=secret",
    "filename": "pipeline-run-run1.tar.gz",
    "bytes": 6,
    "saved_at": "2026-12-01T10:00:00Z",
    "expires_in": 60,
}


@pytest.fixture
def storage(machine: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    machine["snapshot"] = SNAPSHOT
    machine["fetched"] = []
    machine["download"] = _Download([b"abc", b"def"])

    def stream(method: str, url: str, **how: Any) -> _Download:
        machine["fetched"].append((method, url, how))
        return machine["download"]

    monkeypatch.setattr("prime_cli.commands.pipelines.httpx.stream", stream)
    return machine


def test_outputs_all_saves_everything_the_run_saved_under_the_platforms_name(
    storage: Dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--all"], env={**TEST_ENV, "COLUMNS": "2000"}
    )
    assert result.exit_code == 0, result.output
    assert storage["gets"] == ["/pipelines/runs/run1/snapshot"]
    saved = tmp_path / "pipeline-run-run1.tar.gz"
    assert saved.read_bytes() == b"abcdef"
    # The link is fetched as it is, with none of the CLI's own headers, and followed nowhere.
    ((method, url, how),) = storage["fetched"]
    assert (method, url) == ("GET", SNAPSHOT["url"])
    assert how["follow_redirects"] is False and "headers" not in how
    text = _flat(result)
    assert "Saved pipeline-run-run1.tar.gz (6 bytes, saved 2026-12-01 10:00 UTC)" in text
    assert "Unpack it with: tar -xzf pipeline-run-run1.tar.gz" in text
    # Nothing partial is left beside it.
    assert [path.name for path in tmp_path.iterdir()] == ["pipeline-run-run1.tar.gz"]


def test_outputs_all_saves_into_the_folder_it_is_given(
    storage: Dict[str, Any], tmp_path: Any
) -> None:
    folder = tmp_path / "runs" / "today"
    args = ["pipelines", "outputs", "run1", "--all", "--dir", str(folder)]
    result = runner.invoke(app, args, env=TEST_ENV)
    assert result.exit_code == 0, result.output
    saved = folder / "pipeline-run-run1.tar.gz"
    assert saved.read_bytes() == b"abcdef"
    # A complete download replaces what was there.
    saved.write_bytes(b"old")
    assert runner.invoke(app, args, env=TEST_ENV).exit_code == 0
    assert saved.read_bytes() == b"abcdef"
    # The run's outputs themselves are not fetched with it.
    assert storage["gets"] == ["/pipelines/runs/run1/snapshot"] * 2


def test_outputs_all_keeps_what_was_there_when_the_download_fails_and_never_shows_the_link(
    storage: Dict[str, Any], tmp_path: Any
) -> None:
    there = tmp_path / "pipeline-run-run1.tar.gz"
    there.write_bytes(b"old")
    storage["download"] = _Download([], status=403)
    result = runner.invoke(
        app, ["pipelines", "outputs", "run1", "--all", "--dir", str(tmp_path)], env=TEST_ENV
    )
    assert result.exit_code == 1
    text = _flat(result)
    assert "downloading the run's files: HTTP 403" in text
    assert "storage.test" not in text and "secret" not in text
    assert there.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["pipeline-run-run1.tar.gz"]


@pytest.mark.parametrize(
    ("download", "problem"),
    [
        # Cut short, with a status that says all is well.
        (_Download([b"abc"]), "got 3 of 6 bytes; try again"),
        (_Download([b"abc", b"def", b"more"]), "got 10 of 6 bytes; try again"),
        # Part of the file, or no file.
        (_Download([b"abcdef"], status=206), "HTTP 206"),
        (_Download([], status=204), "HTTP 204"),
    ],
)
def test_outputs_all_keeps_what_was_there_unless_the_whole_file_came(
    storage: Dict[str, Any], tmp_path: Any, download: Any, problem: str
) -> None:
    there = tmp_path / "pipeline-run-run1.tar.gz"
    there.write_bytes(b"old")
    storage["download"] = download
    result = runner.invoke(
        app,
        ["pipelines", "outputs", "run1", "--all", "--dir", str(tmp_path)],
        env={**TEST_ENV, "COLUMNS": "2000"},
    )
    assert result.exit_code == 1
    assert f"downloading the run's files: {problem}" in _flat(result)
    assert there.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["pipeline-run-run1.tar.gz"]


@pytest.mark.parametrize(
    "given",
    [
        {**SNAPSHOT, "url": "http://storage.test/signed"},
        {**SNAPSHOT, "filename": "../../.ssh/authorized_keys"},
        {**SNAPSHOT, "filename": "run.sh"},
        {},
    ],
)
def test_outputs_all_saves_nothing_it_wasnt_given_as_a_download(
    storage: Dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch, given: dict
) -> None:
    monkeypatch.chdir(tmp_path)
    storage["snapshot"] = given
    result = runner.invoke(app, ["pipelines", "outputs", "run1", "--all"], env=TEST_ENV)
    assert result.exit_code == 1
    assert "gave no download this command can save" in _flat(result)
    assert storage["fetched"] == [] and list(tmp_path.iterdir()) == []


def test_outputs_all_says_a_run_has_no_saved_files_yet(
    machine: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from prime_cli.client import APIError

    def get(self: Any, endpoint: str, params: Any = None, timeout: Any = None) -> Any:
        raise APIError("HTTP 404: This run has no saved folder yet")

    monkeypatch.setattr("prime_cli.client.APIClient.get", get)
    result = runner.invoke(app, ["pipelines", "outputs", "run1", "--all"], env=TEST_ENV)
    assert result.exit_code == 1 and "no saved folder yet" in _flat(result)

"""`prime pipelines push` against the fake Hub (the `hub` fixture)."""

import json
from pathlib import Path

import pytest
from fake_hub import FakeHub, write_wheel
from prime_cli.commands import pipelines as pipelines_command
from prime_cli.main import app
from prime_cli.utils import strip_ansi
from typer.testing import CliRunner

runner = CliRunner()


@pytest.fixture
def pipeline(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "pipeline"
    (root / "math_loop").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "math-loop"\nversion = "1.0.0"\ndescription = "Loop"\n'
        'dependencies = ["verifiers>=0.2.0"]\n'
    )
    (root / "math_loop" / "__init__.py").write_text(
        "import verifiers.v1 as vf\n\n"
        "class LoopTaskset(vf.Taskset):\n    pass\n\n"
        '__all__ = ["LoopTaskset", "Loop"]\n'
    )

    def build(package_dir: Path) -> Path:
        return write_wheel(package_dir / "dist", "math-loop", "1.0.0", ["verifiers>=0.2.0"])

    monkeypatch.setattr(pipelines_command, "build_wheel", build)
    return root


def _push(*args: str):
    return runner.invoke(
        app,
        ["pipelines", "push", *args],
        env={"COLUMNS": "200", "PRIME_DISABLE_VERSION_CHECK": "1"},
    )


def test_push_declares_a_pipeline_and_prints_the_reference(hub: FakeHub, pipeline):
    result = _push("--path", str(pipeline))

    output = strip_ansi(result.output)
    assert result.exit_code == 0, output
    assert "Pushed alice/math-loop@1.0.0" in output
    assert "prime pipelines run alice/math-loop@1.0.0" in output
    (release,) = hub.releases
    assert release["components"] == [
        {"kind": "taskset", "name": "LoopTaskset"},
        {"kind": "pipeline"},
    ]
    assert release["metadata"] == {"description": "Loop", "requires_dist": ["verifiers>=0.2.0"]}
    assert {a["type"] for a in release["artifacts"]} == {"source", "wheel"}
    create = next(c for c in hub.calls if c[:2] == ("POST", "/api/v1/hub/packages"))
    assert create[2] == {"owner": "alice", "name": "math-loop", "description": "Loop"}


def test_push_json(hub: FakeHub, pipeline):
    result = _push("--path", str(pipeline), "--team", "research", "--output", "json")

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["reference"] == "research/math-loop@1.0.0"
    assert data["created_package"] is True
    assert [c["kind"] for c in data["components"]] == ["taskset", "pipeline"]


def test_a_published_version_is_refused(hub: FakeHub, pipeline):
    hub.release_error = (409, "version_exists", "1.0.0 is already published")

    result = _push("--path", str(pipeline))

    output = strip_ansi(result.output)
    assert result.exit_code == 1
    assert "1.0.0 is already published (version_exists)" in output
    assert "Bump the version in pyproject.toml." in output
    assert "--auto-bump" not in output


@pytest.mark.parametrize("requirement", ["verifiers<0.2.0", "verifiers"])
def test_a_verifiers_v0_package_is_refused_before_anything_is_sent(
    hub: FakeHub, pipeline, monkeypatch, requirement
):
    def build(package_dir: Path) -> Path:
        return write_wheel(package_dir / "dist", "math-loop", "1.0.0", [requirement])

    monkeypatch.setattr(pipelines_command, "build_wheel", build)
    result = _push("--path", str(pipeline))

    output = strip_ansi(result.output)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), output
    assert "verifiers v0" in output and requirement in output and "verifiers>=0.2.0" in output
    assert not hub.releases and not hub.calls


def test_a_team_id_is_refused_where_a_team_slug_is_taken(hub: FakeHub, pipeline):
    result = _push("--path", str(pipeline), "--team", "c" + "t" * 24)

    output = strip_ansi(result.output)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), output
    assert "--team takes a team slug here" in output and "prime teams list" in output
    assert not hub.releases and not hub.calls


def test_a_team_is_not_checked_when_an_owner_is_given(hub: FakeHub, pipeline):
    result = _push("--path", str(pipeline), "--owner", "alice", "--team", "c" + "t" * 24)

    output = strip_ansi(result.output)
    assert result.exit_code == 0, output
    assert "Pushed alice/math-loop@1.0.0" in output


def test_a_folder_without_a_project_is_refused(hub: FakeHub, tmp_path):
    result = _push("--path", str(tmp_path))

    assert result.exit_code == 1
    assert "pyproject.toml" in strip_ansi(result.output)
    assert hub.calls == []


def test_a_project_that_is_not_a_table_is_refused(hub: FakeHub, tmp_path):
    (tmp_path / "pyproject.toml").write_text('project = "math-loop"\n')

    result = _push("--path", str(tmp_path))

    assert result.exit_code == 1
    assert "needs [project] name and version" in strip_ansi(result.output)
    assert hub.calls == []


def test_json_stays_clean_when_a_username_is_chosen_first(hub: FakeHub, pipeline):
    hub.slug = None

    result = runner.invoke(
        app,
        ["pipelines", "push", "--path", str(pipeline), "--output", "json"],
        input="bob\n",
        env={"COLUMNS": "200", "PRIME_DISABLE_VERSION_CHECK": "1"},
    )

    assert result.exit_code == 0, result.output
    # CliRunner echoes the typed answer onto stdout, as a terminal shows typing; the
    # prompt and the messages around it go to stderr.
    echoed, document = result.stdout.split("\n", 1)
    assert echoed.strip() == "bob"
    assert json.loads(document)["reference"] == "bob/math-loop@1.0.0"
    assert "Enter your desired username" in result.stderr
    assert "Username set to bob" in result.stderr


def _wheel_with_files(dist: Path, distribution: str, version: str, files: dict[str, bytes]) -> Path:
    import zipfile

    wheel = write_wheel(dist, distribution, version, ["verifiers>=0.2.0"])
    with zipfile.ZipFile(wheel, "a") as archive:
        for rel, content in files.items():
            archive.writestr(rel, content)
    return wheel


def test_push_refuses_wheel_with_dotfile_missing_from_source_archive(
    hub: FakeHub, pipeline, monkeypatch
):
    init_bytes = (pipeline / "math_loop" / "__init__.py").read_bytes()
    (pipeline / "math_loop" / ".dockerignore").write_text("*.pyc\n")

    def build(package_dir: Path) -> Path:
        return _wheel_with_files(
            package_dir / "dist",
            "math-loop",
            "1.0.0",
            {
                "math_loop/__init__.py": init_bytes,
                "math_loop/.dockerignore": b"*.pyc\n",
            },
        )

    monkeypatch.setattr(pipelines_command, "build_wheel", build)
    result = _push("--path", str(pipeline))

    output = strip_ansi(result.output)
    assert result.exit_code == 1
    assert ".dockerignore" in output
    assert 'exclude = ["**/.*"]' in output
    assert "code: null" in output
    assert hub.calls == [] and hub.releases == []


def test_push_refuses_extra_source_files_beside_wheel_modules(hub: FakeHub, pipeline, monkeypatch):
    init_bytes = (pipeline / "math_loop" / "__init__.py").read_bytes()
    (pipeline / "math_loop" / "extra.py").write_text("x = 1\n")

    def build(package_dir: Path) -> Path:
        return _wheel_with_files(
            package_dir / "dist",
            "math-loop",
            "1.0.0",
            {"math_loop/__init__.py": init_bytes},
        )

    monkeypatch.setattr(pipelines_command, "build_wheel", build)
    result = _push("--path", str(pipeline))

    output = strip_ansi(result.output)
    assert result.exit_code == 1
    assert "math_loop/extra.py" in output
    assert hub.calls == [] and hub.releases == []


def test_push_succeeds_on_matching_wheel_and_emits_ui_preflight_warnings(
    hub: FakeHub, pipeline, monkeypatch
):
    ui_dir = pipeline / "math_loop" / "ui"
    ui_dir.mkdir()
    ui_html = ui_dir / "index.html"
    ui_html.write_text('<form><button type="submit">Go</button></form>\n')
    ui_js = ui_dir / "app.js"
    ui_js.write_text('fetch("/api/local"); window.open("/x");\n')
    init_bytes = (pipeline / "math_loop" / "__init__.py").read_bytes()

    def build(package_dir: Path) -> Path:
        return _wheel_with_files(
            package_dir / "dist",
            "math-loop",
            "1.0.0",
            {
                "math_loop/__init__.py": init_bytes,
                "math_loop/ui/index.html": ui_html.read_bytes(),
                "math_loop/ui/app.js": ui_js.read_bytes(),
            },
        )

    monkeypatch.setattr(pipelines_command, "build_wheel", build)
    result = _push("--path", str(pipeline))

    output = strip_ansi(result.output)
    assert result.exit_code == 0, output
    assert "Preflight warning:" in output
    assert "math_loop/ui/index.html" in output
    assert "math_loop/ui/app.js" in output
    assert "Pushed alice/math-loop@1.0.0" in output

    # JSON output stays strictly valid JSON without warning noise.
    hub.releases.clear()
    json_result = _push("--path", str(pipeline), "--output", "json")
    assert json_result.exit_code == 0, json_result.output
    assert json.loads(json_result.stdout)["reference"] == "alice/math-loop@1.0.0"

"""Tests for APR-466 (1-step Push->Run) and APR-467 (full `prime pipelines` CLI parity
with --output json and --plain across the 5-step pipeline lifecycle)."""

import io
import json
import subprocess
import tarfile
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fake_hub import FakeHub, write_wheel
from prime_cli.commands import pipelines as pipelines_command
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
TEAM = "c" + "t" * 24

SAMPLE_RUN: Dict[str, Any] = {
    "id": "run42",
    "pipeline_id": "pipe1",
    "version": "b" * 64,
    "package": "alice/math-loop@1.0.0",
    "status": "RUNNING",
    "error": None,
    "stopped": False,
    "idle": False,
    "restoring": False,
    "network": {"allow": ["api.github.com"]},
    "outputs": [
        {"node": "report", "name": "summary.md", "bytes": 5},
        {"node": "eval", "name": "scores.json", "bytes": 4},
    ],
    "secret_names": ["GITHUB_TOKEN"],
    "state": {
        "jobs": {"ready": 1, "held": 1, "terminal": 2},
        "stages": {"review": {"held": 1}, "scout": {"terminal": 2}},
        "waiting_on_people": [
            {"job": "job-1", "stage": "review", "reason": "Approve?", "by": "review"}
        ],
        "failures": [],
    },
    "created_at": "2026-12-08T00:00:00Z",
}


def _make_local_pipeline(root: Path, *, name: str = "math-loop", version: str = "0.1.0") -> Path:
    pkg_dir = name.replace("-", "_")
    (root / pkg_dir).mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n'
        'description = "Demo pipeline"\n'
        'dependencies = ["verifiers>=0.2.0"]\n',
        encoding="utf-8",
    )
    (root / pkg_dir / "__init__.py").write_text(
        "import verifiers.v1 as vf\n\n"
        "class DemoTaskset(vf.Taskset):\n    pass\n\n"
        '__all__ = ["DemoTaskset"]\n',
        encoding="utf-8",
    )
    return root


def _make_snapshot_tar_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _install_dynamic_build_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake build_wheel that reads the package's current pyproject.toml version."""

    def build(package_dir: Path) -> Path:
        with (package_dir / "pyproject.toml").open("rb") as f:
            proj = tomllib.load(f)["project"]
        return write_wheel(
            package_dir / "dist",
            str(proj["name"]),
            str(proj["version"]),
            ["verifiers>=0.2.0"],
        )

    monkeypatch.setattr(pipelines_command, "build_wheel", build)


@pytest.fixture
def fake_snapshot_stream(monkeypatch: pytest.MonkeyPatch):
    """Install a controllable fake snapshot tar.gz download."""
    state: Dict[str, Any] = {"bytes": b"", "meta": None}

    def set_snapshot(files: Dict[str, bytes], *, filename: str = "run42.tar.gz") -> bytes:
        data = _make_snapshot_tar_bytes(files)
        state["bytes"] = data
        state["meta"] = {
            "url": "https://storage.example/signed-snap",
            "filename": filename,
            "bytes": len(data),
            "saved_at": "2026-12-08T01:02:00Z",
            "expires_in": 60,
        }
        return data

    @contextmanager
    def stream(method: str, url: str, timeout: Any = None, follow_redirects: bool = False):
        class _Resp:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self):
                yield state["bytes"]

        yield _Resp()

    monkeypatch.setattr(pipelines_command.httpx, "stream", stream)
    return state, set_snapshot


# --- APR-466: 1-step Push -> Run (`up`, `run .`, `push --auto-bump` / `--dev`) ---


def test_push_auto_bump_updates_pyproject_and_pushes(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _make_local_pipeline(tmp_path / "pkg", version="0.1.2")
    _install_dynamic_build_wheel(monkeypatch)

    result = runner.invoke(
        app,
        ["pipelines", "push", "--path", str(pkg), "--auto-bump", "--output", "json"],
        env=TEST_ENV,
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["reference"] == "alice/math-loop@0.1.3"
    assert data["version"] == "0.1.3"
    assert data["ephemeral_dev"] is False
    # pyproject.toml on disk was bumped to 0.1.3
    assert tomllib.loads((pkg / "pyproject.toml").read_text())["project"]["version"] == "0.1.3"


def test_push_dev_keeps_pyproject_clean(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _make_local_pipeline(tmp_path / "pkg", version="0.1.0")
    _install_dynamic_build_wheel(monkeypatch)

    result = runner.invoke(
        app,
        ["pipelines", "push", "--path", str(pkg), "--dev", "--output", "json"],
        env=TEST_ENV,
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["version"].startswith("0.1.0.dev")
    assert data["ephemeral_dev"] is True
    # Local pyproject.toml remains untouched
    assert tomllib.loads((pkg / "pyproject.toml").read_text())["project"]["version"] == "0.1.0"


def test_up_one_step_push_and_run_with_launch_options(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _make_local_pipeline(tmp_path / "pkg", version="0.1.0")
    _install_dynamic_build_wheel(monkeypatch)
    submitted: List[tuple] = []

    orig_handle = hub.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/pipelines/runs" and request.method == "POST":
            body = json.loads(request.content)
            submitted.append((request.url.path, body))
            return httpx.Response(200, json={**SAMPLE_RUN, "package": body["package"]})
        return orig_handle(request)

    monkeypatch.setattr(hub, "handle", handle)
    # Rebind APIClient transport to use the wrapped handle
    from prime_cli.core.client import APIClient

    orig_init = APIClient.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)

    result = runner.invoke(
        app,
        [
            "pipelines",
            "up",
            str(pkg),
            "--start-idle",
            "--vm-tier",
            "large",
            "--ram",
            "32",
            "--secret-ref",
            "OPENAI_API_KEY",
            "--volume",
            "vol_1:/mnt/data",
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["id"] == "run42"
    assert data["package"] == "alice/math-loop@0.1.0"
    assert data["pushed"]["reference"] == "alice/math-loop@0.1.0"
    assert len(submitted) == 1
    _, body = submitted[0]
    assert body["start_idle"] is True
    assert body["vm_tier"] == "large"
    assert body["ram_gb"] == 32
    assert body["secret_refs"] == ["OPENAI_API_KEY"]
    assert body["volumes"] == ["vol_1:/mnt/data"]


def test_run_dot_auto_falls_back_to_ephemeral_dev_on_version_exists(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _make_local_pipeline(tmp_path / "pkg", version="0.1.0")
    _install_dynamic_build_wheel(monkeypatch)
    monkeypatch.chdir(pkg)
    submitted: List[dict] = []
    seen_versions: List[str] = []

    orig_handle = hub.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/releases") and request.method == "POST":
            body = json.loads(request.content)
            seen_versions.append(body["version"])
            if body["version"] == "0.1.0":
                return httpx.Response(
                    409,
                    json={
                        "error": {
                            "code": "version_exists",
                            "message": "0.1.0 already exists",
                            "details": {},
                        }
                    },
                )
        if request.url.path == "/api/v1/pipelines/runs" and request.method == "POST":
            body = json.loads(request.content)
            submitted.append(body)
            return httpx.Response(200, json={**SAMPLE_RUN, "package": body["package"]})
        return orig_handle(request)

    from prime_cli.core.client import APIClient

    orig_init = APIClient.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)

    result = runner.invoke(app, ["pipelines", "run", ".", "--output", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert seen_versions[0] == "0.1.0"
    assert seen_versions[1].startswith("0.1.0.dev")
    assert data["pushed"]["ephemeral_dev"] is True
    assert data["package"].startswith("alice/math-loop@0.1.0.dev")
    # Local pyproject.toml still says 0.1.0
    assert tomllib.loads((pkg / "pyproject.toml").read_text())["project"]["version"] == "0.1.0"


# --- APR-467 Step 2: Live inspection, steer, apply, pools, set, drain, relaunch ---


def test_live_lifecycle_commands_json_and_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[tuple] = []

    def post(self: Any, endpoint: str, json: Optional[Dict[str, Any]] = None, timeout: Any = None):
        calls.append(("POST", endpoint, json))
        if endpoint.endswith("/board/call"):
            method = (json or {}).get("method")
            if method == "poolsShow":
                return {"result": {"eval": 2, "synth": 4}}
            return {"result": {"ok": True, "method": method, "args": (json or {}).get("args")}}
        if endpoint.endswith("/control"):
            return {"seq": 9}
        return SAMPLE_RUN

    def get(self: Any, endpoint: str, params: Any = None, timeout: Any = None):
        calls.append(("GET", endpoint, params))
        if endpoint.endswith("/board/calls"):
            return {"inspect": "read", "steer": "operate", "pools": "operate", "relaunch": "host"}
        if endpoint.endswith("/board/relaunch-status"):
            return {"seq": 9, "status": "completed"}
        return SAMPLE_RUN

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    monkeypatch.setattr("prime_cli.client.APIClient.get", get)

    # inspect --calls
    r = runner.invoke(
        app, ["pipelines", "inspect", "run42", "--calls", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["calls"]["steer"] == "operate"

    # inspect --job
    r = runner.invoke(
        app, ["pipelines", "inspect", "run42", "--job", "j1", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["method"] == "job"
    assert calls[-1] == (
        "POST",
        "/pipelines/runs/run42/board/call",
        {"method": "job", "args": ["j1"]},
    )

    # call generic
    r = runner.invoke(
        app,
        ["pipelines", "call", "run42", "cost", "--arg", '{"limit":5}', "--output", "json"],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert calls[-1] == (
        "POST",
        "/pipelines/runs/run42/board/call",
        {"method": "cost", "args": [{"limit": 5}]},
    )

    # steer
    r = runner.invoke(
        app,
        [
            "pipelines",
            "steer",
            "run42",
            "--job",
            "j1",
            "-m",
            "focus on algebra",
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert calls[-1][2] == {
        "method": "steer",
        "args": [{"job": "j1", "message": "focus on algebra"}],
    }

    # apply
    r = runner.invoke(
        app,
        [
            "pipelines",
            "apply",
            "run42",
            "--job",
            "j1",
            "--patch",
            '{"score": 1}',
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert calls[-1][2] == {"method": "apply", "args": ["j1", {"score": 1}]}

    # pools show (plain) & pools override (json)
    r = runner.invoke(app, ["pipelines", "--plain", "pools", "run42"], env=TEST_ENV)
    assert r.exit_code == 0, r.output
    assert "eval" in r.output and "synth" in r.output

    r = runner.invoke(
        app,
        ["pipelines", "pools", "run42", "--set", "eval=8", "--set", "synth=0", "--output", "json"],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["overrides"] == {"eval": 8, "synth": 0}
    assert calls[-1][2] == {"method": "pools", "args": [{"eval": 8, "synth": 0}]}

    # set settings (auto-prefixes flow.) + --wait
    r = runner.invoke(
        app,
        [
            "pipelines",
            "set",
            "run42",
            "max_steps=50",
            "flow.lr=0.001",
            "--wait",
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    set_data = json.loads(r.stdout)
    assert set_data["seq"] == 9
    assert set_data["settings"] == {"flow.max_steps": "50", "flow.lr": "0.001"}
    assert set_data["status"] == {"seq": 9, "status": "completed"}

    # relaunch
    r = runner.invoke(
        app,
        ["pipelines", "relaunch", "run42", "--set", "flow.batch=16", "--output", "json"],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["settings"] == {"flow.batch": "16"}

    # drain
    r = runner.invoke(
        app, ["pipelines", "drain", "run42", "--yes", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout) == {"run_id": "run42", "seq": 9, "control": "drain"}

    # reply --output json
    r = runner.invoke(
        app,
        ["pipelines", "reply", "run42", "--patch", '{"approved": true}', "--output", "json"],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout) == {
        "run_id": "run42",
        "job": "job-1",
        "seq": 9,
        "control": "answer",
    }

    # stop --output json & delete --output json
    r = runner.invoke(
        app, ["pipelines", "stop", "run42", "--yes", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["id"] == "run42"

    monkeypatch.setattr(
        "prime_cli.client.APIClient.get",
        lambda self, ep, params=None, timeout=None: {"id": "pipe1", "name": "demo", "runs": 1},
    )
    monkeypatch.setattr(
        "prime_cli.client.APIClient.request",
        lambda self, method, ep, timeout=None: {"id": "pipe1", "name": "demo", "runs": 1},
    )
    r = runner.invoke(
        app, ["pipelines", "delete", "pipe1", "--yes", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout) == {"id": "pipe1", "name": "demo", "runs": 1}


def test_set_rejects_invalid_setting_name() -> None:
    r = runner.invoke(app, ["pipelines", "set", "run42", "bad key!=1"], env=TEST_ENV)
    assert r.exit_code == 1
    assert "Invalid setting name" in strip_ansi(r.output)


# --- APR-467 Step 3 & 4: diff, pull (local/branch/patch), publish mutated code/ ---


def test_diff_and_pull_mutated_code_from_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_snapshot_stream
) -> None:
    state, set_snapshot = fake_snapshot_stream
    local = _make_local_pipeline(tmp_path / "local", version="0.1.0")
    set_snapshot(
        {
            "code/pyproject.toml": (
                b'[project]\nname = "math-loop"\nversion = "0.1.0"\n'
                b'description = "Demo pipeline"\ndependencies = ["verifiers>=0.2.0"]\n'
            ),
            "code/math_loop/__init__.py": b"# mutated in run\nx = 2\n",
            "code/math_loop/helper.py": b"def hi(): return 'ok'\n",
            "traces/job-1.jsonl": b'{"step": 1}\n',
            # Path traversal entry must be ignored safely
            "code/../../evil.txt": b"nope",
        }
    )
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get",
        lambda self, ep, params=None, timeout=None: state["meta"],
    )

    # diff against local
    r = runner.invoke(
        app,
        ["pipelines", "diff", "run42", "--local", str(local), "--output", "json"],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    diff_data = json.loads(r.stdout)
    assert diff_data["source"] == "snapshot"
    assert diff_data["added"] == ["math_loop/helper.py"]
    assert diff_data["modified"] == ["math_loop/__init__.py"]
    assert "mutated in run" in diff_data["diff"]

    # pull --patch writes unified diff without modifying local files
    patch_path = tmp_path / "run42.patch"
    r = runner.invoke(
        app,
        [
            "pipelines",
            "pull",
            "run42",
            "--dir",
            str(local),
            "--patch",
            str(patch_path),
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    assert patch_path.exists() and "mutated in run" in patch_path.read_text()
    assert not (local / "math_loop" / "helper.py").exists()

    # Initialize git repo in local and pull onto a new branch
    subprocess.run(["git", "-C", str(local), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(local), "config", "user.email", "a@b.c"], check=True)
    subprocess.run(["git", "-C", str(local), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(local), "add", "."], check=True)
    subprocess.run(["git", "-C", str(local), "commit", "-q", "-m", "init"], check=True)

    r = runner.invoke(
        app,
        [
            "pipelines",
            "pull",
            "run42",
            "--dir",
            str(local),
            "--branch",
            "run42-code",
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    pull_data = json.loads(r.stdout)
    assert pull_data["branch"] == "run42-code"
    assert pull_data["added"] == ["math_loop/helper.py"]
    assert (local / "math_loop" / "helper.py").read_text() == "def hi(): return 'ok'\n"
    assert not (tmp_path / "evil.txt").exists()


def test_publish_graduates_mutated_code_to_bumped_hub_version(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_snapshot_stream
) -> None:
    state, set_snapshot = fake_snapshot_stream
    _install_dynamic_build_wheel(monkeypatch)
    set_snapshot(
        {
            "code/pyproject.toml": (
                b'[project]\nname = "math-loop"\nversion = "0.1.4"\n'
                b'description = "Graduated"\ndependencies = ["verifiers>=0.2.0"]\n'
            ),
            "code/math_loop/__init__.py": (
                b"import verifiers.v1 as vf\n\nclass LoopTaskset(vf.Taskset):\n    pass\n"
                b'__all__ = ["LoopTaskset"]\n'
            ),
        }
    )

    orig_handle = hub.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/pipelines/runs/run42/snapshot":
            return httpx.Response(200, json=state["meta"])
        return orig_handle(request)

    from prime_cli.core.client import APIClient

    orig_init = APIClient.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)

    result = runner.invoke(app, ["pipelines", "publish", "run42", "--output", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["run_id"] == "run42"
    assert data["previous_version"] == "0.1.4"
    assert data["version"] == "0.1.5"
    assert data["reference"] == "alice/math-loop@0.1.5"


# --- APR-467 Step 5: fork --code, restore/up RUN_ID, snapshot, outputs json, traces ---


def test_fork_from_edited_local_checkout(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edited = _make_local_pipeline(tmp_path / "edited", version="0.2.0")
    _install_dynamic_build_wheel(monkeypatch)
    submitted: List[dict] = []

    orig_handle = hub.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/pipelines/runs/run42":
            return httpx.Response(200, json=SAMPLE_RUN)
        if request.url.path == "/api/v1/pipelines/pipe1":
            return httpx.Response(200, json={"id": "pipe1", "name": "math-loop", "team_id": None})
        if request.url.path == "/api/v1/pipelines/runs" and request.method == "POST":
            body = json.loads(request.content)
            submitted.append(body)
            return httpx.Response(
                200, json={**SAMPLE_RUN, "id": "run43", "package": body["package"]}
            )
        return orig_handle(request)

    from prime_cli.core.client import APIClient

    orig_init = APIClient.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)

    env = {**TEST_ENV, "GITHUB_TOKEN": "gh-secret"}
    r = runner.invoke(
        app,
        ["pipelines", "fork", "run42", "--code", str(edited), "--output", "json"],
        env=env,
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    assert data["id"] == "run43"
    assert data["forked_from_run"] == "run42"
    assert submitted[0]["pipeline_id"] == "pipe1"
    assert submitted[0]["network"] == {"allow": ["api.github.com"]}
    assert submitted[0]["secrets"] == {"GITHUB_TOKEN": "gh-secret"}


def test_restore_snapshot_outputs_json_and_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_snapshot_stream
) -> None:
    state, set_snapshot = fake_snapshot_stream
    set_snapshot({"traces/ep1.jsonl": b'{"ok":true}\n', "code/a.py": b"x=1\n"})
    posted: List[tuple] = []

    ended_run = {**SAMPLE_RUN, "status": "COMPLETED", "secret_names": []}
    restoring_run = {**SAMPLE_RUN, "status": "RUNNING", "restoring": False, "idle": True}

    def get(self: Any, ep: str, params: Any = None, timeout: Any = None):
        if ep.endswith("/snapshot"):
            return state["meta"]
        return ended_run if not posted else restoring_run

    def post(self: Any, ep: str, json: Any = None, timeout: Any = None):
        posted.append((ep, json))
        if ep.endswith("/up"):
            return {**SAMPLE_RUN, "status": "RUNNING", "restoring": False}
        if ep.endswith("/control"):
            return {"seq": 12}
        if ep.endswith("/board/call"):
            return {"result": [{"node": "eval", "count": 3}]}
        return SAMPLE_RUN

    monkeypatch.setattr("prime_cli.client.APIClient.get", get)
    monkeypatch.setattr("prime_cli.client.APIClient.post", post)

    # restore --launch --output json
    r = runner.invoke(
        app, ["pipelines", "restore", "run42", "--launch", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    assert data["seq"] == 12
    assert posted[0][0] == "/pipelines/runs/run42/up"

    # snapshot --url-only --output json
    r = runner.invoke(
        app, ["pipelines", "snapshot", "run42", "--url-only", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["filename"] == "run42.tar.gz"

    # traces live (--nodes) and traces --dir extraction
    r = runner.invoke(
        app, ["pipelines", "traces", "run42", "--nodes", "--output", "json"], env=TEST_ENV
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["method"] == "traceNodes"

    trace_dir = tmp_path / "traces_out"
    r = runner.invoke(
        app,
        ["pipelines", "traces", "run42", "--dir", str(trace_dir), "--output", "json"],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    tdata = json.loads(r.stdout)
    assert tdata["files"] == ["ep1.jsonl"]
    assert (trace_dir / "ep1.jsonl").read_text() == '{"ok":true}\n'


def test_every_pipeline_command_documents_json_output_and_accepts_plain() -> None:
    from prime_cli.commands.pipelines import app as pipelines_app

    for cmd in pipelines_app.registered_commands:
        res = runner.invoke(app, ["pipelines", cmd.name, "--help"], env=TEST_ENV)
        assert res.exit_code == 0, f"{cmd.name} --help failed: {res.output}"
        text = strip_ansi(res.output)
        assert "JSON output (--output json):" in text, f"{cmd.name} missing JSON help"
        assert "--output" in text, f"{cmd.name} missing --output option"
        assert "--plain" in text, f"{cmd.name} missing --plain option"


def test_outputs_json_and_node_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get",
        lambda self, ep, params=None, timeout=None: SAMPLE_RUN,
    )

    @contextmanager
    def stream(self: Any, method: str, url: str, timeout: Any = None):
        payload = b"hello" if url.endswith("/summary.md") else b"[12]"

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self):
                yield payload

        yield _Resp()

    monkeypatch.setattr("httpx.Client.stream", stream)

    out_dir = tmp_path / "out"
    r = runner.invoke(
        app,
        [
            "pipelines",
            "outputs",
            "run42",
            "--dir",
            str(out_dir),
            "--node",
            "report",
            "--output",
            "json",
        ],
        env=TEST_ENV,
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    assert data["run_id"] == "run42"
    assert len(data["files"]) == 1
    assert data["files"][0]["node"] == "report"
    assert data["files"][0]["name"] == "summary.md"
    assert (out_dir / "report" / "summary.md").read_bytes() == b"hello"
    assert not (out_dir / "eval").exists()


def test_up_with_run_id_restores_ended_run(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: List[tuple] = []
    ended = {**SAMPLE_RUN, "status": "COMPLETED", "secret_names": []}
    monkeypatch.setattr(
        "prime_cli.client.APIClient.get", lambda self, ep, params=None, timeout=None: ended
    )

    def post(self: Any, ep: str, json: Any = None, timeout: Any = None):
        posted.append((ep, json))
        return {**SAMPLE_RUN, "status": "RUNNING", "restoring": True}

    monkeypatch.setattr("prime_cli.client.APIClient.post", post)
    r = runner.invoke(app, ["pipelines", "up", "run42", "--output", "json"], env=TEST_ENV)
    assert r.exit_code == 0, r.output
    assert posted == [("/pipelines/runs/run42/up", {"secrets": {}})]
    assert json.loads(r.stdout)["restoring"] is True


def test_pull_refuses_dirty_git_repo_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_snapshot_stream
) -> None:
    local = _make_local_pipeline(tmp_path / "dirty", version="0.1.0")
    subprocess.run(["git", "-C", str(local), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(local), "config", "user.email", "a@b.c"], check=True)
    subprocess.run(["git", "-C", str(local), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(local), "add", "."], check=True)
    subprocess.run(["git", "-C", str(local), "commit", "-q", "-m", "init"], check=True)
    (local / "untracked.txt").write_text("dirty")

    r = runner.invoke(app, ["pipelines", "pull", "run42", "--dir", str(local)], env=TEST_ENV)
    assert r.exit_code == 1
    assert "uncommitted git changes" in strip_ansi(r.output)


def test_version_and_override_helpers(tmp_path: Path) -> None:
    from prime_cli.utils.pipelines_helpers import (
        bump_patch_version,
        bump_post_version,
        bump_rc_version,
        dev_version,
        parse_board_args,
        parse_pool_overrides,
        parse_relaunch_settings,
        update_pyproject_version,
    )

    assert bump_patch_version("0.1.0") == "0.1.1"
    assert bump_patch_version("0.1.2.dev99") == "0.1.3"
    assert bump_rc_version("0.1.0") == "0.1.0.rc0"
    assert bump_rc_version("0.1.0.rc0") == "0.1.0.rc1"
    assert bump_post_version("0.1.0") == "0.1.0.post0"
    assert bump_post_version("0.1.0.post1") == "0.1.0.post2"
    assert dev_version("0.1.0", timestamp=12345) == "0.1.0.dev12345"
    assert dev_version("0.1.0.dev12345", timestamp=12345) == "0.1.0.dev12346"

    # update_pyproject_version only modifies [project].version, not [tool.*].version
    pp = tmp_path / "pyproject.toml"
    pp.write_text(
        '[tool.demo]\nversion = "9.9.9"\n\n[project]\nname = "x"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    update_pyproject_version(pp, "0.1.1")
    parsed = tomllib.loads(pp.read_text())
    assert parsed["tool"]["demo"]["version"] == "9.9.9"
    assert parsed["project"]["version"] == "0.1.1"

    assert parse_relaunch_settings(["lr=0.1", "flow.steps=5"]) == {
        "flow.lr": "0.1",
        "flow.steps": "5",
    }
    assert parse_pool_overrides(["eval=4", "synth=0"]) == {"eval": 4, "synth": 0}
    assert parse_board_args(['{"a": 1}', "plain"], None) == [{"a": 1}, "plain"]
    assert parse_board_args([], '["x", 2]') == ["x", 2]

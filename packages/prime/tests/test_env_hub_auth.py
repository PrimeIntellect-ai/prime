"""Environments Hub commands authenticate with the user's API key (ENG-10082).

The hub's API, simple index and downloads require auth, so `prime env` commands
must refuse to run without a key, `prime env install` must hand the key to
uv/pip without exposing it, and `prime env pull` must send it to the hub but not
to presigned storage hosts the hub redirects to.
"""

import io
import os
import stat
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest
import typer
from prime_cli.commands import env
from prime_cli.core.config import Config
from prime_cli.utils.hub_netrc import build_hub_netrc, hub_credentials_env
from typer.testing import CliRunner

API_KEY = "pit_test_secret_key_123"
HUB_INDEX = "https://hub.primeintellect.ai/alice/demo/install/simple/"
HUB_WHEEL = "https://hub.primeintellect.ai/alice/demo/@abc/demo-0.1.0-py3-none-any.whl"
PRESIGNED = "https://storage.googleapis.com/pihub/demo.tar.gz?X-Goog-Signature=abc"


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for var in (
        "PRIME_API_KEY",
        "PRIME_API_BASE_URL",
        "PRIME_BASE_URL",
        "PRIME_FRONTEND_URL",
        "PRIME_HUB_URL",
        "PRIME_CONTEXT",
        "NETRC",
    ):
        monkeypatch.delenv(var, raising=False)
    return home


class _FakeConfig:
    frontend_url = "https://app.primeintellect.ai"
    hub_url = "https://hub.primeintellect.ai"


class _FakeClient:
    api_key = API_KEY
    base_url = "https://api.primeintellect.ai"
    config = _FakeConfig()


@pytest.mark.parametrize(
    "args",
    [
        ["list"],
        ["status", "alice/demo"],
        ["pull", "alice/demo"],
        ["info", "alice/demo"],
        ["inspect", "alice/demo"],
        ["version", "list", "alice/demo"],
        ["install", "alice/demo"],
    ],
)
def test_hub_commands_require_login(isolated_home, monkeypatch, args):
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    sent = []
    monkeypatch.setattr(httpx.Client, "request", lambda *a, **k: sent.append(a))

    result = CliRunner().invoke(env.app, args)

    assert result.exit_code == 1, result.output
    assert "prime login" in " ".join(result.output.split())
    assert sent == []


def test_install_single_environment_requires_login(isolated_home, capsys):
    assert env._install_single_environment("alice/demo") is False
    out = " ".join(capsys.readouterr().out.split())
    assert "prime login" in out
    assert "Failed to find environment" not in out


def test_hosted_eval_resolution_reports_missing_login(isolated_home, tmp_path, capsys):
    from prime_cli.utils import eval_environment

    with pytest.raises(typer.Exit):
        eval_environment._resolve_environment_reference("demo", str(tmp_path))
    out = " ".join(capsys.readouterr().out.split())
    assert "prime login" in out


def test_hosted_eval_tracked_local_env_reports_missing_login(isolated_home, tmp_path, capsys):
    from prime_cli.utils import eval_environment

    local = tmp_path / "demo"
    (local / ".prime").mkdir(parents=True)
    (local / ".prime" / ".env-metadata.json").write_text('{"owner": "alice", "name": "demo"}')

    with pytest.raises(typer.Exit):
        eval_environment._resolve_environment_reference("demo", str(tmp_path))
    out = " ".join(capsys.readouterr().out.split())
    assert "prime login" in out
    assert "ahead" not in out


def test_local_install_does_not_require_login(isolated_home, tmp_path, monkeypatch):
    (tmp_path / "envs" / "demo").mkdir(parents=True)
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/venv/bin/python")
    calls = []
    monkeypatch.setattr(env, "execute_install_command", lambda *a, **k: calls.append(a))

    result = CliRunner().invoke(env.app, ["install", "demo", "-p", str(tmp_path / "envs")])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1


def test_eval_environment_resolution_uses_authenticated_client(monkeypatch, tmp_path):
    from prime_cli.utils import eval_environment

    seen = {}

    class FakeAPIClient:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(eval_environment, "APIClient", FakeAPIClient)
    monkeypatch.setattr(eval_environment, "_find_local_env_dir", lambda *a: None)
    monkeypatch.setattr(eval_environment, "Config", lambda: None)

    eval_environment._resolve_environment_reference("demo", str(tmp_path))

    assert seen.get("require_auth", True) is True


def test_hub_url_derived_from_api_host(isolated_home):
    assert Config().hub_url == "https://hub.primeintellect.ai"


def test_hub_url_derivation_follows_custom_api_host(isolated_home, monkeypatch):
    monkeypatch.setenv("PRIME_API_BASE_URL", "https://api.stage.example.test/api/v1")
    assert Config().hub_url == "https://hub.stage.example.test"
    monkeypatch.setenv("PRIME_API_BASE_URL", "http://localhost:8000")
    assert Config().hub_url is None


def test_hub_url_env_override(isolated_home, monkeypatch):
    monkeypatch.setenv("PRIME_HUB_URL", "https://registry.example.test/")
    assert Config().hub_url == "https://registry.example.test"


def test_download_headers_attach_key_on_hub_origin():
    headers = env._download_headers("https://hub.primeintellect.ai/a/b.tar.gz", _FakeClient())
    assert headers == {"Authorization": f"Bearer {API_KEY}"}


@pytest.mark.parametrize(
    "url",
    [
        PRESIGNED,
        "https://pihub-environments.s3.amazonaws.com/demo.tar.gz?X-Amz-Signature=abc",
        "https://hub.primeintellect.ai.evil.test/demo.tar.gz",
        "http://hub.primeintellect.ai/demo.tar.gz",
    ],
)
def test_download_headers_omit_key_on_storage_and_lookalike_hosts(url):
    assert env._download_headers(url, _FakeClient()) == {}


def _tarball() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        data = b"# Demo\n"
        info = tarfile.TarInfo("README.md")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _patch_download_transport(monkeypatch, handler):
    real_client = httpx.Client

    def client_factory(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(env.httpx, "Client", client_factory)


def _fake_api_client(package_url: str):
    class FakeAPIClient(_FakeClient):
        def __init__(self, require_auth: bool = True) -> None:
            assert require_auth is True

        def get(self, path: str) -> dict[str, Any]:
            return {"data": {"id": "env-1", "tracked_package_url": package_url}}

    return FakeAPIClient


def test_pull_sends_key_to_hub_but_not_to_presigned_redirect(tmp_path, monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "hub.primeintellect.ai":
            return httpx.Response(302, headers={"Location": PRESIGNED})
        return httpx.Response(200, content=_tarball())

    monkeypatch.setattr(
        env, "APIClient", _fake_api_client("https://hub.primeintellect.ai/alice/demo/pkg")
    )
    _patch_download_transport(monkeypatch, handler)

    env.pull("alice/demo", target=str(tmp_path / "demo"), version="latest")

    assert [r.url.host for r in requests] == ["hub.primeintellect.ai", "storage.googleapis.com"]
    assert requests[0].headers["Authorization"] == f"Bearer {API_KEY}"
    assert "Authorization" not in requests[1].headers
    assert (tmp_path / "demo" / "README.md").read_text() == "# Demo\n"


def test_pull_from_presigned_url_never_sends_key(tmp_path, monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=_tarball())

    monkeypatch.setattr(env, "APIClient", _fake_api_client(PRESIGNED))
    _patch_download_transport(monkeypatch, handler)

    env.pull("alice/demo", target=str(tmp_path / "demo"), version="latest")

    assert len(requests) == 1
    assert "Authorization" not in requests[0].headers


class _FakeProcess:
    def __init__(self, returncode: int = 0) -> None:
        self.stdout = io.StringIO("Resolved 1 package\n")
        self.returncode = returncode

    def poll(self) -> int:
        return self.returncode


def _capture_popen(monkeypatch, returncode: int = 0) -> dict:
    seen: dict = {}

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        seen["cmd"] = cmd
        seen["env"] = kwargs.get("env")
        netrc_path = (kwargs.get("env") or {}).get("NETRC")
        if netrc_path:
            path = Path(netrc_path)
            seen["netrc_path"] = path
            seen["netrc_mode"] = stat.S_IMODE(path.stat().st_mode)
            seen["netrc_dir_mode"] = stat.S_IMODE(path.parent.stat().st_mode)
            seen["netrc"] = path.read_text()
        return _FakeProcess(returncode)

    monkeypatch.setattr(env.subprocess, "Popen", fake_popen)
    return seen


@pytest.mark.parametrize("tool", ["uv", "pip"])
def test_install_passes_key_via_private_netrc_only(isolated_home, monkeypatch, capsys, tool):
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/venv/bin/python")
    seen = _capture_popen(monkeypatch)
    cmd = env._build_install_command(
        "demo",
        "latest",
        HUB_INDEX,
        HUB_WHEEL,
        tool=tool,
        url_dependencies=["helper @ https://example.test/helper-1.0-py3-none-any.whl"],
    )
    assert cmd is not None

    env.execute_install_command(cmd, "alice/demo", "latest", tool, client=_FakeClient())

    assert all(API_KEY not in arg for arg in seen["cmd"])
    assert API_KEY not in capsys.readouterr().out
    assert seen["netrc_mode"] == 0o600
    assert seen["netrc_dir_mode"] == 0o700
    assert seen["netrc"] == f"machine hub.primeintellect.ai login __token__ password {API_KEY}\n"
    assert "example.test" not in seen["netrc"]
    assert API_KEY not in "".join(v for k, v in seen["env"].items() if k != "NETRC")
    assert not seen["netrc_path"].exists()
    assert not seen["netrc_path"].parent.exists()
    assert "NETRC" not in os.environ


def test_install_netrc_removed_when_install_fails(isolated_home, monkeypatch):
    seen = _capture_popen(monkeypatch, returncode=1)

    with pytest.raises(Exception, match="exit code 1"):
        env.execute_install_command(
            ["pip", "install", "demo", "--extra-index-url", HUB_INDEX],
            "alice/demo",
            "latest",
            "pip",
            client=_FakeClient(),
        )

    assert seen["netrc"]
    assert not seen["netrc_path"].exists()


def test_install_netrc_removed_when_spawn_fails(isolated_home, monkeypatch):
    created = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> None:
        created.append(Path(kwargs["env"]["NETRC"]))
        raise FileNotFoundError("pip")

    monkeypatch.setattr(env.subprocess, "Popen", fake_popen)

    with pytest.raises(FileNotFoundError):
        env.execute_install_command(
            ["pip", "install", "demo", "--extra-index-url", HUB_INDEX],
            "alice/demo",
            "latest",
            "pip",
            client=_FakeClient(),
        )

    assert created and not created[0].exists()


def test_interrupted_install_stops_installer_before_netrc_cleanup(isolated_home, monkeypatch):
    events = []

    class InterruptedProcess(_FakeProcess):
        def __init__(self, netrc: Path) -> None:
            super().__init__()
            self.netrc = netrc

        def poll(self) -> None:
            raise KeyboardInterrupt

        def kill(self) -> None:
            events.append(("kill", self.netrc.exists()))

        def wait(self) -> int:
            events.append(("wait", self.netrc.exists()))
            return -9

    created = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> InterruptedProcess:
        created.append(Path(kwargs["env"]["NETRC"]))
        return InterruptedProcess(created[0])

    monkeypatch.setattr(env.subprocess, "Popen", fake_popen)

    with pytest.raises(KeyboardInterrupt):
        env.execute_install_command(
            ["pip", "install", "demo", "--extra-index-url", HUB_INDEX],
            "alice/demo",
            "latest",
            "pip",
            client=_FakeClient(),
        )

    assert events == [("kill", True), ("wait", True)]
    assert not created[0].exists()


def test_install_without_hub_urls_inherits_environment(isolated_home, monkeypatch):
    seen = _capture_popen(monkeypatch)

    env.execute_install_command(
        ["pip", "install", "-e", "/tmp/envs/demo"], "demo", "local", "pip", client=_FakeClient()
    )

    assert seen["env"] is None


def test_install_never_grants_key_to_untrusted_index(isolated_home, monkeypatch):
    seen = _capture_popen(monkeypatch)

    env.execute_install_command(
        ["pip", "install", "demo", "--extra-index-url", "https://evil.example.test/simple/"],
        "alice/demo",
        "latest",
        "pip",
        client=_FakeClient(),
    )

    assert seen["env"] is None


@pytest.mark.parametrize("tool", ["uv", "pip"])
@pytest.mark.parametrize(
    "dependency_url",
    [
        "http://hub.primeintellect.ai/helper-1.0-py3-none-any.whl",
        "http://hub.primeintellect.ai:8080/helper-1.0-py3-none-any.whl",
        "https://hub.primeintellect.ai:8443/helper-1.0-py3-none-any.whl",
        "HTTP://Hub.PrimeIntellect.AI:8080/helper-1.0-py3-none-any.whl",
        "git+http://hub.primeintellect.ai/helper.git",
    ],
)
def test_install_refuses_same_host_dependency_on_disallowed_origin(
    isolated_home, monkeypatch, capsys, tool, dependency_url
):
    # Codex P1: netrc is keyed by hostname, so an allowed HTTPS hub index would
    # also hand the key to a plaintext or other-port URL on the same host.
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/venv/bin/python")
    spawned = []
    monkeypatch.setattr(env.subprocess, "Popen", lambda *a, **k: spawned.append(k))
    netrc_dirs = set(Path(env.tempfile.gettempdir()).glob("prime-netrc-*"))
    cmd = env._build_install_command(
        "demo",
        "latest",
        HUB_INDEX,
        None,
        tool=tool,
        url_dependencies=[f"helper @ {dependency_url}"],
    )
    assert cmd is not None

    with pytest.raises(env.InstallCredentialError, match="Refusing to install"):
        env.execute_install_command(cmd, "alice/demo", "latest", tool, client=_FakeClient())

    assert spawned == []
    assert set(Path(env.tempfile.gettempdir()).glob("prime-netrc-*")) == netrc_dirs
    assert API_KEY not in capsys.readouterr().out


@pytest.mark.parametrize(
    "arg",
    [
        "--extra-index-url=http://hub.primeintellect.ai/simple/",
        "--find-links=https://hub.primeintellect.ai:8443/files/",
        "http://hub.primeintellect.ai:8080/demo-0.1.0-py3-none-any.whl",
        "-ihttp://hub.primeintellect.ai/simple/",
        "-fhttp://hub.primeintellect.ai:8080/files/",
        "-ihttps://hub.primeintellect.ai/simple/",
        "--index-url=https://mirror.example.test/simple/ http://hub.primeintellect.ai/x",
    ],
)
def test_install_refuses_disallowed_hub_origin_in_any_argument_form(isolated_home, arg):
    with pytest.raises(env.InstallCredentialError):
        env._hub_credential_hosts(
            ["pip", "install", "demo", "--extra-index-url", HUB_INDEX, arg], _FakeClient()
        )


@pytest.mark.parametrize("tool", ["uv", "pip"])
@pytest.mark.parametrize(
    "dependency", ["-ihttp://hub.primeintellect.ai/simple/", "-fhttp://hub.primeintellect.ai:8080/"]
)
def test_install_refuses_attached_short_option_from_url_dependencies(
    isolated_home, monkeypatch, tool, dependency
):
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/venv/bin/python")
    spawned = []
    monkeypatch.setattr(env.subprocess, "Popen", lambda *a, **k: spawned.append(k))
    cmd = env._build_install_command(
        "demo", "latest", HUB_INDEX, None, tool=tool, url_dependencies=[dependency]
    )
    assert cmd is not None

    with pytest.raises(env.InstallCredentialError):
        env.execute_install_command(cmd, "alice/demo", "latest", tool, client=_FakeClient())

    assert spawned == []


def test_refusal_message_omits_url_credentials_and_path():
    with pytest.raises(env.InstallCredentialError) as excinfo:
        env._hub_credential_hosts(
            [
                "pip",
                "install",
                "--extra-index-url",
                HUB_INDEX,
                "helper @ http://user:other-secret@hub.primeintellect.ai:8080/x.whl?sig=abc",
            ],
            _FakeClient(),
        )
    assert str(excinfo.value) == (
        "Refusing to install: http://hub.primeintellect.ai:8080 is on a host that receives "
        "your API key, but not over an allowed origin (HTTPS on the hub's port). "
        "Fix or remove that URL."
    )


def test_disallowed_origin_on_other_host_is_still_allowed_without_credentials():
    hosts = env._hub_credential_hosts(
        [
            "pip",
            "install",
            "--extra-index-url",
            HUB_INDEX,
            "helper @ http://mirror.example.test:8080/helper-1.0-py3-none-any.whl",
        ],
        _FakeClient(),
    )
    assert hosts == ["hub.primeintellect.ai"]


def test_install_command_reports_refusal(monkeypatch):
    client = _FakeClient()
    client.get = lambda path: {  # type: ignore[attr-defined]
        "data": {
            "simple_index_url": HUB_INDEX,
            "visibility": "PUBLIC",
            "url_dependencies": ["helper @ http://hub.primeintellect.ai:8080/helper.whl"],
        }
    }
    monkeypatch.setattr(env, "APIClient", lambda **kwargs: client)
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/venv/bin/python")
    spawned = []
    monkeypatch.setattr(env.subprocess, "Popen", lambda *a, **k: spawned.append(k))

    result = CliRunner().invoke(env.app, ["install", "alice/demo"])

    output = " ".join(result.output.split())
    assert "Refusing to install" in output
    assert "Failed to install 1 environment" in output
    assert spawned == []
    assert API_KEY not in result.output


def test_install_keeps_existing_netrc_entries(isolated_home, monkeypatch):
    existing = isolated_home / "custom-netrc"
    existing.write_text(
        "machine pypi.internal.test login alice password internal-pw\n"
        "machine hub.primeintellect.ai login __token__ password stale-key\n"
        "default login anonymous password guest\n"
    )
    existing.chmod(0o600)
    monkeypatch.setenv("NETRC", str(existing))
    seen = _capture_popen(monkeypatch)

    env.execute_install_command(
        ["pip", "install", "demo", "--extra-index-url", HUB_INDEX],
        "alice/demo",
        "latest",
        "pip",
        client=_FakeClient(),
    )

    assert seen["netrc"] == (
        f"machine hub.primeintellect.ai login __token__ password {API_KEY}\n"
        "machine pypi.internal.test login alice password internal-pw\n"
        "default login anonymous password guest\n"
    )
    assert seen["env"]["NETRC"] != str(existing)
    assert os.environ["NETRC"] == str(existing)
    assert existing.read_text().count("stale-key") == 1


def test_install_reads_home_netrc_when_netrc_unset(isolated_home):
    (isolated_home / ".netrc").write_text("machine other.test login bob password pw\n")

    text = build_hub_netrc(["hub.primeintellect.ai"], API_KEY)

    assert text.splitlines() == [
        f"machine hub.primeintellect.ai login __token__ password {API_KEY}",
        "machine other.test login bob password pw",
    ]


def test_unparseable_existing_netrc_is_ignored(isolated_home, monkeypatch):
    broken = isolated_home / "broken"
    broken.write_text("machine\n")
    monkeypatch.setenv("NETRC", str(broken))

    text = build_hub_netrc(["hub.primeintellect.ai"], API_KEY)

    assert text == f"machine hub.primeintellect.ai login __token__ password {API_KEY}\n"


def test_hub_credentials_env_noop_without_key_or_hosts(isolated_home):
    with hub_credentials_env(["hub.primeintellect.ai"], None) as env_vars:
        assert env_vars is None
    with hub_credentials_env([], API_KEY) as env_vars:
        assert env_vars is None


def test_install_command_passes_client_to_executor(monkeypatch):
    client = _FakeClient()
    client.get = lambda path: {  # type: ignore[attr-defined]
        "data": {"simple_index_url": HUB_INDEX, "visibility": "PUBLIC"}
    }
    monkeypatch.setattr(env, "APIClient", lambda **kwargs: client)
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/venv/bin/python")
    calls = []
    monkeypatch.setattr(env, "execute_install_command", lambda *a, **k: calls.append(k))

    result = CliRunner().invoke(env.app, ["install", "alice/demo"])

    assert result.exit_code == 0, result.output
    assert calls == [{"client": client}]

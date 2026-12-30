from unittest.mock import Mock

import pytest
from prime_cli.commands import env
from typer.testing import CliRunner

INDEX_URL = "https://hub.primeintellect.ai/primeintellect/simple/"
SCOPED_INDEX_URL = "https://hub.primeintellect.ai/primeintellect/deep-swe/install/simple/"
WHEEL_URL = (
    "https://hub.primeintellect.ai/primeintellect/deep-swe/"
    "@f4017d3d/deep_swe-0.1.0-py3-none-any.whl"
)
URL_DEPENDENCY = "helper @ https://example.com/helper-1.0.0-py3-none-any.whl"


@pytest.fixture(autouse=True)
def workspace_python(monkeypatch):
    monkeypatch.setattr(env, "resolve_workspace_python", lambda: "/workspace/.venv/bin/python")


@pytest.mark.parametrize("installer", ["command", "automatic"])
@pytest.mark.parametrize("version", ["latest", "0.1.0"])
@pytest.mark.parametrize("scoped_index", [SCOPED_INDEX_URL, None])
def test_install_prefers_scoped_index_with_legacy_server_fallback(
    monkeypatch, installer, version, scoped_index
):
    client = Mock()
    client.get.return_value = {
        "data": {
            "wheel_url": WHEEL_URL,
            "simple_index_url": INDEX_URL,
            "install_index_url": scoped_index,
            "url_dependencies": [URL_DEPENDENCY],
            "visibility": "PUBLIC",
        }
    }
    monkeypatch.setattr(env, "APIClient", lambda **kwargs: client)
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    execute = Mock()
    monkeypatch.setattr(env, "execute_install_command", execute)

    slug = f"primeintellect/deep-swe@{version}"
    if installer == "command":
        result = CliRunner().invoke(env.app, ["install", slug])
        assert result.exit_code == 0, result.output
    else:
        assert env._install_single_environment(slug)

    client.get.assert_called_once_with(f"/environmentshub/primeintellect/deep-swe/@{version}")
    execute.assert_called_once()
    command = execute.call_args.args[0]
    assert WHEEL_URL not in command
    assert URL_DEPENDENCY in command
    assert command[command.index("--extra-index-url") + 1] == (scoped_index or INDEX_URL)
    assert ("deep_swe" if version == "latest" else f"deep_swe=={version}") in command
    assert "--index-strategy" not in command


@pytest.mark.parametrize("installer", ["command", "automatic"])
@pytest.mark.parametrize("tool", ["uv", "pip"])
def test_a_public_version_without_a_wheel_is_pulled_and_built(
    monkeypatch, tmp_path, installer, tool
):
    client = Mock()
    client.get.return_value = {
        "data": {
            "wheel_url": None,
            "simple_index_url": INDEX_URL,
            "install_index_url": SCOPED_INDEX_URL,
            "visibility": "PUBLIC",
        }
    }
    built = tmp_path / "deep_swe-0.1.0-py3-none-any.whl"
    monkeypatch.setattr(env, "APIClient", lambda **kwargs: client)
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    monkeypatch.setattr(env, "_pull_and_build_private_env", lambda *args: (built, "0.1.0"))
    execute = Mock()
    monkeypatch.setattr(env, "execute_install_command", execute)

    slug = "primeintellect/deep-swe@0.1.0"
    if installer == "command":
        result = CliRunner().invoke(env.app, ["install", slug, "--with", tool])
        assert result.exit_code == 0, result.output
    else:
        assert env._install_single_environment(slug, tool)

    command = execute.call_args.args[0]
    assert str(built) in command
    assert "--extra-index-url" not in command


@pytest.mark.parametrize("tool", ["uv", "pip"])
@pytest.mark.parametrize("no_upgrade", [False, True])
@pytest.mark.parametrize("prerelease", [False, True])
def test_install_preserves_options(tool, no_upgrade, prerelease):
    command = env._build_install_command(
        "deep-swe",
        "latest",
        SCOPED_INDEX_URL,
        WHEEL_URL,
        tool=tool,
        no_upgrade=no_upgrade,
        url_dependencies=[URL_DEPENDENCY],
        prerelease=prerelease,
    )

    assert command is not None
    # pip merges indexes, so it gets the wheel itself and never the index.
    assert (SCOPED_INDEX_URL in command) is (tool == "uv")
    assert (WHEEL_URL in command) is (tool == "pip")
    assert URL_DEPENDENCY in command
    assert INDEX_URL not in command
    upgrade_flag = "-P" if tool == "uv" else "--upgrade"
    prerelease_flag = "--prerelease=allow" if tool == "uv" else "--pre"
    assert (upgrade_flag in command) is not no_upgrade
    assert (prerelease_flag in command) is prerelease
    if tool == "uv":
        assert command[:5] == ["uv", "pip", "install", "--python", "/workspace/.venv/bin/python"]
        if not no_upgrade:
            assert command[command.index("-P") + 1] == "deep_swe"
    else:
        assert command[:2] == ["pip", "install"]


@pytest.mark.parametrize("version", ["latest", "0.1.0"])
def test_index_without_wheel_is_for_uv_only(version):
    assert env._build_install_command("deep-swe", version, INDEX_URL, None, tool="pip") is None
    command = env._build_install_command(
        "deep-swe", version, INDEX_URL, None, url_dependencies=[URL_DEPENDENCY]
    )

    assert command is not None
    requirement = "deep_swe" if version == "latest" else f"deep_swe=={version}"
    assert requirement in command
    assert command[command.index("--extra-index-url") + 1] == INDEX_URL
    assert URL_DEPENDENCY in command
    assert command[command.index("--exclude-newer-package") + 1] == "deep_swe=false"


@pytest.mark.parametrize("tool", ["uv", "pip"])
def test_install_supports_wheel_without_index(tool):
    command = env._build_install_command("deep-swe", "latest", None, WHEEL_URL, tool=tool)

    assert command is not None
    assert WHEEL_URL in command
    assert "--extra-index-url" not in command


def test_install_requires_wheel_or_index():
    assert env._build_install_command("deep-swe", "latest", None, None) is None


def test_info_displays_scoped_install_index(monkeypatch):
    client = Mock()
    client.get.return_value = {
        "data": {
            "id": "env-1",
            "name": "deep-swe",
            "owner": {"name": "primeintellect"},
            "visibility": "PUBLIC",
            "wheel_url": WHEEL_URL,
            "simple_index_url": INDEX_URL,
            "install_index_url": SCOPED_INDEX_URL,
        }
    }
    monkeypatch.setattr(env, "APIClient", lambda **kwargs: client)
    result = CliRunner().invoke(env.app, ["info", "primeintellect/deep-swe"])
    assert result.exit_code == 0, result.output
    # Rich may wrap URLs, so inspect rendered output with whitespace removed.
    output = "".join(result.output.split())
    assert SCOPED_INDEX_URL in output
    assert INDEX_URL not in output
    assert f"pipinstall{WHEEL_URL}" in output


def _hub(monkeypatch, install):
    """A hub that has every package but `owner/missing`, and no wheel for `owner/no-wheel`."""
    client = Mock()

    def get(path):
        if "/missing/" in path:
            raise env.APIError("404 Not Found")
        index = {} if "/no-wheel/" in path else {"install_index_url": SCOPED_INDEX_URL}
        return {
            "data": {"visibility": "PUBLIC", "wheel_url": WHEEL_URL if index else None, **index}
        }

    client.get.side_effect = get
    monkeypatch.setattr(env, "APIClient", lambda **kwargs: client)
    monkeypatch.setattr(env.shutil, "which", lambda tool: f"/bin/{tool}")
    monkeypatch.setattr(env, "execute_install_command", install)


@pytest.mark.parametrize(
    "error", [Exception("Installation failed with exit code 1"), FileNotFoundError("uv")]
)
@pytest.mark.parametrize("others", [[], ["owner/working"]])
def test_install_exits_nonzero_when_an_install_fails(monkeypatch, error, others):
    install = Mock(side_effect=[error, None])
    _hub(monkeypatch, install)

    result = CliRunner().invoke(env.app, ["install", "owner/failing", *others])

    assert result.exit_code == 1, result.output
    assert "Failed to install 1 environment" in result.output
    # The rest are still installed.
    assert install.call_count == 1 + len(others)
    assert ("Installed 1 environment" in result.output) == bool(others)


@pytest.mark.parametrize(
    "unavailable", ["owner/missing", "missing-local", "owner/not/a-name", "owner/no-wheel"]
)
def test_install_exits_nonzero_when_an_environment_cannot_be_installed(
    monkeypatch, tmp_path, unavailable
):
    install = Mock()
    _hub(monkeypatch, install)

    result = CliRunner().invoke(
        env.app, ["install", unavailable, "owner/working", "--path", str(tmp_path)]
    )

    assert result.exit_code == 1, result.output
    install.assert_called_once()
    assert "Installed 1 environment" in result.output


def test_install_exits_zero_when_every_environment_is_installed(monkeypatch):
    install = Mock()
    _hub(monkeypatch, install)

    result = CliRunner().invoke(env.app, ["install", "owner/one", "owner/two"])

    assert result.exit_code == 0, result.output
    assert install.call_count == 2

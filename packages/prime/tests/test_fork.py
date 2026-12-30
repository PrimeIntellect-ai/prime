import json
from types import SimpleNamespace

import pytest
from prime_cli.client import APIError
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "PRIME_API_KEY": "test-token",
    "PRIME_DISABLE_VERSION_CHECK": "1",
}


def _fork_response() -> dict:
    return {
        "data": {
            "success": True,
            "message": "Environment forked successfully",
            "environment_id": "env-fork",
            "version_id": "version-fork",
            "name": "gsm8k",
            "owner": {"type": "user", "name": "alice"},
            "slug": "alice/gsm8k",
        }
    }


def test_prime_fork_posts_to_environment_fork_endpoint(monkeypatch):
    captured = {}

    class DummyAPIClient:
        config = SimpleNamespace(team_id=None)

        def post(self, endpoint, json=None):
            captured["endpoint"] = endpoint
            captured["json"] = json
            return _fork_response()

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(app, ["fork", "openai/gsm8k"], env=TEST_ENV)

    assert result.exit_code == 0
    assert captured == {
        "endpoint": "/environmentshub/openai/gsm8k/fork",
        "json": {},
    }
    assert "Forked openai/gsm8k to alice/gsm8k" in result.output
    assert "prime env pull alice/gsm8k" in result.output
    assert "pyproject.toml" not in result.output


def test_prime_fork_uses_configured_team_id(monkeypatch):
    captured = {}

    class DummyAPIClient:
        config = SimpleNamespace(team_id="configured-team")

        def post(self, endpoint, json=None):
            captured["endpoint"] = endpoint
            captured["json"] = json
            return _fork_response()

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(app, ["fork", "openai/gsm8k"], env=TEST_ENV)

    assert result.exit_code == 0
    assert captured == {
        "endpoint": "/environmentshub/openai/gsm8k/fork",
        "json": {"team_id": "configured-team"},
    }


def test_prime_fork_team_slug_overrides_configured_team_id(monkeypatch):
    captured = {}

    class DummyAPIClient:
        config = SimpleNamespace(team_id="configured-team")

        def post(self, endpoint, json=None):
            captured["endpoint"] = endpoint
            captured["json"] = json
            return _fork_response()

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(
        app,
        ["fork", "openai/gsm8k", "--team", "research", "--output", "json"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0
    assert captured == {
        "endpoint": "/environmentshub/openai/gsm8k/fork",
        "json": {"team_slug": "research"},
    }
    assert json.loads(result.stdout)["slug"] == "alice/gsm8k"


def test_prime_fork_sends_the_chosen_name(monkeypatch):
    captured = {}

    class DummyAPIClient:
        config = SimpleNamespace(team_id="configured-team")

        def post(self, endpoint, json=None):
            captured["json"] = json
            response = _fork_response()
            response["data"].update(name="my-gsm8k", slug="alice/my-gsm8k")
            return response

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(app, ["env", "fork", "openai/gsm8k", "--name", "my-gsm8k"], env=TEST_ENV)

    assert result.exit_code == 0
    assert captured["json"] == {"name": "my-gsm8k", "team_id": "configured-team"}
    assert "Forked openai/gsm8k to alice/my-gsm8k" in result.output
    # The code still has the original's name, and a push goes by the code's.
    assert 'set name = "my-gsm8k" in pyproject.toml' in result.output


@pytest.mark.parametrize(
    ("command", "warning"),
    [
        (
            ["fork"],
            "[DEPRECATED] The 'prime fork' command is deprecated. Use 'prime env fork' instead.\n",
        ),
        (["env", "fork"], ""),
    ],
)
def test_only_the_old_command_name_is_deprecated(monkeypatch, command, warning):
    class DummyAPIClient:
        config = SimpleNamespace(team_id=None)

        def post(self, endpoint, json=None):
            return _fork_response()

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(app, [*command, "openai/gsm8k", "--output", "json"], env=TEST_ENV)

    assert result.exit_code == 0
    assert result.stderr == warning
    assert json.loads(result.stdout)["slug"] == "alice/gsm8k"


def test_prime_fork_says_why_a_name_was_refused(monkeypatch):
    class DummyAPIClient:
        config = SimpleNamespace(team_id=None)

        def post(self, endpoint, json=None):
            raise APIError("The name 'taken' is taken. Choose another name for the fork.")

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(app, ["fork", "openai/gsm8k", "-n", "taken"], env=TEST_ENV)

    assert result.exit_code == 1
    assert "The name 'taken' is taken" in result.output


def test_prime_fork_rejects_versioned_sources():
    result = runner.invoke(
        app,
        ["fork", "openai/gsm8k@0.1.0"],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    assert "Forking a specific version is not supported" in result.output


def test_prime_fork_rejects_extra_path_segments(monkeypatch):
    class DummyAPIClient:
        config = SimpleNamespace(team_id=None)

        def post(self, endpoint, json=None):
            raise AssertionError("invalid fork source should not call the API")

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(
        app,
        ["fork", "openai/gsm8k/extra"],
        env=TEST_ENV,
    )

    assert result.exit_code == 1
    assert "Invalid environment format. Expected: owner/name" in result.output


def test_prime_env_fork_posts_to_environment_fork_endpoint(monkeypatch):
    captured = {}

    class DummyAPIClient:
        config = SimpleNamespace(team_id=None)

        def post(self, endpoint, json=None):
            captured["endpoint"] = endpoint
            captured["json"] = json
            return _fork_response()

    monkeypatch.setattr("prime_cli.commands.fork.APIClient", DummyAPIClient)

    result = runner.invoke(app, ["env", "fork", "openai/gsm8k"], env=TEST_ENV)

    assert result.exit_code == 0
    assert captured == {
        "endpoint": "/environmentshub/openai/gsm8k/fork",
        "json": {},
    }
    assert "Forked openai/gsm8k to alice/gsm8k" in result.output


def test_top_level_help_groups_commands_by_product_pillar():
    result = runner.invoke(app, ["--help"], env=TEST_ENV)

    assert result.exit_code == 0
    panels = ("Inference", "Data Factory", "Model Factory", "Compute", "Account")
    positions = [result.output.index(panel) for panel in panels]
    assert positions == sorted(positions)
    assert "fork" not in result.output

    env_help = runner.invoke(app, ["env", "--help"], env=TEST_ENV)
    assert env_help.exit_code == 0
    assert "fork" in env_help.output
    assert env_help.output.index("Explore") < env_help.output.index("fork")

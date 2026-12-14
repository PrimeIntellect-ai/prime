import base64
import json
import os
import stat
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from prime_cli import __version__
from prime_cli.core import Config
from prime_cli.core.client import APIClient
from prime_cli.main import app
from prime_cli.utils import telemetry
from typer.testing import CliRunner

runner = CliRunner()


@pytest.fixture
def telemetry_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolated HOME with telemetry enabled for this test run."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    for var in (
        "PRIME_CONTEXT",
        "PRIME_API_KEY",
        "PRIME_API_BASE_URL",
        "PRIME_BASE_URL",
        "PRIME_TEAM_ID",
        "DO_NOT_TRACK",
        "CI",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("PRIME_DISABLE_TELEMETRY", raising=False)
    # Under pytest, telemetry only runs when pointed at an explicit URL.
    monkeypatch.setenv("PRIME_TELEMETRY_URL", "http://127.0.0.1:1/unreachable")
    return tmp_path


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list:
    """Capture dispatches synchronously instead of posting over HTTP."""
    captured: list = []
    monkeypatch.setattr(
        telemetry,
        "_dispatch",
        lambda url, api_key, payload: captured.append((url, api_key, payload)),
    )
    return captured


@pytest.fixture
def mock_api(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Route every APIClient request to a configurable in-process handler."""
    state: dict = {"handler": None}
    original_init = APIClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(lambda request: state["handler"](request)),
            headers=self.client.headers,
        )

    monkeypatch.setattr(APIClient, "__init__", init)
    return state


def props_of(sent: list) -> dict:
    assert len(sent) == 1, sent
    _, _, payload = sent[0]
    return payload["events"][0]["properties"]


class TestOptOutPrecedence:
    def test_do_not_track_wins_over_everything(self, telemetry_home, monkeypatch) -> None:
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "1")
        assert telemetry.telemetry_enabled() is False

    def test_do_not_track_zero_is_ignored(self, telemetry_home, monkeypatch) -> None:
        monkeypatch.setenv("DO_NOT_TRACK", "0")
        assert telemetry.telemetry_enabled() is True

    def test_disable_env_beats_explicit_enable(self, telemetry_home, monkeypatch) -> None:
        monkeypatch.setenv("PRIME_DISABLE_TELEMETRY", "true")
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "1")
        assert telemetry.telemetry_enabled() is False

    def test_explicit_env_overrides_config(self, telemetry_home, monkeypatch) -> None:
        Config().set_telemetry_enabled(False)
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "yes")
        assert telemetry.telemetry_enabled() is True
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "off")
        Config().set_telemetry_enabled(True)
        assert telemetry.telemetry_enabled() is False

    def test_config_opt_out_without_env(self, telemetry_home) -> None:
        assert telemetry.telemetry_enabled() is True
        Config().set_telemetry_enabled(False)
        assert telemetry.telemetry_enabled() is False

    def test_pytest_runs_are_silent_without_url_override(self, telemetry_home, monkeypatch) -> None:
        monkeypatch.delenv("PRIME_TELEMETRY_URL", raising=False)
        assert telemetry.telemetry_enabled() is False


class TestInstallationId:
    def test_persisted_private_and_stable(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code == 0, result.output

        telemetry_file = telemetry_home / ".prime" / "telemetry.json"
        assert telemetry_file.exists()
        assert stat.S_IMODE(telemetry_file.stat().st_mode) == 0o600
        stored = json.loads(telemetry_file.read_text())["installation_id"]
        uuid.UUID(stored)  # valid UUID
        assert sent[0][2]["installation_id"] == stored

        runner.invoke(app, ["config", "view"])
        assert sent[1][2]["installation_id"] == stored

    def test_corrupt_file_is_replaced(self, telemetry_home) -> None:
        telemetry_file = telemetry_home / ".prime" / "telemetry.json"
        telemetry_file.parent.mkdir(mode=0o700)
        telemetry_file.write_text("not json")
        uuid.UUID(telemetry.installation_id())
        uuid.UUID(json.loads(telemetry_file.read_text())["installation_id"])

    def test_not_created_when_disabled(self, telemetry_home, monkeypatch) -> None:
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code == 0, result.output
        assert not (telemetry_home / ".prime" / "telemetry.json").exists()

    def test_config_json_is_not_mutated(self, telemetry_home, sent) -> None:
        runner.invoke(app, ["config", "view"])
        before = (telemetry_home / ".prime" / "config.json").read_text()
        runner.invoke(app, ["config", "view"])
        assert (telemetry_home / ".prime" / "config.json").read_text() == before
        assert "installation_id" not in before


class TestCentralHook:
    def test_success_event(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code == 0, result.output

        url, api_key, payload = sent[0]
        assert url == "http://127.0.0.1:1/unreachable"
        assert api_key is None
        assert payload["schema_version"] == 2
        event = payload["events"][0]
        uuid.UUID(event["id"])
        assert event["name"] == "cli_command_executed"
        props = event["properties"]
        assert props["product"] == "prime_cli"
        assert props["cli_version"] == __version__
        assert props["command_group"] == "config"
        assert props["subcommand"] == "view"
        assert props["exit_code"] == 0
        assert props["success"] is True
        assert isinstance(props["duration_ms"], int)
        assert props["has_auth"] is False
        assert props["auth_source"] == "none"
        assert props["account_scope"] == "personal"
        assert props["api_target"] == "production"
        assert "error_category" not in props
        assert "http_status_code" not in props

    def test_default_endpoint_derives_from_base_url(self, telemetry_home, sent, monkeypatch):
        monkeypatch.delenv("PRIME_TELEMETRY_URL", raising=False)
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "1")
        monkeypatch.setenv("PRIME_API_KEY", "key-abc")
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code == 0, result.output

        url, api_key, _ = sent[0]
        assert url == "https://api.primeintellect.ai/api/v1/cli-analytics/events"
        assert api_key == "key-abc"
        assert props_of(sent)["auth_source"] == "env"

    def test_typer_exit_code(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["config", "set-telemetry", "bogus"])
        assert result.exit_code == 1
        props = props_of(sent)
        assert props["command_group"] == "config"
        assert props["subcommand"] == "set-telemetry"
        assert props["exit_code"] == 1
        assert props["success"] is False

    def test_usage_error_exit_code(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["config", "does-not-exist"])
        assert result.exit_code == 2
        props = props_of(sent)
        assert props["command_group"] == "config"
        assert props["exit_code"] == 2

    def test_unhandled_exception(self, telemetry_home, sent, monkeypatch) -> None:
        def boom(*args, **kwargs):
            raise RuntimeError("nope")

        monkeypatch.setattr("prime_cli.commands.config.Config", boom)
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code == 1
        props = props_of(sent)
        assert props["exit_code"] == 1
        assert props["exception_type"] == "RuntimeError"

    def test_keyboard_interrupt_records_130(self, telemetry_home, sent, monkeypatch) -> None:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt()

        monkeypatch.setattr("prime_cli.commands.config.Config", interrupt)
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code in (1, 130)  # click's Abort handling varies by version
        assert props_of(sent)["exit_code"] == 130

    def test_api_error_records_status_and_category(
        self, telemetry_home, sent, mock_api, monkeypatch
    ) -> None:
        monkeypatch.setenv("PRIME_API_KEY", "test-key")
        mock_api["handler"] = lambda request: httpx.Response(500, json={"detail": "boom"})

        result = runner.invoke(app, ["whoami"])
        assert result.exit_code == 1
        props = props_of(sent)
        assert props["command_group"] == "whoami"
        assert props["http_status_code"] == 500
        assert props["error_category"] == "server_error"
        assert props["exit_code"] == 1
        assert props["has_auth"] is True

    def test_skip_list_sends_nothing(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["auth", "k8s-token", "--cluster", "foo"])
        assert result.exit_code != 0
        assert sent == []
        assert ("volumes", "proxy") in telemetry.SKIP_COMMANDS

    @pytest.mark.parametrize(
        "args",
        [
            ["auth", "k8s-token"],  # parse error: missing required --cluster
            ["auth", "k8s-token", "--help"],
            ["volumes", "proxy", "--help"],
        ],
    )
    def test_skip_list_covers_parse_errors_and_help(self, telemetry_home, sent, args) -> None:
        # These never reach the leaf's invoke(); the skip flag is set when the
        # command resolves, so nothing is sent.
        result = runner.invoke(app, args)
        assert result.exit_code == (0 if "--help" in args else 2), result.output
        assert sent == []

    def test_context_flag_routes_telemetry_to_context(
        self, telemetry_home, sent, monkeypatch
    ) -> None:
        monkeypatch.delenv("PRIME_TELEMETRY_URL", raising=False)
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "1")
        env_dir = telemetry_home / ".prime" / "environments"
        env_dir.mkdir(parents=True, exist_ok=True)
        (env_dir / "staging.json").write_text(
            json.dumps({"api_key": "staging-key", "base_url": "https://api.staging.example"})
        )

        result = runner.invoke(app, ["--context", "staging", "config", "view"])
        assert result.exit_code == 0, result.output
        # close_callback already restored PRIME_CONTEXT, but the snapshot
        # captured during the invocation still targets the selected context.
        assert "PRIME_CONTEXT" not in os.environ

        url, api_key, _ = sent[0]
        assert url == "https://api.staging.example/api/v1/cli-analytics/events"
        assert api_key == "staging-key"
        props = props_of(sent)
        assert props["api_target"] == "custom"
        assert props["context_overridden"] is True
        assert props["has_auth"] is True
        assert props["auth_source"] == "config_file"

    def test_bare_help_sends_nothing(self, telemetry_home, sent) -> None:
        assert runner.invoke(app, ["--help"]).exit_code == 0
        assert runner.invoke(app, []).exit_code != 1
        assert runner.invoke(app, ["config", "--help"]).exit_code == 0
        assert sent == []

    def test_version_flag_is_recorded(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        props = props_of(sent)
        assert props["command_group"] == "version"
        assert props["exit_code"] == 0

    def test_completion_requests_send_nothing(self, telemetry_home, sent, monkeypatch) -> None:
        monkeypatch.setenv("_PRIME_COMPLETE", "bash_complete")
        monkeypatch.setenv("COMP_WORDS", "prime con")
        monkeypatch.setenv("COMP_CWORD", "1")
        runner.invoke(app, [])
        assert sent == []


class TestEnrichers:
    def test_safe_params_only(self, telemetry_home, sent, mock_api) -> None:
        mock_api["handler"] = lambda request: httpx.Response(
            200, json={"data": [], "total_count": 0}
        )

        result = runner.invoke(
            app,
            [
                "env",
                "list",
                "--num",
                "7",
                "--page",
                "2",
                "--search",
                "supersecret-query",
                "--output",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output

        url, api_key, payload = sent[0]
        props = payload["events"][0]["properties"]
        assert props["command_group"] == "env"
        assert props["subcommand"] == "list"
        assert props["output_format"] == "json"
        assert props["param_num"] == 7
        assert props["param_page"] == 2
        # Strings never leave the machine: no search/query/path/secret values.
        assert "supersecret-query" not in json.dumps(payload)
        assert not any("search" in key for key in props)

    def test_alias_is_flagged(self, telemetry_home, sent, mock_api) -> None:
        mock_api["handler"] = lambda request: httpx.Response(
            200, json={"data": [], "total_count": 0}
        )

        result = runner.invoke(app, ["env", "ls"])
        assert result.exit_code == 0, result.output
        props = props_of(sent)
        assert props["subcommand"] == "list"
        assert props["used_alias"] is True

    def test_property_values_never_contain_user_strings(self, telemetry_home, sent) -> None:
        result = runner.invoke(
            app, ["config", "set-ssh-key-path", str(telemetry_home / "secret-key-path")]
        )
        assert result.exit_code == 0, result.output
        _, _, payload = sent[0]
        assert "secret-key-path" not in json.dumps(payload)
        props = payload["events"][0]["properties"]
        for value in props.values():
            assert isinstance(value, (bool, int, float, str))
        # Only structural values: any string property comes from a fixed vocabulary,
        # never from user input.
        assert props["subcommand"] == "set-ssh-key-path"


class TestBackgroundDispatch:
    def test_posts_batch_to_server_without_blocking_cli(self, telemetry_home, monkeypatch) -> None:
        received: list = []
        done = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append((self.path, dict(self.headers), body))
                self.send_response(202)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"accepted": 1}')
                done.set()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv(
                "PRIME_TELEMETRY_URL",
                f"http://127.0.0.1:{server.server_port}/api/v1/cli-analytics/events",
            )
            monkeypatch.setenv("PRIME_API_KEY", "tok-123")
            result = runner.invoke(app, ["config", "view"])
            assert result.exit_code == 0, result.output
            assert done.wait(5), "telemetry request never arrived"
        finally:
            server.shutdown()
            server.server_close()

        path, headers, body = received[0]
        assert path == "/api/v1/cli-analytics/events"
        assert headers["Authorization"] == "Bearer tok-123"
        assert headers["User-Agent"] == f"prime-cli/{__version__}"
        payload = json.loads(body)
        uuid.UUID(payload["installation_id"])
        assert payload["schema_version"] == 2
        event = payload["events"][0]
        assert event["name"] == "cli_command_executed"
        assert event["properties"]["command_group"] == "config"

    def test_server_errors_never_affect_cli(self, telemetry_home, monkeypatch) -> None:
        # Nothing listens on this port: dispatch fails, the CLI must not care.
        monkeypatch.setenv("PRIME_TELEMETRY_URL", "http://127.0.0.1:9/api/v1/x")
        result = runner.invoke(app, ["config", "view"])
        assert result.exit_code == 0, result.output
        assert "Telemetry" in result.output


class TestHelpInvocations:
    @pytest.mark.parametrize(
        "args",
        [
            ["config", "view", "--help"],
            ["config", "view", "-h"],
            ["sandbox", "list", "--help"],
            ["rl", "list", "--help"],
            ["eval", "run", "--help"],
            # DefaultCommandGroup inserts `run` before unknown first args.
            ["eval", "nonexistent-env", "--help"],
            ["volumes", "ls", "--help"],
        ],
    )
    def test_subcommand_help_sends_nothing(self, telemetry_home, sent, args) -> None:
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert sent == []

    def test_group_without_args_sends_nothing(self, telemetry_home, sent) -> None:
        runner.invoke(app, ["config"])
        runner.invoke(app, ["volumes"])
        assert sent == []


class TestVersionFlag:
    def test_context_flag_with_version(self, telemetry_home, sent, monkeypatch) -> None:
        monkeypatch.delenv("PRIME_TELEMETRY_URL", raising=False)
        monkeypatch.setenv("PRIME_TELEMETRY_ENABLED", "1")
        env_dir = telemetry_home / ".prime" / "environments"
        env_dir.mkdir(parents=True, exist_ok=True)
        (env_dir / "staging.json").write_text(
            json.dumps({"api_key": "staging-key", "base_url": "https://api.staging.example"})
        )

        result = runner.invoke(app, ["-c", "staging", "--version"])
        assert result.exit_code == 0, result.output
        assert "Prime CLI version" in result.output
        assert "PRIME_CONTEXT" not in os.environ

        url, api_key, _ = sent[0]
        assert url == "https://api.staging.example/api/v1/cli-analytics/events"
        assert api_key == "staging-key"
        props = props_of(sent)
        assert props["command_group"] == "version"
        assert props["context_overridden"] is True

    def test_unknown_command_with_v_is_not_version(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["nonexistent", "-v"])
        assert result.exit_code == 2
        assert sent == []

    def test_help_with_v_is_not_version(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["--help", "-v"])
        assert result.exit_code == 0
        assert sent == []


class TestPostCommandSnapshot:
    def test_set_telemetry_false_sends_nothing(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["config", "set-telemetry", "false"])
        assert result.exit_code == 0, result.output
        assert sent == []
        assert not (telemetry_home / ".prime" / "telemetry.json").exists()

    def test_login_event_carries_new_api_key(
        self, telemetry_home, sent, mock_api, monkeypatch
    ) -> None:
        from prime_cli.commands import login as login_mod

        class FakeResponse:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload

            def json(self):
                return self._payload

        monkeypatch.setattr(
            login_mod.httpx,
            "post",
            lambda *a, **k: FakeResponse({"challenge": "c1", "status_auth_token": "t1"}),
        )
        monkeypatch.setattr(
            login_mod.httpx,
            "get",
            lambda *a, **k: FakeResponse({"result": base64.b64encode(b"x").decode()}),
        )
        monkeypatch.setattr(login_mod, "decrypt_challenge_response", lambda key, data: b"fresh-key")
        mock_api["handler"] = lambda request: httpx.Response(
            200, json={"data": [], "total_count": 0}
        )

        result = runner.invoke(app, ["login", "--headless"])
        assert result.exit_code == 0, result.output

        _, api_key, _ = sent[0]
        assert api_key == "fresh-key"
        props = props_of(sent)
        assert props["command_group"] == "login"
        assert props["has_auth"] is True
        assert props["auth_source"] == "config_file"

    def test_logout_does_not_send_revoked_key(self, telemetry_home, sent) -> None:
        Config().set_api_key("old-key")
        result = runner.invoke(app, ["logout", "--yes"])
        assert result.exit_code == 0, result.output

        _, api_key, _ = sent[0]
        assert api_key is None
        props = props_of(sent)
        assert props["command_group"] == "logout"
        assert props["has_auth"] is False


class TestCommandNames:
    def test_volumes_ls_is_a_real_command_not_an_alias(
        self, telemetry_home, sent, mock_api, monkeypatch
    ) -> None:
        monkeypatch.setenv("PRIME_API_KEY", "test-key")
        mock_api["handler"] = lambda request: httpx.Response(500, json={"detail": "boom"})

        result = runner.invoke(app, ["volumes", "ls", "vol-1"])
        assert result.exit_code != 0
        props = props_of(sent)
        assert props["command_group"] == "volumes"
        assert props["subcommand"] == "ls"
        assert props["used_alias"] is False

    def test_volumes_list_stays_list(self, telemetry_home, sent, mock_api, monkeypatch) -> None:
        monkeypatch.setenv("PRIME_API_KEY", "test-key")
        mock_api["handler"] = lambda request: httpx.Response(500, json={"detail": "boom"})

        result = runner.invoke(app, ["volumes", "list"])
        assert result.exit_code != 0
        props = props_of(sent)
        assert props["subcommand"] == "list"
        assert props["used_alias"] is False

    def test_three_level_subcommand_is_preserved(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["sandbox", "checkpoint", "list", "--checkpoint-id", "ckpt-1"])
        assert result.exit_code == 1, result.output
        props = props_of(sent)
        assert props["command_group"] == "sandbox"
        assert props["subcommand"] == "checkpoint list"

    def test_rl_group_alias_canonicalizes_to_train(
        self, telemetry_home, sent, mock_api, monkeypatch
    ) -> None:
        monkeypatch.setenv("PRIME_API_KEY", "test-key")
        mock_api["handler"] = lambda request: httpx.Response(500, json={"detail": "boom"})

        result = runner.invoke(app, ["rl", "list"])
        assert result.exit_code != 0
        props = props_of(sent)
        assert props["command_group"] == "train"
        assert props["subcommand"] == "list"
        assert props["used_alias"] is True

    def test_update_group_alias_canonicalizes_to_upgrade(
        self, telemetry_home, sent, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "prime_cli.commands.upgrade.get_latest_pypi_version", lambda: __version__
        )
        result = runner.invoke(app, ["update"])
        assert result.exit_code == 0, result.output
        props = props_of(sent)
        assert props["command_group"] == "upgrade"
        assert "subcommand" not in props
        assert props["used_alias"] is True

    def test_kubernetes_group_alias_canonicalizes_to_k8s(self, telemetry_home, sent) -> None:
        result = runner.invoke(app, ["factory", "kubernetes", "does-not-exist"])
        assert result.exit_code == 2
        props = props_of(sent)
        assert props["command_group"] == "factory"
        assert props["subcommand"] == "k8s"
        assert props["used_alias"] is True

    def test_default_command_group_tracks_inserted_run(
        self, telemetry_home, sent, mock_api, monkeypatch
    ) -> None:
        monkeypatch.setenv("PRIME_API_KEY", "test-key")
        mock_api["handler"] = lambda request: httpx.Response(500, json={"detail": "boom"})

        result = runner.invoke(app, ["eval", "nonexistent-env", "--hosted"])
        assert result.exit_code != 0
        props = props_of(sent)
        assert props["command_group"] == "eval"
        assert props["subcommand"] == "run"
        assert props["used_alias"] is False


class TestErrorReporting:
    def test_caught_error_is_dropped_on_exit_zero(
        self, telemetry_home, sent, mock_api, monkeypatch
    ) -> None:
        # set-api-key swallows the whoami 404 and still succeeds; the handled
        # failure must not poison the success event.
        mock_api["handler"] = lambda request: httpx.Response(404, json={"detail": "nope"})

        result = runner.invoke(app, ["config", "set-api-key", "tok-404"])
        assert result.exit_code == 0, result.output
        props = props_of(sent)
        assert props["success"] is True
        assert "http_status_code" not in props
        assert "error_category" not in props

    def test_two_xx_response_clears_recorded_failure(self) -> None:
        state = telemetry.begin_invocation([])
        assert state is not None
        inv, _ = state
        telemetry.record_api_failure(404)
        assert inv.http_status_code == 404
        assert inv.error_category == "not_found"
        telemetry.record_api_success()
        assert inv.http_status_code is None
        assert inv.error_category is None
        telemetry.end_invocation(state, 0)


class TestConfigViewTelemetry:
    def test_effective_do_not_track(self, telemetry_home, sent, monkeypatch) -> None:
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        result = runner.invoke(app, ["config", "view", "--plain"])
        assert result.exit_code == 0, result.output
        assert "False (DO_NOT_TRACK)" in result.output
        assert sent == []

    def test_ignored_env_value_is_not_an_override(self, telemetry_home, monkeypatch) -> None:
        monkeypatch.setenv("DO_NOT_TRACK", "0")
        result = runner.invoke(app, ["config", "view", "--plain"])
        assert result.exit_code == 0, result.output
        assert "DO_NOT_TRACK" not in result.output
        assert "Telemetry" in result.output

    def test_effective_disable_telemetry(self, telemetry_home, sent, monkeypatch) -> None:
        monkeypatch.setenv("PRIME_DISABLE_TELEMETRY", "true")
        result = runner.invoke(app, ["config", "view", "--plain"])
        assert result.exit_code == 0, result.output
        assert "False (PRIME_DISABLE_TELEMETRY)" in result.output
        assert sent == []


class TestSkipListPerformance:
    def test_skip_listed_command_reads_no_config(self, telemetry_home, sent, monkeypatch) -> None:
        reads: list = []
        original_init = Config.__init__

        def counting_init(self, *args, **kwargs):
            reads.append(1)
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(Config, "__init__", counting_init)
        runner.invoke(app, ["auth", "k8s-token", "--help"])
        runner.invoke(app, ["auth", "k8s-token"])  # parse error: missing --cluster
        assert sent == []
        assert reads == []

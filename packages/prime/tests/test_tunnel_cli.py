import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

import pytest
from prime_cli.commands.tunnel import _format_tunnel_for_output
from prime_cli.main import app
from prime_cli.utils import strip_ansi
from typer.testing import CliRunner

runner = CliRunner()


def test_prime_requires_runtime_sdks_with_cli_feature_support() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    assert "prime-sandboxes>=0.5.27" in pyproject["project"]["dependencies"]
    assert "prime-evals>=0.2.4" in pyproject["project"]["dependencies"]
    assert "prime-traces>=0.0.10" in pyproject["project"]["dependencies"]
    assert "prime-tunnel>=0.1.11" in pyproject["project"]["dependencies"]


def test_tunnel_start_cli_passes_labels_to_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class DoneEvent:
        def is_set(self) -> bool:
            return True

        def set(self) -> None:
            return None

        async def wait(self) -> None:
            return None

    class FakeTunnel:
        tunnel_id = "t-test123"
        is_running = True
        recent_output: list[str] = []

        def __init__(
            self,
            *,
            local_port: int,
            name: str | None,
            team_id: str | None,
            labels: list[str] | None,
            http_user: str | None,
        ) -> None:
            captured.update(
                {
                    "local_port": local_port,
                    "name": name,
                    "team_id": team_id,
                    "labels": labels,
                    "http_user": http_user,
                }
            )

        async def start(self) -> str:
            return "https://t-test123.example.com"

        async def stop(self) -> None:
            captured["stopped"] = True

    monkeypatch.setattr("prime_cli.commands.tunnel.asyncio.Event", DoneEvent)
    monkeypatch.setattr("prime_tunnel.Tunnel", FakeTunnel)

    result = runner.invoke(
        app,
        ["tunnel", "start", "--port", "8765", "--label", "dev", "--label", "preview"],
    )

    assert result.exit_code == 0, result.output
    assert captured == {
        "local_port": 8765,
        "name": None,
        "team_id": None,
        "labels": ["dev", "preview"],
        "http_user": None,
        "stopped": True,
    }


def test_tunnel_start_help_explains_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("COLUMNS", "132")
    result = runner.invoke(app, ["tunnel", "start", "--help"])
    assert result.exit_code == 0, result.output
    help_text = strip_ansi(result.output)
    assert "Tunnels are public" in help_text
    assert "--access" in help_text and "owner|team" in help_text
    assert "Prime sign-in" in help_text
    assert "--basic-auth" in help_text and "--auth" in help_text and "USER" in help_text


@pytest.mark.parametrize(
    "options,access,team_id",
    [
        (["--basic-auth", "alice"], None, None),
        (["--auth", "alice"], None, None),
        (["--basic-auth", " ! "], None, None),
        (["--auth", "~" * 64], None, None),
        (["--basic-auth", "bob", "--auth", "alice"], None, None),
        (["--auth", "bob", "--basic-auth", "alice"], None, None),
        (["--access", "owner"], "owner", "configured-team"),
        (["--access", "team"], "team", "configured-team"),
        (["--access", "team", "--team-id", "team-1"], "team", "team-1"),
    ],
)
def test_tunnel_start_cli_passes_auth_to_sdk(
    monkeypatch: pytest.MonkeyPatch, options: list[str], access: str | None, team_id: str | None
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("PRIME_TEAM_ID", "configured-team")
    captured: dict[str, Any] = {}

    class DoneEvent:
        def is_set(self) -> bool:
            return True

        def set(self) -> None:
            return None

        async def wait(self) -> None:
            return None

    class FakeTunnel:
        tunnel_id = "t-test123"
        is_running = True
        recent_output: list[str] = []
        http_password = "generated-by-backend"

        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        async def start(self) -> str:
            return "https://t-test123.example.com"

        async def stop(self) -> None:
            return None

    monkeypatch.setattr("prime_cli.commands.tunnel.asyncio.Event", DoneEvent)
    monkeypatch.setattr("prime_tunnel.Tunnel", FakeTunnel)

    result = runner.invoke(
        app,
        ["tunnel", "start", "--port", "8765", *options],
    )

    assert result.exit_code == 0, result.output
    assert "http_password" not in captured
    assert captured["team_id"] == team_id
    output = strip_ansi(result.output)
    if access:
        assert captured["access"] == access
        assert captured["http_user"] is None
        assert f"Prime ({access})" in output
        assert "generated-by-backend" not in output
        assert f"Team ID: {team_id}" in output
    else:
        assert "access" not in captured
        assert captured["http_user"] == options[-1].strip()
        assert "Basic auth user:" in output
        assert "generated-by-backend" in output
        assert "shown only once" in output


@pytest.mark.parametrize(
    "options",
    [
        ["--basic-auth", "alice"],
        ["--auth", "alice"],
        ["--basic-auth", "bob", "--auth", "alice"],
    ],
)
def test_tunnel_start_cli_rejects_conflicting_auth(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    conflict = runner.invoke(app, ["tunnel", "start", "--access", "owner", *options])
    assert conflict.exit_code == 1
    assert "Cannot combine --access and --basic-auth" in strip_ansi(conflict.output)


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, "Public"),
        ({"http_user": "alice"}, "Basic"),
        ({"access": "owner"}, "Prime (owner)"),
        ({"access": "team"}, "Prime (team)"),
    ],
)
def test_tunnel_status_shows_access(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, str], expected: str
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    class FakeTunnelClient:
        async def get_tunnel(self, tunnel_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                tunnel_id=tunnel_id,
                hostname="t-test.example.com",
                url="https://t-test.example.com",
                status="CONNECTED",
                team_id="team-1",
                labels=[],
                expires_at=datetime.now(timezone.utc),
                **fields,
            )

        async def close(self) -> None:
            pass

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)
    result = runner.invoke(app, ["tunnel", "status", "t-test"])
    assert result.exit_code == 0, result.output
    assert f"Access: {expected}" in strip_ansi(result.output)


@pytest.mark.parametrize("value", ["everyone", "public", "basic"])
def test_tunnel_start_cli_rejects_unknown_access(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    invalid = runner.invoke(app, ["tunnel", "start", "--access", value])
    assert invalid.exit_code == 2
    assert "--access" in strip_ansi(invalid.output)


def test_tunnel_start_cli_requires_a_team_for_sharing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("PRIME_TEAM_ID", "")
    result = runner.invoke(app, ["tunnel", "start", "--access", "team"])
    assert result.exit_code == 1
    assert "--team-id" in strip_ansi(result.output)


@pytest.mark.parametrize("flag", ["--basic-auth", "--auth"])
@pytest.mark.parametrize(
    "username", ["", " ", "alice:s3cret", "alice bob", "a\tb", "a\nb", "a\x7f", "é", "x" * 65]
)
def test_tunnel_start_cli_rejects_invalid_auth_username(
    monkeypatch: pytest.MonkeyPatch, flag: str, username: str
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    tunnel = Mock()
    monkeypatch.setattr("prime_tunnel.Tunnel", tunnel)

    result = runner.invoke(app, ["tunnel", "start", "--port", "8765", flag, username])

    tunnel.assert_not_called()
    assert result.exit_code == 1, result.output
    assert "Invalid --basic-auth username" in strip_ansi(result.output)


def test_format_tunnel_does_not_derive_created_from_expiration() -> None:
    tunnel_data = _format_tunnel_for_output(
        SimpleNamespace(
            tunnel_id="t-test123",
            name="api",
            url="https://t-test123.example.com",
            hostname="t-test123.example.com",
            status="CONNECTED",
            labels=["dev"],
            local_port=8765,
            user_id="user-1",
            team_id=None,
            created_at=None,
            expires_at=datetime.now(timezone.utc),
        )
    )

    assert tunnel_data["created_at"] is None
    assert tunnel_data["created"] is None
    assert tunnel_data["expires_at"] is not None
    assert tunnel_data["access"] is None


def test_tunnel_start_import_failure_exits_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setitem(sys.modules, "prime_tunnel", None)

    result = runner.invoke(app, ["tunnel", "start"])

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_tunnel_list_passes_label_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        async def list_tunnels_page(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                tunnels=[
                    SimpleNamespace(
                        tunnel_id="t-test123",
                        name="api",
                        url="https://t-test123.example.com",
                        hostname="t-test123.example.com",
                        status="CONNECTED",
                        labels=["dev"],
                        local_port=8765,
                        access="owner",
                        user_id="user-1",
                        team_id=None,
                        created_at=datetime.now(timezone.utc),
                        expires_at=datetime.now(timezone.utc),
                    )
                ],
                total=1,
                page=1,
                per_page=50,
                has_next=False,
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(
        app,
        ["tunnel", "list", "--label", "dev", "--sort-by", "name", "--output", "json"],
    )

    assert result.exit_code == 0, result.output
    assert captured["labels"] == ["dev"]
    assert captured["sort_by"] == "name"
    assert json.loads(result.output)["tunnels"][0]["access"] == "owner"


def test_tunnel_list_uses_temporary_context_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_dir = tmp_path / ".prime"
    environments_dir = config_dir / "environments"
    environments_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text(
        json.dumps(
            {
                "api_key": "production-key",
                "base_url": "https://api.production.example",
                "team_id": "production-team",
                "user_id": "production-user",
            }
        )
    )
    (environments_dir / "dev.json").write_text(
        json.dumps(
            {
                "api_key": "dev-key",
                "base_url": "https://api.dev.example",
                "team_id": "dev-team",
                "user_id": "dev-user",
            }
        )
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    for name in (
        "PRIME_CONTEXT",
        "PRIME_API_KEY",
        "PRIME_API_BASE_URL",
        "PRIME_BASE_URL",
        "PRIME_TEAM_ID",
        "PRIME_USER_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        def __init__(self) -> None:
            from prime_tunnel import Config

            config = Config()
            captured.update(
                {
                    "api_key": config.api_key,
                    "base_url": config.base_url,
                    "team_id": config.team_id,
                    "user_id": config.user_id,
                }
            )

        async def list_tunnels_page(self, **kwargs: Any) -> Any:
            return SimpleNamespace(tunnels=[], total=0, page=1, per_page=50, has_next=False)

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["-c", "dev", "tunnel", "list", "--output", "json"])

    assert result.exit_code == 0, result.output
    assert captured == {
        "api_key": "dev-key",
        "base_url": "https://api.dev.example",
        "team_id": "dev-team",
        "user_id": "dev-user",
    }


def test_tunnel_list_json_outputs_empty_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    class FakeTunnelClient:
        async def list_tunnels_page(self, **kwargs: Any) -> Any:
            return SimpleNamespace(tunnels=[], total=0, page=1, per_page=50, has_next=False)

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["tunnel", "list", "--output", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "tunnels": [],
        "total": 0,
        "page": 1,
        "per_page": 50,
        "has_next": False,
    }


def test_tunnel_stop_by_label_uses_bulk_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        config = SimpleNamespace(user_id="user-1", team_id=None)

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"succeeded": ["t-test123"], "failed": [], "message": "ok"}

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["tunnel", "stop", "--label", "dev", "--yes"])

    assert result.exit_code == 0, result.output
    assert captured["labels"] == ["dev"]
    assert captured["user_id"] == "user-1"
    assert captured["all_users"] is False


def test_tunnel_stop_by_label_validates_scope_before_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    class FakeTunnelClient:
        config = SimpleNamespace(user_id=None, team_id=None)

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("bulk delete should not be called without user_id")

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    # No --yes: if the scope check ran after the prompt we'd see the confirmation
    # text; instead it must fail fast with a clean error and never prompt.
    result = runner.invoke(app, ["tunnel", "stop", "--label", "dev"])

    assert result.exit_code == 1
    assert "Cannot resolve current user ID" in result.output
    assert "This action cannot be undone" not in result.output
    assert "Failed to delete" not in result.output


def test_tunnel_stop_all_uses_scoped_bulk_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        config = SimpleNamespace(user_id="user-1", team_id=None)

        async def list_tunnels_page(self, **kwargs: Any) -> Any:
            raise AssertionError("--all should not pre-list tunnels; it must scope the delete")

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"succeeded": ["t-owned"], "failed": [], "message": "ok"}

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["tunnel", "stop", "--all", "--yes"])

    assert result.exit_code == 0, result.output
    assert "tunnel_ids" not in captured
    assert captured["user_id"] == "user-1"
    assert captured["all_users"] is False
    assert captured.get("team_id") is None


def test_tunnel_stop_all_users_uses_configured_team_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        config = SimpleNamespace(user_id=None, team_id="team-1")

        async def list_tunnels_page(self, **kwargs: Any) -> Any:
            raise AssertionError("--all should not pre-list tunnels; it must scope the delete")

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"succeeded": ["t-owned", "t-other"], "failed": [], "message": "ok"}

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["tunnel", "stop", "--all", "--all-users", "--yes"])

    assert result.exit_code == 0, result.output
    assert "tunnel_ids" not in captured
    assert captured["team_id"] == "team-1"
    assert captured["all_users"] is True
    assert captured.get("user_id") is None


def test_tunnel_stop_by_status_uses_scoped_bulk_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        config = SimpleNamespace(user_id="user-1", team_id=None)

        async def list_tunnels_page(self, **kwargs: Any) -> Any:
            raise AssertionError("--status must scope the delete, not pre-list tunnels")

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"succeeded": ["t-disc"], "failed": [], "message": "ok"}

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    # Mixed case is accepted and normalized to the lowercase API enum value.
    result = runner.invoke(app, ["tunnel", "stop", "--status", "DISCONNECTED", "--yes"])

    assert result.exit_code == 0, result.output
    assert captured["status"] == "disconnected"
    assert captured["user_id"] == "user-1"
    assert captured["all_users"] is False
    assert "tunnel_ids" not in captured


def test_tunnel_stop_status_combines_with_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        config = SimpleNamespace(user_id="user-1", team_id=None)

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"succeeded": ["t-disc"], "failed": [], "message": "ok"}

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(
        app,
        ["tunnel", "stop", "--label", "dev", "--status", "disconnected", "--yes"],
    )

    assert result.exit_code == 0, result.output
    assert captured["labels"] == ["dev"]
    assert captured["status"] == "disconnected"
    assert captured["user_id"] == "user-1"


def test_tunnel_stop_invalid_status_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    result = runner.invoke(app, ["tunnel", "stop", "--status", "expired", "--yes"])

    assert result.exit_code == 1
    assert "--status must be one of" in result.output


def test_tunnel_stop_status_with_ids_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    result = runner.invoke(app, ["tunnel", "stop", "t-123", "--status", "disconnected", "--yes"])

    assert result.exit_code == 1
    assert "Tunnel IDs cannot be combined with --all, --label, or --status" in result.output


def test_tunnel_stop_all_exits_cleanly_when_nothing_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    captured: dict[str, Any] = {}

    class FakeTunnelClient:
        config = SimpleNamespace(user_id="user-1", team_id=None)

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            captured["called"] = True
            return {"succeeded": [], "failed": [], "message": "ok"}

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["tunnel", "stop", "--all", "--yes"])

    assert result.exit_code == 0, result.output
    assert captured.get("called") is True
    assert "Processed 0 tunnel(s)" in result.output


def test_tunnel_stop_all_requires_current_user_for_only_mine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    class FakeTunnelClient:
        config = SimpleNamespace(user_id=None, team_id=None)

        async def bulk_delete_tunnels(self, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("bulk delete should not be called without user_id")

        async def close(self) -> None:
            return None

    monkeypatch.setattr("prime_tunnel.core.client.TunnelClient", FakeTunnelClient)

    result = runner.invoke(app, ["tunnel", "stop", "--all", "--yes"])

    assert result.exit_code == 1
    assert "Cannot resolve current user ID" in result.output

"""Tests for the 'prime sandbox network pause|resume|checkpoints' commands."""

from unittest.mock import MagicMock

import pytest
from prime_cli.commands import sandbox as sandbox_commands
from prime_cli.main import app
from prime_sandboxes import APIError, LanNetworkCheckpoint, LanNetworkResume
from typer.testing import CliRunner

runner = CliRunner()

CHECKPOINT = LanNetworkCheckpoint.model_validate(
    {
        "id": "nc1",
        "network_id": "net1",
        "status": "PENDING",
        "members": [
            {"sandbox_id": "sbx1", "checkpoint_id": "ck1", "state": "FROZEN"},
            {"sandbox_id": "sbx2", "checkpoint_id": "ck2", "state": "PENDING"},
        ],
        "created_at": "2026-11-28T22:45:47Z",
        "updated_at": "2026-11-28T22:45:47Z",
    }
)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    client = MagicMock()
    monkeypatch.setattr(sandbox_commands, "APIClient", MagicMock())
    monkeypatch.setattr(sandbox_commands, "SandboxClient", MagicMock(return_value=client))
    return client


def test_pause_shows_members_and_warns_while_pending(client: MagicMock) -> None:
    client.pause_lan_network.return_value = CHECKPOINT
    result = runner.invoke(app, ["sandbox", "network", "pause", "net1", "--plain"])
    assert result.exit_code == 0, result.output
    client.pause_lan_network.assert_called_once_with("net1")
    assert "nc1" in result.output and "ck2" in result.output
    assert "still pausing" in result.output


def test_resume_reports_already_resumed_members(client: MagicMock) -> None:
    client.resume_lan_network.return_value = LanNetworkResume(
        network_id="net1",
        network_checkpoint_id="nc1",
        sandbox_ids=["sbx2"],
        already_resumed_sandbox_ids=["sbx1"],
    )
    result = runner.invoke(app, ["sandbox", "network", "resume", "net1", "nc1", "--plain"])
    assert result.exit_code == 0, result.output
    client.resume_lan_network.assert_called_once_with("net1", "nc1")
    assert "Resuming: sbx2" in result.output
    assert "Already resumed: sbx1" in result.output


def test_checkpoints_lists_or_shows_one(client: MagicMock) -> None:
    client.list_lan_network_checkpoints.return_value = [CHECKPOINT]
    result = runner.invoke(app, ["sandbox", "network", "checkpoints", "net1", "--plain"])
    assert result.exit_code == 0, result.output
    assert "nc1" in result.output and "PENDING" in result.output

    client.get_lan_network_checkpoint.return_value = CHECKPOINT
    result = runner.invoke(
        app, ["sandbox", "network", "checkpoints", "net1", "nc1", "-o", "json", "--plain"]
    )
    assert result.exit_code == 0, result.output
    client.get_lan_network_checkpoint.assert_called_once_with("net1", "nc1")
    assert '"status": "PENDING"' in result.output


def test_resume_error_exits_nonzero(client: MagicMock) -> None:
    client.resume_lan_network.side_effect = APIError("still pausing other members")
    result = runner.invoke(app, ["sandbox", "network", "resume", "net1", "nc1", "--plain"])
    assert result.exit_code == 1
    assert "still pausing" in result.output

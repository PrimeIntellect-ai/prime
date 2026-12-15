from types import SimpleNamespace

import pytest
from prime_cli.api import pods as pods_api
from prime_cli.api.pods import PodsClient, PodStatus
from prime_cli.commands import pods as pods_cmd
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()


def test_pods_cli_keeps_existing_pod_commands_without_create() -> None:
    help_result = runner.invoke(app, ["pods", "--help"], env={"COLUMNS": "200"})
    assert help_result.exit_code == 0, help_result.output
    for cmd in ("list", "status", "terminate", "history", "connect", "ssh"):
        assert cmd in help_result.output
    assert "create" not in help_result.output

    create_result = runner.invoke(app, ["pods", "create"])
    assert create_result.exit_code != 0


def test_pods_client_removes_create_and_keeps_read_delete_methods() -> None:
    assert not hasattr(PodsClient, "create")
    assert not hasattr(pods_api, "PodConfig")
    for method in ("list", "get_status", "get", "delete", "history"):
        assert callable(getattr(PodsClient, method))


def test_availability_and_disks_commands_removed() -> None:
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "availability" not in help_result.output
    assert "disks" not in help_result.output
    assert runner.invoke(app, ["availability"]).exit_code != 0
    assert runner.invoke(app, ["disks"]).exit_code != 0


def _setup_pod_ssh(
    monkeypatch,
    tmp_path,
    ssh_connection: str,
    *,
    returncode: int = 0,
):
    ssh_key = tmp_path / "id_ed25519"
    ssh_key.write_text("dummy-key")

    status = PodStatus(
        podId="pod-123",
        providerType="primecompute",
        status="ACTIVE",
        sshConnection=ssh_connection,
        ip="198.51.100.10",
    )

    class FakePodsClient:
        def __init__(self, _api_client) -> None:
            pass

        def get_status(self, pod_ids):
            assert pod_ids == ["pod-123"]
            return [status]

    commands: list[list[str]] = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(pods_cmd, "APIClient", lambda: object())
    monkeypatch.setattr(pods_cmd, "PodsClient", FakePodsClient)
    monkeypatch.setattr(pods_cmd, "Config", lambda: SimpleNamespace(ssh_key_path=str(ssh_key)))
    monkeypatch.setattr(pods_cmd.subprocess, "run", fake_run)
    return ssh_key, commands


@pytest.mark.parametrize(
    ("subcommand", "ssh_connection", "expected_port", "expected_host"),
    [
        ("ssh", "root@198.51.100.10 -p 2222", "2222", "root@198.51.100.10"),
        ("connect", "root@198.51.100.11", "22", "root@198.51.100.11"),
    ],
)
def test_pods_ssh_does_not_disable_host_key_checking(
    monkeypatch,
    tmp_path,
    subcommand: str,
    ssh_connection: str,
    expected_port: str,
    expected_host: str,
) -> None:
    ssh_key, commands = _setup_pod_ssh(monkeypatch, tmp_path, ssh_connection, returncode=0)

    result = runner.invoke(app, ["pods", subcommand, "pod-123"])
    assert result.exit_code == 0, result.output
    assert len(commands) == 1
    ssh_argv = commands[0]
    assert ssh_argv[0] == "ssh"
    assert ssh_argv[ssh_argv.index("-i") + 1] == str(ssh_key)
    assert ssh_argv[ssh_argv.index("-p") + 1] == expected_port
    assert ssh_argv[-2:] == ["--", expected_host]
    assert not any("StrictHostKeyChecking=no" in arg for arg in ssh_argv)
    assert not any("UserKnownHostsFile=/dev/null" in arg for arg in ssh_argv)


def test_pods_ssh_propagates_nonzero_exit_code(monkeypatch, tmp_path) -> None:
    _, commands = _setup_pod_ssh(
        monkeypatch, tmp_path, "root@198.51.100.10 -p 2222", returncode=255
    )

    result = runner.invoke(app, ["pods", "ssh", "pod-123"])
    assert result.exit_code == 255, result.output
    assert len(commands) == 1


def test_pods_ssh_places_leading_dash_host_after_end_of_options(monkeypatch, tmp_path) -> None:
    _, commands = _setup_pod_ssh(monkeypatch, tmp_path, "-oProxyCommand=id -p 2222", returncode=0)

    result = runner.invoke(app, ["pods", "ssh", "pod-123"])
    assert result.exit_code == 0, result.output
    assert len(commands) == 1
    ssh_argv = commands[0]
    assert ssh_argv[-2:] == ["--", "-oProxyCommand=id"]
    assert ssh_argv.index("--") < ssh_argv.index("-oProxyCommand=id")

from prime_cli.api import pods as pods_api
from prime_cli.api.pods import PodsClient
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()


def test_pods_cli_keeps_existing_pod_commands_without_create() -> None:
    help_result = runner.invoke(app, ["pods", "--help"], env={"COLUMNS": "200"})
    assert help_result.exit_code == 0, help_result.output
    for cmd in ("list", "status", "terminate", "history"):
        assert cmd in help_result.output
    assert "create" not in help_result.output

    create_result = runner.invoke(app, ["pods", "create"])
    assert create_result.exit_code != 0


def test_pods_ssh_and_connect_commands_removed() -> None:
    help_result = runner.invoke(app, ["pods", "--help"], env={"COLUMNS": "200"})
    assert help_result.exit_code == 0, help_result.output
    assert "ssh" not in help_result.output
    assert "connect" not in help_result.output
    assert runner.invoke(app, ["pods", "ssh"]).exit_code != 0
    assert runner.invoke(app, ["pods", "ssh", "pod-123"]).exit_code != 0
    assert runner.invoke(app, ["pods", "connect"]).exit_code != 0
    assert runner.invoke(app, ["pods", "connect", "pod-123"]).exit_code != 0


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

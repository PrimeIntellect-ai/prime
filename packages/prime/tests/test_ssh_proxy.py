import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from prime_cli.commands import sandbox, sandbox_ssh


def test_ssh_proxy_sends_session_prefix_then_relays_bytes():
    with socket.create_server(("127.0.0.1", 0)) as server:
        host, port = server.getsockname()
        process = subprocess.Popen(
            [sys.executable, "-m", "prime_cli.ssh_proxy", host, str(port), "session-1"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        with server.accept()[0] as connection:
            received = b""
            while not received.endswith(b"\n"):
                received += connection.recv(1024)
            assert received == b"PRIME-SSH-SESSION session-1\n"

            assert process.stdin is not None
            process.stdin.write(b"client bytes")
            process.stdin.flush()
            assert connection.recv(12) == b"client bytes"

            connection.sendall(b"server bytes")
            connection.shutdown(socket.SHUT_WR)

        assert process.stdout is not None
        assert process.stdout.read() == b"server bytes"
        assert process.wait(timeout=5) == 0


def test_ssh_command_authorizes_key_and_uses_session_proxy(monkeypatch, tmp_path):
    authorized_keys = []

    def create_ssh_session(_sandbox_id, public_key):
        authorized_keys.append(public_key)
        return SimpleNamespace(session_id="session-1", host="ssh.example.com", port=2222)

    client = SimpleNamespace(
        get=lambda _sandbox_id: SimpleNamespace(status="RUNNING"),
        create_ssh_session=create_ssh_session,
        close_ssh_session=lambda _sandbox_id, _session_id: None,
    )
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sandbox, "APIClient", lambda: object())
    monkeypatch.setattr(sandbox, "SandboxClient", lambda _api: client)
    # The ssh session setup lives in sandbox_ssh since the transport refactor.
    monkeypatch.setattr(sandbox_ssh.shutil, "which", lambda _command: "/usr/bin/tool")
    monkeypatch.setattr(sandbox_ssh.tempfile, "mkdtemp", lambda **_kwargs: str(tmp_path))
    monkeypatch.setattr(sandbox.subprocess, "run", run)

    with pytest.raises(typer.Exit) as exit_info:
        sandbox.ssh_connect("sbx-1", None, None)

    assert exit_info.value.exit_code == 0
    assert len(authorized_keys) == 1
    assert authorized_keys[0].startswith("ssh-ed25519 ")
    key_path = Path(commands[0][commands[0].index("-i") + 1])
    assert key_path.parent == tmp_path
    assert any("prime_cli.ssh_proxy" in arg for arg in commands[0])
    # A sandbox that reports no host key keeps the rolled-out options until
    # every sandbox reports one; the pin below is what secure sessions use.
    assert "StrictHostKeyChecking=no" in commands[0]
    assert "UserKnownHostsFile=/dev/null" in commands[0]


def test_ssh_command_pins_reported_host_key(monkeypatch, tmp_path):
    host_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHostKeyForTest"
    client = SimpleNamespace(
        get=lambda _sandbox_id: SimpleNamespace(status="RUNNING"),
        create_ssh_session=lambda _sandbox_id, _public_key: SimpleNamespace(
            session_id="session-1",
            host="ssh.example.com",
            port=2222,
            host_public_key=host_key,
        ),
        close_ssh_session=lambda _sandbox_id, _session_id: None,
    )
    commands = []
    known_hosts_read = []

    def run(command, **_kwargs):
        commands.append(command)
        known_hosts_read.append(Path(tmp_path / "known_hosts").read_text())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sandbox, "APIClient", lambda: object())
    monkeypatch.setattr(sandbox, "SandboxClient", lambda _api: client)
    monkeypatch.setattr(sandbox_ssh.shutil, "which", lambda _command: "/usr/bin/tool")
    monkeypatch.setattr(sandbox_ssh.tempfile, "mkdtemp", lambda **_kwargs: str(tmp_path))
    monkeypatch.setattr(sandbox.subprocess, "run", run)

    with pytest.raises(typer.Exit):
        sandbox.ssh_connect("sbx-1", None, None)

    command = commands[0]
    assert f"UserKnownHostsFile={tmp_path / 'known_hosts'}" in command
    assert "StrictHostKeyChecking=yes" in command
    assert "StrictHostKeyChecking=no" not in command
    assert known_hosts_read == [f"[ssh.example.com]:2222 {host_key}\n"]

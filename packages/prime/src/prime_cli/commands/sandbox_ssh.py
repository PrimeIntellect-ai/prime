"""Ephemeral SSH transport for VM sandboxes.

Shared by ``prime sandbox ssh`` and the sandbox-volume import flow:
generate an Ed25519 key, authorize it through the sandbox API, and expose the
connection parameters an external ssh/rsync command needs.
"""

import os
import shlex
import shutil
import sys
import tempfile
from contextlib import contextmanager
from typing import Iterator, NamedTuple, Optional

import typer
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from prime_sandboxes import SandboxClient

from ..utils import get_console

console = get_console()


class SandboxSshTransport(NamedTuple):
    """Connection parameters for one authorized ephemeral SSH session.

    The SSH username is the session id: the gateway routes by it.
    """

    user: str
    host: str
    port: int
    key_path: str
    proxy_command: str
    # known_hosts pinning the sandbox's reported host key; None when the
    # sandbox predates reporting one.
    known_hosts_path: Optional[str] = None

    def identity_args(self) -> list[str]:
        """Limit authentication to configured identities, including the session key."""
        return ["-i", self.key_path, "-o", "IdentitiesOnly=yes"]

    def host_key_args(self) -> list[str]:
        """Verify the sandbox's host key against the one the platform reported.

        The gateway hop is plain TCP, so without the pin anyone on the path
        could impersonate the sandbox.
        """
        if self.known_hosts_path:
            return [
                "-o",
                f"UserKnownHostsFile={self.known_hosts_path}",
                "-o",
                "StrictHostKeyChecking=yes",
            ]
        # ponytail: sandboxes whose sandboxd predates reporting its host key
        # get no pin; drop this branch once every running sandbox reports one.
        return ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]


@contextmanager
def ssh_transport(sandbox_client: SandboxClient, sandbox_id: str) -> Iterator[SandboxSshTransport]:
    """Yield an authorized SSH transport for a running VM sandbox.

    The key is written 0600 into a fresh temp directory. The session is
    revoked and the key removed on exit, both best effort.
    """
    if not shutil.which("ssh"):
        console.print("[red]Error:[/red] OpenSSH is required.")
        raise typer.Exit(1)

    sandbox = sandbox_client.get(sandbox_id)
    if sandbox.status != "RUNNING":
        from rich.markup import escape

        from .sandbox import _format_error_type, _format_termination_reason

        details: list[str] = [f"status: {sandbox.status}"]
        error_type = getattr(sandbox, "error_type", None)
        error_message = getattr(sandbox, "error_message", None)
        termination_reason = getattr(sandbox, "termination_reason", None)
        if error_type:
            details.append(f"error: {_format_error_type(error_type)}")
        elif termination_reason:
            details.append(f"reason: {_format_termination_reason(str(termination_reason))}")
        console.print(f"[red]Error:[/red] Sandbox is not running ({escape(', '.join(details))})")
        if error_message:
            console.print(f"[red]Details:[/red] {escape(str(error_message))}")
        if sandbox.status == "PAUSED":
            console.print(
                f"[yellow]Hint:[/yellow] Resume it with: prime sandbox resume {escape(sandbox_id)}"
            )
        raise typer.Exit(1)

    temp_dir = tempfile.mkdtemp(prefix="prime-ssh-")
    session_id: Optional[str] = None
    try:
        key_path = os.path.join(temp_dir, "id_ed25519")
        private_key = Ed25519PrivateKey.generate()
        key_fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(key_fd, "wb") as key_file:
            key_file.write(
                private_key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.OpenSSH,
                    serialization.NoEncryption(),
                )
            )
        public_key = (
            private_key.public_key()
            .public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
            .decode()
        )

        session = sandbox_client.create_ssh_session(sandbox_id, public_key)
        session_id = session.session_id
        known_hosts_path = None
        if host_public_key := getattr(session, "host_public_key", None):
            known_hosts_path = os.path.join(temp_dir, "known_hosts")
            # ssh looks port 22 up by bare host name, any other port as [host]:port.
            entry = session.host if session.port == 22 else f"[{session.host}]:{session.port}"
            with open(known_hosts_path, "w") as known_hosts:
                known_hosts.write(f"{entry} {host_public_key}\n")
            os.chmod(known_hosts_path, 0o600)
        yield SandboxSshTransport(
            user=session.session_id,
            host=session.host,
            port=session.port,
            key_path=key_path,
            proxy_command=shlex.join(
                [
                    sys.executable,
                    "-m",
                    "prime_cli.ssh_proxy",
                    session.host,
                    str(session.port),
                    session.session_id,
                ]
            ),
            known_hosts_path=known_hosts_path,
        )
    finally:
        if session_id:
            try:
                sandbox_client.close_ssh_session(sandbox_id, session_id)
            except Exception:
                pass
        shutil.rmtree(temp_dir, ignore_errors=True)

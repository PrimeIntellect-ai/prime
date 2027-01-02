"""`prime volumes`: named volumes for dedicated training runs (full-FT and SFT).

A volume is durable object storage owned by your team (or you), available
across clusters. `prime train config.toml --volume <name>` stages it for a
run and saves outputs under `runs/<runId>/`. It outlives every run.

Hosted SFT runs also read their dataset from the volume: the training
container mounts the volume read-only at `/volume`, so an SFT config's
`[data] name` must point at a path on the volume (e.g.
`/volume/datasets/<name>`, or the relative `datasets/<name>` — the
platform resolves it) before launch. This command manages the
volume lifecycle (create/list/expand/delete, plus `prime volumes ssh` for
read-write sessions). Upload local datasets with `prime volumes put`, or
import AWS S3 data with `prime volumes import`. For Hugging Face datasets,
use `prime volumes ssh <name> --read-write` and `hf download <repo>
--repo-type dataset --local-dir datasets/<name>` inside the session — the
trainer never downloads.
"""

import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from prime_cli import volume_objects
from prime_cli.api.training import HostedTrainingClient, VolumeTransfer
from prime_cli.core import APIClient, APIError, APITimeoutError, Config, NotFoundError
from prime_cli.volume_gateway import GatewayError, relay

from ..utils import (
    PlainTyper,
    confirm_or_skip,
    get_console,
    human_age,
    output_data_as_json,
    validate_output_format,
)
from .rl import VOLUME_DEFAULT_SIZE

app = PlainTyper(
    help="Manage volumes for training datasets, custom models, and shared files",
    no_args_is_help=True,
)
console = get_console()
err_console = get_console(stderr=True)


def _client() -> tuple[HostedTrainingClient, str | None]:
    return HostedTrainingClient(APIClient()), Config().team_id


# The API reports a volume's lifecycle in job terms (RUNNING etc.); say what
# it means for a volume. Unknown values pass through.
_STATUS_LABELS = {
    "RUNNING": "CREATED",
    "TERMINATING": "DELETING",
    "TOMBSTONED": "DELETE FAILED",
}


def status_label(status: str) -> str:
    return _STATUS_LABELS.get(status, status)


@app.command()
def create(
    name: str = typer.Argument(..., help="Volume name (lowercase letters, digits, '-')"),
    size: str = typer.Option(
        VOLUME_DEFAULT_SIZE, "--size", help="Size cap, e.g. 500Gi or 5Ti. Can grow later."
    ),
    cluster: str | None = typer.Option(
        None,
        "--cluster",
        help="(deprecated) Volumes are no longer tied to a cluster",
    ),
    warm: bool = typer.Option(
        True,
        "--warm/--no-warm",
        help="Start a read-only session in the background (stops after 30 min idle)",
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Create a volume for your team (or yourself if you have no team)."""
    validate_output_format(output, console)
    if cluster:
        err_console.print(
            "[yellow]Warning:[/yellow] --cluster is deprecated: "
            "volumes are no longer tied to a cluster."
        )
    client, team_id = _client()
    try:
        volume = client.create_volume(name, size, team_id=team_id, cluster=cluster, warm=warm)
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        if isinstance(e, APITimeoutError) or "already exists" in str(e):
            # A create the CLI gave up on still finishes server-side, so a
            # retry then reports the name as taken (ENG-7624).
            console.print(
                "A create that timed out may still have gone through: "
                f"run `prime volumes list` to check for {name!r} before retrying."
            )
        raise typer.Exit(1)
    if output == "json":
        output_data_as_json(volume.model_dump(by_alias=True), console)
        return
    console.print(
        f"[green]Volume {volume.name} ({volume.size}) is {status_label(volume.status)}.[/green]"
    )
    console.print(f"Use it with: prime train config.toml --volume {volume.name}")
    if warm:
        console.print(
            "If your account has a cluster allocation or your team owns a cluster, a "
            "read-only session starts in the background so `prime volumes ssh --read-only` "
            "is ready faster."
        )


@app.command("list")
def list_volumes(
    only_mine: bool = typer.Option(
        True,
        "--only-mine/--all-users",
        help="Show only volumes you created (default), or include all users in the selected team",
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List volumes you created in the selected account context.

    Use --all-users to include volumes created by other members of your team.
    """
    validate_output_format(output, console)
    client, team_id = _client()
    try:
        user_id = None
        if only_mine and team_id:
            # Resolve the caller with the same credentials as the volume request;
            # a cached user_id may belong to a different key or account context.
            identity = client.client.get("/user/whoami")
            data = identity.get("data")
            user_id = data.get("id") if isinstance(data, dict) else None
            if not isinstance(user_id, str) or not user_id.strip():
                raise APIError("Cannot determine the authenticated user from the API response.")
        volumes = client.list_volumes(team_id=team_id)
        # Omitting teamId would list only personal volumes, hiding the ones
        # you created for your team. The API has no creator filter, so keep
        # the selected team and filter its complete response by creator ID.
        if user_id:
            volumes = [v for v in volumes if v.created_by == user_id]
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    if output == "json":
        output_data_as_json([v.model_dump(by_alias=True) for v in volumes], console)
        return
    table = Table("Name", "Size", "Status", "Created", "Created by")
    for v in volumes:
        table.add_row(
            v.name,
            v.size or "-",
            status_label(v.status),
            v.created_at or "-",
            # Older backends send only the user id.
            Text(v.created_by_name or v.created_by_email or v.created_by or ""),
        )
    console.print(table)


@app.command()
def expand(
    name: str = typer.Argument(..., help="Volume name"),
    size: str = typer.Option(..., "--size", help="New size cap, larger than the current one"),
) -> None:
    """Raise a volume's size cap. Volumes can't shrink; runs already going
    keep the size they started with."""
    client, team_id = _client()
    try:
        volume = client.expand_volume(name, size, team_id=team_id)
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    console.print(f"[green]Volume {volume.name} is now {volume.size}.[/green]")


@app.command()
def delete(
    name: str = typer.Argument(..., help="Volume name"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Delete a volume and everything on it."""
    if not confirm_or_skip(f"Delete volume {name} and all data on it?", yes):
        raise typer.Exit(0)
    client, team_id = _client()
    try:
        client.delete_volume(name, team_id=team_id)
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    console.print(f"[green]Deleting volume {name}.[/green]")


# Explicitly parse the backend endpoint instead of passing an untrusted string
# to a shell. The same host/key/port can be used for sftp, scp and rsync.
_CONNECTION = re.compile(
    r"(?P<user>[a-zA-Z_][a-zA-Z0-9_-]*)@(?P<host>[a-zA-Z0-9.-]+)(?: -p (?P<port>[0-9]{1,5}))?"
)


def _session_dir() -> Path:
    """Where the CLI keeps volume-session ssh config and pinned host keys."""
    path = Path(Config().config_dir) / "volume-ssh"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _replace_block(text: str, alias: str, block: str) -> str:
    """ssh config text with the `Host <alias>` block replaced by `block`."""
    kept, skipping = [], False
    for line in text.splitlines():
        if line.startswith("Host "):
            skipping = line.split(None, 1)[1].strip() == alias
        if not skipping:
            kept.append(line)
    body = "\n".join(kept).strip()
    return (body + "\n\n" if body else "") + block


_DIRECT_HELP = "Connect over the tailnet even if the server offers a public gateway"
_GATEWAY_HOST = re.compile(r"[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?(\.[A-Za-z0-9-]+)*")
_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


def _gateway_of(session, direct: bool, ui=console):
    """The session's gateway as (host:port, sha256), or None to connect over
    the tailnet: `--direct`, no gateway offered, or an offer that does not look
    like a host, port and digest (it is written into the ssh config)."""
    gateway = getattr(session, "gateway", None)
    if direct or gateway is None:
        return None
    raw_pins = getattr(gateway, "cert_sha256_pins", None) or [gateway.cert_sha256]
    pins = [p.lower() for p in raw_pins if isinstance(p, str) and _SHA256_HEX.fullmatch(p)]
    if not (
        _GATEWAY_HOST.fullmatch(gateway.host)
        and 0 < gateway.port < 65536
        and len(pins) == len(raw_pins)
        and pins
    ):
        ui.print("[yellow]Ignoring an invalid gateway from the server.[/yellow]")
        return None
    return f"{gateway.host}:{gateway.port}", ",".join(dict.fromkeys(pins))


def _proxy_command(gateway: tuple[str, str], sni: str) -> str:
    """ProxyCommand running `prime volumes proxy` with the interpreter that runs
    this CLI (works from a pipx install, `uv run` or a venv). ssh expands `%`
    tokens in it; %h would be the tailnet name and the gateway routes on the
    short one, so the SNI is written out."""
    argv = [sys.executable, "-m", "prime_cli.main", "volumes", "proxy"]
    argv += ["--gateway", gateway[0], "--cert-sha256", gateway[1], sni]
    command = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
    return command.replace("%", "%%")


def _identity_agent(host: str) -> str | None:
    """The IdentityAgent the user's own ssh config sets for `host`, or None.
    `-F` skips ~/.ssh/config, so an agent configured there (1Password,
    Secretive) would be lost: ssh would fall back to SSH_AUTH_SOCK, find no
    private key for a `.pub` IdentityFile and fail with publickey."""
    try:
        out = subprocess.run(
            ["ssh", "-G", host],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        name, _, value = line.partition(" ")
        if name == "identityagent" and value:
            return value
    return None


def _key_hint(key: str) -> str:
    """What to check when ssh fails before the session's shell starts."""
    hint = (
        f"If ssh said 'Permission denied (publickey)': {key} must match your primary "
        "SSH key in the Platform dashboard (Dashboard -> Tokens -> SSH Keys)."
    )
    if key.endswith(".pub"):
        hint += (
            " It is a public key file, so an ssh agent must hold its private key: "
            "set IdentityAgent in ~/.ssh/config (the 1Password agent socket, for "
            "example) or export SSH_AUTH_SOCK."
        )
    return hint


def _write_ssh_config(
    session, alias: str, host: str, user: str, port: str, key: str, gateway=None
) -> Path:
    """Write the session's options ONCE into ~/.prime/volume-ssh/config under a
    short Host alias, so ssh, scp, sftp and rsync only need `-F <file> <alias>`.

    The platform returns the session pod's sshd host key, so it is pinned in
    a CLI-owned known_hosts with StrictHostKeyChecking=yes (host-key checking
    is never disabled; with no host key, ssh falls back to the user's own
    ~/.ssh/known_hosts). IdentitiesOnly: offer only the configured key, so a
    loaded ssh-agent can't exhaust MaxAuthTries first. `-F` also keeps the
    user's ~/.ssh/config (e.g. ControlMaster) out of these connections.

    With a `gateway` (from _gateway_of), ssh reaches HostName through
    `prime volumes proxy` instead of the tailnet; the pinned host key still
    matches because HostName stays the tailnet name.

    ponytail: blocks for ended sessions accumulate (a few lines each); prune
    them if the file ever gets noisy.
    """
    folder = _session_dir()
    lines = [
        f"Host {alias}",
        f"  HostName {host}",
        f"  User {user}",
        f"  Port {port}",
        f'  IdentityFile "{Path(key).as_posix()}"',
        "  IdentitiesOnly yes",
    ]
    if agent := _identity_agent(host):
        lines.append(f'  IdentityAgent "{agent.replace("%", "%%")}"')
    if gateway:
        lines.append(f"  ProxyCommand {_proxy_command(gateway, alias)}")
    if getattr(session, "host_public_key", None):
        known_hosts = folder / "known_hosts"
        entry = f"[{host}]:{port}" if port != "22" else host
        old = known_hosts.read_text().splitlines() if known_hosts.exists() else []
        pinned = [line for line in old if line.split(" ", 1)[0] != entry]
        pinned.append(f"{entry} {session.host_public_key}")
        known_hosts.write_text("\n".join(pinned) + "\n")
        known_hosts.chmod(0o600)
        lines += [f'  UserKnownHostsFile "{known_hosts.as_posix()}"', "  StrictHostKeyChecking yes"]
    config = folder / "config"
    existing = config.read_text() if config.exists() else ""
    config.write_text(_replace_block(existing, alias, "\n".join(lines) + "\n"))
    config.chmod(0o600)
    return config


def _shell_path(path: Path, home_var: str) -> str:
    """`path` as the user would type it: `~/...` (or `$HOME/...` inside
    double quotes) when it's under their home, else shell-quoted. On Windows
    there is no `~`/`$HOME` in cmd/PowerShell: forward-slash path in quotes."""
    if os.name == "nt":
        return f'"{path.as_posix()}"'
    try:
        rel = path.relative_to(Path.home())
    except ValueError:
        return shlex.quote(str(path))
    if any(c.isspace() for c in str(rel)) or any(c.isspace() for c in str(Path.home())):
        return shlex.quote(str(path))
    return f"{home_var}/{rel}"


# Terminal session states: the wait stops polling and reports them.
_DEAD_SESSION_STATES = (
    "FAILED",
    "STOPPED",
    "COMPLETED",
    "UNKNOWN",
    "TERMINATING",
    "TOMBSTONED",
)
# Session phases (newer backends) that will never publish an endpoint.
_DEAD_SESSION_PHASES = ("finalizing", "stopped", "failed")
# Consecutive failed status polls tolerated before giving up (5s apart).
_MAX_POLL_ERRORS = 6
# The platform allows a session up to 60m to come up: staging copies the
# volume's data from the bucket onto the session's disk first.
_SESSION_WAIT_SECONDS = 3600


def _waiting_text(session) -> str:
    """The spinner text for the session's phase (absent on older backends)."""
    phase = getattr(session, "phase", None)
    if phase == "creating":
        return "Creating SSH container..."
    if phase == "staging":
        progress = getattr(session, "progress", None)
        return "Copying data from bucket..." + (f" {escape(progress)}" if progress else "")
    return "Waiting for SSH connection to become available..."


def _wait_for_connection(client, name: str, session, team_id, ui=console):
    """Poll until the session publishes its SSH endpoint. Raises typer.Exit
    on a dead session, a timeout, or a status API that keeps failing; a
    single failed poll (network blip, 5xx) is retried.

    Poll until ready, then invoke local ssh. The spinner follows
    the session's phase (creating, then staging with rclone's progress).
    """
    errors = 0
    shown = _waiting_text(session)
    # No spinner off a terminal (console.status gives None): print each
    # phase change as a line instead.
    with ui.status(shown, spinner="dots") as spinner:
        deadline = time.monotonic() + _SESSION_WAIT_SECONDS
        while not session.ssh_connection and time.monotonic() < deadline:
            phase = getattr(session, "phase", None)
            if session.status in _DEAD_SESSION_STATES or phase in _DEAD_SESSION_PHASES:
                state = session.status if session.status in _DEAD_SESSION_STATES else str(phase)
                detail = f": {session.error_message}" if session.error_message else "."
                ui.print(f"[red]Session is {state.upper()}{escape(detail)}[/red]")
                raise typer.Exit(1)
            time.sleep(5)
            try:
                session = client.get_volume_session(name, session.id, team_id=team_id)
                errors = 0
            except APIError as exc:
                errors += 1
                if errors >= _MAX_POLL_ERRORS:
                    ui.print(f"[red]Error:[/red] {escape(str(exc))}")
                    raise typer.Exit(1) from exc
            text = _waiting_text(session)
            if text != shown:
                shown = text
                if spinner:
                    spinner.update(text)
                else:
                    ui.print(text)
    if not session.ssh_connection:
        ui.print("[red]Timed out waiting for SSH.[/red]")
        raise typer.Exit(1)
    return session


def _stop_quietly(client, name: str, session_id: str, team_id, ui=console) -> None:
    """Best-effort stop of a session this command created but never used."""
    try:
        client.stop_volume_session(name, session_id, team_id=team_id)
        ui.print(f"Stopped session {session_id}.")
    except Exception:
        ui.print(
            f"[yellow]Could not stop session {session_id}; run: "
            f"prime volumes stop {escape(name)} {session_id}[/yellow]"
        )


def _open_session(
    name: str,
    read_only: bool,
    direct: bool = False,
    allow_writable: bool = False,
    existing=None,
    from_ssh: bool = False,
    ui=console,
):
    """Create or reuse a session, wait for its endpoint and write the ssh
    config block. Returns (session, alias, key, config, via_gateway).

    `allow_writable` lets a read-only request reuse the caller's live
    read-write session. `existing` is a session the server already chose
    (the transfer route): it is used as is, and never stopped here.
    `from_ssh` adds the --read-only hint to a single-writer 409. `ui` is
    where progress goes (stderr when stdout carries data)."""
    key = Config().ssh_key_path
    if not key or not os.path.isfile(os.path.expanduser(key)):
        ui.print("[red]SSH key not found; use prime config set-ssh-key-path.[/red]")
        raise typer.Exit(1)
    key = os.path.expanduser(key)
    client, team_id = _client()
    if existing is not None:
        session = existing
    else:
        try:
            session = client.create_volume_session(
                name, read_only=read_only, allow_writable=allow_writable, team_id=team_id
            )
        except APIError as exc:
            # 409: one read-write session per volume (someone else's is live,
            # or an upload is in progress). Reported as is, never retried.
            detail = str(exc)
            ui.print(f"[red]Error:[/red] {escape(detail)}")
            if from_ssh and not read_only and "active read-write session" in detail:
                console.print(
                    f"Tip: prime volumes ssh {name} --read-only opens a read-only session",
                    markup=False,
                )
            raise typer.Exit(1) from exc
    mode = "read-only" if session.read_only else "read-write"
    reused = existing is not None or (allow_writable and not session.read_only)
    label = "Reusing session" if reused else "Session"
    ui.print(
        f"{label} {session.id} ({mode}). Stop with: prime volumes stop {escape(name)} {session.id}"
    )
    if writer := getattr(session, "live_view_of", None):
        ui.print(
            f"Live read-only view of {escape(writer)}, the run or session "
            "writing the volume: you see its files as they are now."
        )
    connected = False
    try:
        session = _wait_for_connection(client, name, session, team_id, ui)
        connected = True
    finally:
        # Never leave a session behind that this command created but never
        # connected to (a poll that kept failing, a timeout, Ctrl-C). The
        # platform's idle watchdog would reap it after 30 minutes anyway;
        # stopping it here is immediate. Best-effort.
        if not connected and existing is None:
            _stop_quietly(client, name, session.id, team_id, ui)
    match = _CONNECTION.fullmatch(session.ssh_connection)
    if not match or not 1 <= int(match.group("port") or 22) <= 65535:
        ui.print("[red]Invalid SSH endpoint returned by server.[/red]")
        raise typer.Exit(1)
    host = match.group("host")
    alias = host.split(".", 1)[0]
    gateway = _gateway_of(session, direct, ui)
    config = _write_ssh_config(
        session, alias, host, match.group("user"), match.group("port") or "22", key, gateway
    )
    return session, alias, key, config, gateway is not None


@app.command(name="ssh", no_args_is_help=True)
def ssh(
    name: str = typer.Argument(..., help="Volume name"),
    read_only: bool = typer.Option(False, "--read-only", "--read", help="Mount root read-only"),
    read_write: bool = typer.Option(
        False, "--read-write", "--write", help="Mount root read-write (default)"
    ),
    direct: bool = typer.Option(False, "--direct", help=_DIRECT_HELP),
) -> None:
    """SSH into a session mounting the volume."""
    if read_only and read_write:
        console.print("[red]Choose either --read-only or --read-write.[/red]")
        raise typer.Exit(2)
    session, alias, key, config, _ = _open_session(
        name, read_only=read_only, direct=direct, from_ssh=True
    )
    base = ["ssh", "-F", str(config), alias]
    console.print(
        f"[blue]Using SSH key:[/blue] {escape(_shell_path(Path(key), '~'))} "
        "[dim](change with: prime config set-ssh-key-path)[/dim]"
    )
    # Copyable examples. markup=False: Rich must not parse [..] in paths;
    # soft_wrap: it must not insert line breaks into commands. Read-only
    # sessions get downloads (uploads would fail on the RO mount),
    # read-write sessions get uploads.
    cfg_in_quotes = _shell_path(config, "$HOME")
    if session.read_only:
        src, dst = f"{alias}:/volume/FILE", "."
        easy = f"prime volumes get {name} FILE ."
    else:
        src, dst = "FILE", f"{alias}:/volume/"
        easy = f"prime volumes put {name} FILE /"
    if direct:
        easy += " --direct"
    console.print("Copy files (sftp works too):")
    console.print(f"  {easy}", soft_wrap=True, markup=False)
    console.print("Or raw (power users):")
    console.print(
        f'  rsync -av -e "ssh -F {cfg_in_quotes}" {src} {dst}', soft_wrap=True, markup=False
    )
    try:
        code = subprocess.run(base, check=False).returncode
    except OSError as exc:
        console.print(f"[red]Could not start SSH:[/red] {exc}")
        raise typer.Exit(1) from exc
    if not session.read_only:
        console.print("Changes are saved to the volume when the session stops.")
    console.print(
        "The session stops after 30 minutes idle. Stop it now with: "
        f"prime volumes stop {escape(name)} {session.id}"
    )
    if code == 255:  # ssh's own failure (auth, network), not the remote shell's
        console.print(_key_hint(_shell_path(Path(key), "~")), markup=False)
    if code:
        raise typer.Exit(code)


# Remote paths are passed to rsync/scp unquoted. Quoting isn't portable: GNU
# rsync >= 3.2.4 protects remote args itself (a quoted path would keep its
# quotes), openrsync and older rsync don't. So only characters that need no
# quoting on any remote shell are allowed.
_SAFE_REMOTE_SEGMENT = re.compile(r"[A-Za-z0-9._@%+=,:-]+")


def _remote_path(path: str, *, error_console=None) -> str:
    """Path under the volume root (/volume on the pod), normalized like
    posixpath: a leading "/" means the root, "." and empty segments are
    dropped and ".." climbs one level. A trailing "/" (or a final "." or
    "..") is kept as a trailing "/". Rejects a ".." that would climb out of
    the root, and any character that would need shell quoting (spaces, *,
    $, quotes, ...)."""
    errors = error_console or console
    parts: list[str] = []
    for p in path.split("/"):
        if p == "..":
            if not parts:
                errors.print(
                    f"[red]Invalid remote path {escape(repr(path))}: '..' climbs above "
                    "the volume root.[/red]"
                )
                raise typer.Exit(2)
            parts.pop()
        elif p not in ("", "."):
            parts.append(p)
    if not all(_SAFE_REMOTE_SEGMENT.fullmatch(p) for p in parts):
        errors.print(
            f"[red]Invalid remote path {escape(repr(path))}: use letters, digits and "
            "._-@%+=,: only (no spaces or shell characters). For other names, use "
            "`prime volumes ssh`.[/red]"
        )
        raise typer.Exit(2)
    _refuse_long("/".join(parts), shown=path, error_console=errors)
    into = path.endswith("/") or path.rsplit("/", 1)[-1] in (".", "..")
    return "/volume/" + "/".join(parts) + ("/" if parts and into else "")


# Bytes, UTF-8: a segment over NAME_MAX fails mkdir (ENAMETOOLONG) when a
# session stages the volume onto its PVC, partway through; R2 caps a key at
# 1024. The platform refuses the same (platform#6358).
_MAX_SEGMENT, _MAX_KEY = 255, 1024


def _refuse_long(rel: str, prefix: str = "", shown: str = "", *, error_console=None) -> None:
    """Exit if a "/"-segment of `rel` is over _MAX_SEGMENT bytes, or the
    object key `prefix + rel` over _MAX_KEY. `shown` names the path in the
    message (default `rel`). surrogateescape counts an undecodable local
    name's raw bytes."""
    seg = max(len(s.encode("utf-8", "surrogateescape")) for s in rel.split("/"))
    key = len((prefix + rel).encode("utf-8", "surrogateescape"))
    if seg > _MAX_SEGMENT:
        why = f"a name is {seg} bytes (at most {_MAX_SEGMENT})"
    elif key > _MAX_KEY:
        why = f"the full path is {key} bytes (at most {_MAX_KEY})"
    else:
        return
    suffix = "" if error_console is err_console else " Nothing was copied."
    (error_console or console).print(
        f"[red]Path too long: {escape(shown or rel)}: {why}.{suffix}[/red]"
    )
    raise typer.Exit(2)


def _transfer_failed(code: int, via_gateway: bool) -> None:
    """The connectivity hint a failed transfer (or symlink check) reports."""
    if via_gateway:
        reach = "that you can reach the gateway (outbound TCP 443)"
    else:
        reach = "your network connection and that the session is running"
    console.print(f"[red]Transfer failed.[/red] Check {reach} and the path exists.")
    if code == 255:
        console.print(
            "ssh itself failed: also check that your SSH key (prime config "
            "set-ssh-key-path) matches your primary key in Dashboard -> Tokens -> SSH Keys."
        )
    raise typer.Exit(code)


def _local_tree_has_symlink(path: str) -> bool:
    """True if `path` itself or anything under it is a symlink. os.walk
    (followlinks=False) lists symlinked directories but never enters them,
    so every entry in the tree is checked and no link is followed."""
    if os.path.islink(path):
        return True
    if not os.path.isdir(path):
        return False
    return any(
        os.path.islink(os.path.join(root, name))
        for root, dirs, files in os.walk(path, followlinks=False)
        for name in dirs + files
    )


def _remote_tree_has_symlink(alias: str, config: Path, remote: str, via_gateway: bool) -> bool:
    """True if `remote` (on the session pod) or anything under it is a
    symlink. One ssh call: the pod's BusyBox find supports -type l and
    tests the starting point too, and `head` caps the output and makes the
    pipeline report 0 even when find hits many links. `remote` is limited
    to shell-safe characters by _remote_path, so it needs no quoting."""
    check = subprocess.run(
        ["ssh", "-F", str(config), alias, f"find {remote} -type l | head -n 1"],
        check=False,
        capture_output=True,
        text=True,
    )
    if check.returncode:
        _transfer_failed(check.returncode, via_gateway)
    return bool(check.stdout.strip())


# One TCP stream tops out well below the path's capacity (~14 MB/s single vs
# ~33 MB/s over 4 streams on rft-telus, ENG-6450), so a directory's files are
# split across this many concurrent rsyncs.
# ponytail: files are the unit of split, so one huge file stays single-stream;
# chunk large files if that ever matters.
_STREAMS = 4


def _split(entries: list[tuple[int, str]], n: int) -> list[list[str]]:
    """Largest first onto the least-loaded bucket, so buckets end up about
    the same size in bytes. Empty buckets are dropped."""
    buckets: list[list[str]] = [[] for _ in range(n)]
    loads = [0] * n
    for size, path in sorted(entries, reverse=True):
        i = loads.index(min(loads))
        buckets[i].append(path)
        loads[i] += size
    return [b for b in buckets if b]


def _rsync_base(path: str) -> str:
    """The directory a --files-from list is relative to, keeping rsync's
    source layout: "dir/" copies the contents of dir, "dir" copies dir
    itself, so its entries are listed as "dir/..." under dir's parent."""
    if path.endswith("/"):
        return path
    return (os.path.dirname(path) or ".") + "/"


def _local_entries(path: str) -> list[tuple[int, str]] | None:
    """(size, file) for everything but directories under a local directory,
    relative to its rsync base. Symlinks count as files (rsync -a copies them
    as links). None when `path` is not a directory or a name has a newline,
    which a --files-from list cannot carry."""
    if os.path.islink(path) or not os.path.isdir(path):
        return None
    base = _rsync_base(path)
    files = []
    try:
        # An unreadable directory: None, and the one plain rsync reports it
        # (os.walk would silently leave its files out of the lists).
        for root, subdirs, names in os.walk(path, followlinks=False, onerror=_raise):
            for entry in subdirs + names:
                full = os.path.join(root, entry)
                rel = os.path.relpath(full, base)
                if "\n" in rel:
                    return None
                if os.path.islink(full) or not os.path.isdir(full):
                    files.append((os.lstat(full).st_size, rel))
    except OSError:
        return None
    return files


def _raise(exc: OSError) -> None:
    """os.walk's onerror: fail on an unreadable directory instead of
    skipping it."""
    raise exc


def _remote_entries(alias: str, config: Path, remote: str) -> list[tuple[int, str]] | None:
    """Like _local_entries, for a directory on the session pod. One ssh call:
    BusyBox find + stat (stat does not follow links). None if the listing
    fails or `remote` is not a directory; the caller then falls back to one
    rsync, which reports the error itself. `remote` is shell-safe
    (_remote_path)."""
    listing = subprocess.run(
        [
            "ssh",
            "-F",
            str(config),
            alias,
            f"find {remote} -mindepth 1 -exec stat -c '%s|%F|%n' {{}} +",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if listing.returncode or not listing.stdout:
        return None
    base = _rsync_base(remote)
    root = remote.rstrip("/") + "/"
    files = []
    for line in listing.stdout.splitlines():
        size, kind, full = line.split("|", 2)
        if not full.startswith(root):
            return None  # a name with a newline split across lines
        if kind != "directory":
            files.append((int(size), os.path.relpath(full, base)))
    return files


def _parallel_rsync(
    cmd: list[str], tree: list[str], src: str, dst: str, files: list[tuple[int, str]]
) -> int | None:
    """Run the transfer as up to _STREAMS rsyncs, each given its share of the
    files with --files-from (on macOS openrsync and GNU rsync alike). First,
    one rsync copies only the directory tree (`tree` is the transfer's own
    source and destination, filtered to directories), so the parallel ones
    never race to mkdir the same path (GNU rsync fails one of them with code
    11), and empty directories are kept. Not a "." entry in --files-from:
    openrsync recurses into it and copies every file single-stream. None
    when there are too few files to split. Returns the first non-zero exit
    code, else 0."""
    buckets = _split(files, _STREAMS)
    if len(buckets) < 2:
        return None
    console.print(f"Transferring {len(files)} files over {len(buckets)} parallel streams")
    with tempfile.TemporaryDirectory() as tmp:

        def listed(i: int, paths: list[str]) -> list[str]:
            listfile = Path(tmp) / f"files-{i}"
            listfile.write_text("".join(f"{p}\n" for p in paths))
            return [*cmd, f"--files-from={listfile}", src, dst]

        dirs_only = [*cmd, "--include=*/", "--exclude=*", *tree]
        if code := subprocess.run(dirs_only, check=False).returncode:
            return code
        procs = [subprocess.Popen(listed(i, b)) for i, b in enumerate(buckets)]
        codes = [p.wait() for p in procs]
    return next((c for c in codes if c), 0)


# The most top-level names a root put may write (the route refuses more).
_ROOT_PUT_MAX_ENTRIES = 256


def _top_names(local: str, rel: str) -> list[str]:
    """The sorted top-level volume names `put LOCAL REL` writes: REL's first
    segment, or for a root put the source's basename, or its children for
    "dir/" contents semantics."""
    if rel:
        return [rel.split("/", 1)[0]]
    if os.path.isdir(local) and _copies_contents(local):
        return sorted(os.listdir(local))
    return [os.path.basename(os.path.normpath(local))]


def _refuse_runs(local: str, rel: str) -> list[str] | None:
    """Exit if a put would write under runs/: run outputs live there, and a
    session's sync and staging leave runs/ alone, so such a put would be lost
    or clobber a run. `rel` is the volume-relative destination. Also exit if
    a root put would write more top-level names than the route takes.
    Returns the `entries` a root put sends the route (None otherwise)."""
    top = _top_names(local, rel)
    if "runs" in top:
        console.print("[red]runs/ holds run outputs and is read-only; put elsewhere.[/red]")
        raise typer.Exit(2)
    if rel:
        return None
    for name in top:
        _refuse_long(name)
    if len(top) > _ROOT_PUT_MAX_ENTRIES:
        console.print(
            f"[red]A put to the volume root writes at most {_ROOT_PUT_MAX_ENTRIES} top-level "
            f"names; this one writes {len(top)}. Put into a subdirectory instead.[/red]"
        )
        raise typer.Exit(2)
    return top


def _copies_contents(local: str) -> bool:
    """rsync's rule: "dir/" and "dir/." (and "." or "..") copy a directory's
    contents, "dir" copies the directory itself. The raw basename, not the
    normpath one, which would turn "dir/." into "dir"."""
    return local.endswith(("/", os.sep)) or os.path.basename(local) in (".", "..")


def _refuse_bad_local(local: str, upload: bool) -> None:
    """Exit before the route call (a put route reserves the volume's upload
    window for the credential lease) when the transfer is bound to fail
    locally: a put source that is missing, a symlink or unreadable, or a get
    destination that cannot be written."""
    if upload:
        # A top-level link would be followed by the direct upload (and by
        # scp), but copied as a link by rsync; refuse it on both routes.
        if os.path.islink(local):
            console.print(f"[red]{escape(local)} is a symlink; pass the path it points to.[/red]")
            raise typer.Exit(1)
        if not (os.path.isfile(local) or os.path.isdir(local)):
            console.print(f"[red]No such file or directory: {escape(local)}[/red]")
            raise typer.Exit(1)
        mode = os.R_OK | (os.X_OK if os.path.isdir(local) else 0)
        if not os.access(local, mode):
            console.print(f"[red]Permission denied: {escape(local)}[/red]")
            raise typer.Exit(1)
        return
    # The nearest existing path must be a directory we can create in (or
    # `local` itself, an existing file that gets overwritten).
    probe = os.path.abspath(local)
    while not os.path.lexists(probe):
        probe = os.path.dirname(probe)
    if probe == os.path.abspath(local) and not os.path.isdir(probe):
        probe = os.path.dirname(probe)
    if not (os.path.isdir(probe) and os.access(probe, os.W_OK | os.X_OK)):
        console.print(f"[red]Cannot write to {escape(local)}[/red]")
        raise typer.Exit(1)


def _transfer(
    name: str, read_only: bool, remote: str, local: str, upload: bool, direct: bool
) -> None:
    remote = _remote_path(remote)
    rel = remote.removeprefix("/volume/")
    _refuse_bad_local(local, upload)
    entries = _refuse_runs(local, rel) if upload else None
    client, team_id = _client()
    mode = "put" if upload else "get"
    try:
        # A get reads live while a run or session holds the volume.
        route = client.route_volume_transfer(
            name, mode, rel, entries, team_id=team_id, live=not upload
        )
    except NotFoundError:
        route = None  # an older backend: always through a session
    except APIError as exc:
        # 409 (single writer: another read-write session or an upload is
        # live, or yours uses an old key) or 400 (e.g. a root put's
        # entries refused): report it; only a 404 falls back.
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    if route is not None and route.via == "r2":
        if note := getattr(route, "note", None):
            console.print(f"[yellow]Note:[/yellow] {escape(note)}")
        _r2_transfer(client, name, team_id, route, rel, local, upload, entries)
        return
    existing = route.session if route is not None else None
    rsync = shutil.which("rsync")
    if not (shutil.which("ssh") and (rsync or shutil.which("scp"))):
        console.print("[red]ssh and scp (or rsync) are required; install the OpenSSH client.[/red]")
        raise typer.Exit(1)
    if not rsync:
        console.print(
            "rsync not found, using scp (full copy; install rsync for incremental transfers)"
        )
    # A relative local path starting with "-" would be parsed as an option, and
    # one containing ":" as a HOST:PATH remote operand, by rsync and scp alike.
    # A "./" prefix makes it a plain local path for every implementation
    # (more portable than relying on each tool's "--").
    if not os.path.isabs(local) and (local.startswith("-") or ":" in local):
        local = "./" + local
    session, alias, _key, config, via_gateway = _open_session(
        name,
        read_only=read_only,
        direct=direct,
        allow_writable=read_only,
        existing=existing,
    )
    if rsync:
        ssh_cmd = shlex.join(["ssh", "-F", str(config)])
        # A flag subset both sides take: macOS's openrsync (the laptop) and the
        # pod's Alpine GNU rsync. --partial-dir (implies --partial) parks an
        # interrupted file in <dest>/.rsync-partial/ instead of under its final
        # name, and a rerun resumes from the parked file in either direction.
        cmd = [rsync, "-a", "-v", "--partial-dir=.rsync-partial", "-e", ssh_cmd]
    else:
        # scp -r FOLLOWS symlinks and copies their TARGETS; rsync -a copies
        # them as links. Refuse a source containing one instead of letting
        # what gets copied depend on which tool is installed (on upload, a
        # link could copy files from outside the tree, e.g. ~/.ssh).
        if upload:
            linked = _local_tree_has_symlink(local)
        else:
            linked = _remote_tree_has_symlink(alias, config, remote, via_gateway)
        if linked:
            console.print(
                "[red]The source contains symbolic links, which scp would follow "
                "(it copies their targets). Install rsync, which copies links as "
                "links, or remove the links.[/red]"
            )
            raise typer.Exit(1)
        cmd = ["scp", "-r", "-F", str(config)]
        # rsync copies a directory's CONTENTS when the source ends in "/";
        # scp would copy the directory itself. "dir/." gives scp rsync's
        # layout, so the result doesn't depend on which tool is installed.
        if upload and local.endswith(("/", os.sep)):
            local += "."
        elif not upload and remote.endswith("/"):
            remote += "."
    remote_arg = f"{alias}:{remote}"
    try:
        if rsync:
            if upload:
                entries = _local_entries(local)
                src, dst = _rsync_base(local), remote_arg
            else:
                entries = _remote_entries(alias, config, remote)
                src, dst = f"{alias}:{_rsync_base(remote)}", local
            tree = [local, remote_arg] if upload else [remote_arg, local]
            code = _parallel_rsync(cmd, tree, src, dst, entries) if entries else None
            if code is not None:
                if code:
                    _transfer_failed(code, via_gateway)
                return
        cmd += [local, remote_arg] if upload else [remote_arg, local]
        code = subprocess.run(cmd, check=False).returncode
    except OSError as exc:
        console.print(f"[red]Could not start transfer:[/red] {exc}")
        raise typer.Exit(1) from exc
    if code:
        _transfer_failed(code, via_gateway)


# --- Direct get/put against the volume's R2 prefix (ENG-6585) --------------
# With no live session of the caller's on the volume, the platform hands out
# credentials scoped to the volume's prefix and the CLI talks to R2 itself:
# no pod to wait for. Path layout mirrors the rsync commands above.

# Files in flight at once, and parts in flight per file (multipart).
_R2_FILE_WORKERS = 8
_R2_PART_WORKERS = 4
_R2_PART_SIZE = 64 * 1024 * 1024


def _r2_client(refresh, route):
    """An S3 client for R2 with the route's credentials. botocore refreshes
    them through `refresh` (a new route call) before `expiresAt`, so a
    transfer longer than the credential TTL keeps going."""
    import boto3
    from botocore.config import Config as BotoConfig
    from botocore.credentials import RefreshableCredentials
    from botocore.session import get_session

    def metadata(r) -> dict:
        return {
            "access_key": r.access_key_id,
            "secret_key": r.secret_access_key,
            "token": r.session_token,
            "expiry_time": r.expires_at,
        }

    def fetch() -> dict:
        # A refresh can be refused too (409: a teammate started a read-write
        # session); RuntimeError is what _r2_transfer reports as a failure.
        try:
            r = refresh()
        except APIError as exc:
            raise RuntimeError(str(exc)) from exc
        if r.via != "r2":
            raise RuntimeError("a session started on the volume; rerun the command")
        return metadata(r)

    core = get_session()
    if route.expires_at:
        # botocore's default windows (refresh 15 min before expiry) would
        # refresh 15-minute put credentials on every request.
        core._credentials = RefreshableCredentials.create_from_metadata(
            metadata(route),
            fetch,
            "prime-volumes-transfer",
            advisory_timeout=5 * 60,
            mandatory_timeout=2 * 60,
        )
    else:
        core.set_credentials(route.access_key_id, route.secret_access_key, route.session_token)
    return boto3.Session(botocore_session=core).client(
        "s3",
        endpoint_url=route.endpoint,
        region_name="auto",
        config=BotoConfig(
            signature_version="s3v4",
            max_pool_connections=_R2_FILE_WORKERS * _R2_PART_WORKERS,
        ),
    )


def _r2_keys(s3, bucket: str, prefix: str):
    """(key, size) of every object under `prefix`."""
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"], obj["Size"]


def _r2_is_dir(s3, bucket: str, prefix: str) -> bool:
    page = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
    return bool(page.get("Contents"))


def _r2_head(s3, bucket: str, key: str) -> dict | None:
    """The object's HEAD response, or None if there is no such object."""
    from botocore.exceptions import ClientError

    try:
        return s3.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def _storage_error(exc: Exception, path: str, fallback: str) -> str:
    from boto3.exceptions import Boto3Error
    from botocore.exceptions import BotoCoreError, ClientError

    if not isinstance(exc, (Boto3Error, BotoCoreError, ClientError)):
        return str(exc)
    cause = exc if isinstance(exc, ClientError) else exc.__context__
    code = cause.response.get("Error", {}).get("Code") if isinstance(cause, ClientError) else None
    if code in ("404", "NoSuchKey", "NotFound"):
        return f"No such file on the volume: {path}"
    if code in ("403", "AccessDenied"):
        return "Access denied to that path on the volume."
    return fallback


def _put_plan(s3, bucket: str, prefix: str, local: str, rel: str):
    """(local file, key, size) for `put LOCAL REL`, laid out like
    `rsync -a LOCAL host:/volume/REL`: a file lands at REL, or inside it when
    REL is the root, ends in "/" or is an existing directory; a directory
    lands inside REL as itself ("dir") or as its contents ("dir/").
    Symlinks inside a directory are skipped (R2 has no links, and following
    them could upload files from outside the tree). An empty directory is a
    zero-byte "name/" marker object (local None), as rclone's s3 backend
    reads one. Returns (plan, skipped)."""
    if not os.path.isdir(local):  # a file: _refuse_bad_local checked it exists
        base = rel.rstrip("/")
        into = not base or rel.endswith("/") or _r2_is_dir(s3, bucket, f"{prefix}{base}/")
        key = f"{base}/{os.path.basename(local)}".lstrip("/") if into else base
        return [(local, prefix + key, os.path.getsize(local))], 0
    dest = rel.rstrip("/") + "/" if rel.rstrip("/") else ""
    if not _copies_contents(local):
        dest += os.path.basename(os.path.normpath(local)) + "/"
    plan, skipped = [], 0
    for root, dirs, files in os.walk(local, followlinks=False, onerror=_raise):
        empty = True
        for entry in dirs + files:
            full = os.path.join(root, entry)
            if os.path.islink(full):
                skipped += 1
            elif os.path.isdir(full):
                empty = False
            elif os.path.isfile(full):
                empty = False
                key = dest + Path(os.path.relpath(full, local)).as_posix()
                plan.append((full, prefix + key, os.path.getsize(full)))
        sub = Path(os.path.relpath(root, local)).as_posix()
        key = dest if sub == "." else f"{dest}{sub}/"
        if empty and key:  # not the root itself: it always exists
            plan.append((None, prefix + key, 0))
    return plan, skipped


def _refuse_file_dir_clash(s3, bucket: str, prefix: str, keys: list[str]) -> None:
    """Exit if the upload would leave an object and objects under it as a
    "directory" (R2 allows both, a filesystem can't hold them, so a get or a
    session's staging would fail or drop one): a planned key's ancestor that
    is an object, or a planned key that already has objects under it. The
    ancestors above the plan's common root are HEADed (a few: its depth);
    everything under that root is checked against one listing."""
    rels = [k[len(prefix) :] for k in keys]
    if not rels:
        return
    root = posixpath.commonpath(rels)
    parts = root.split("/") if root else []
    # With one key the root is that file (or, for a marker, that directory);
    # with several it is a directory.
    for i in range(1, len(parts) + (len(rels) > 1 or rels[0].endswith("/"))):
        if _r2_head(s3, bucket, prefix + "/".join(parts[:i])) is not None:
            _clash("/".join(parts[:i]), "a file", "a directory")
    planned = set(rels)
    planned_dirs = {r.rsplit("/", i)[0] for r in rels for i in range(1, r.count("/") + 1)}
    # ponytail: lists everything under the common root (the whole volume for
    # `put dir/ /`); HEAD per planned directory if that gets slow.
    for key, _ in _r2_keys(s3, bucket, prefix + root + "/" if root else prefix):
        rel = key[len(prefix) :]
        if not rel.endswith("/") and rel in planned_dirs:
            _clash(rel, "a file", "a directory")
        segs = rel.split("/")
        for i in range(1, len(segs)):
            if "/".join(segs[:i]) in planned:
                _clash("/".join(segs[:i]), "a directory", "a file")


def _clash(rel: str, is_: str, would_be: str) -> None:
    console.print(
        f"[red]/{escape(rel)} is {is_} on the volume; this upload would also make it "
        f"{would_be}. Remove it or put elsewhere.[/red]"
    )
    raise typer.Exit(1)


def _get_plan(s3, bucket: str, prefix: str, rel: str, local: str):
    """(key, local file, size, HEAD or None) for `get REL LOCAL`, laid out like
    `rsync -a host:/volume/REL LOCAL`: a file lands at LOCAL, or inside it
    when LOCAL is a directory or ends in "/"; a directory lands inside LOCAL
    as itself ("dir") or as its contents ("dir/", or the root). A "name/"
    marker object is an (empty) directory: its key ends in "/". Keys that
    would escape LOCAL ("..", empty segments) and the sessions' sync markers
    are skipped. Returns (plan, skipped)."""
    base = rel.rstrip("/")
    if base and not rel.endswith("/"):
        head = _r2_head(s3, bucket, prefix + base)
        if head is not None:
            if os.path.isdir(local) or local.endswith(("/", os.sep)):
                local = os.path.join(local, base.rsplit("/", 1)[-1])
            return [(prefix + base, local, head["ContentLength"], head)], 0
    folder = f"{prefix}{base}/" if base else prefix
    into = local if not base or rel.endswith("/") else os.path.join(local, base.rsplit("/", 1)[-1])
    plan, skipped = [], 0
    for key, size in _r2_keys(s3, bucket, folder):
        sub = key[len(folder) :]
        if f"{base}/{sub}".lstrip("/").startswith("runs/.sessions/"):
            continue
        parts = sub.removesuffix("/").split("/") if sub else []  # []: the folder's marker
        if any(p in ("", ".", "..") for p in parts) or any("\\" in p for p in parts):
            skipped += 1
            continue
        plan.append((key, os.path.join(into, *parts), size, None))
    if not plan and not skipped:
        console.print(f"[red]No such file or directory on the volume: /{escape(base)}[/red]")
        raise typer.Exit(1)
    return plan, skipped


def _refuse_linked_dest(local: str, paths) -> None:
    """Exit before a get writes anything if an existing component below the
    destination LOCAL on a planned path is a symlink (e.g. out/sub ->
    /elsewhere, or the file itself): the download would follow it and write
    outside LOCAL. LOCAL itself may be a link the user chose."""
    seen = set()
    for path in paths:
        rel = os.path.relpath(path, local)
        if rel == ".":
            continue
        cur = local
        for part in Path(rel).parts:
            cur = os.path.join(cur, part)
            if cur in seen:
                continue
            seen.add(cur)
            if os.path.islink(cur):
                console.print(
                    f"[red]{escape(cur)} is a symlink inside the destination; the get would "
                    "write through it. Remove it or get elsewhere.[/red]"
                )
                raise typer.Exit(1)
            if not os.path.lexists(cur):
                break


def _rclone_metadata(path: str) -> dict:
    """User metadata rclone's s3 backend reads for an object whose ETag is
    not an MD5 (a multipart upload): "md5chksum" (base64 of the raw MD5) and
    "mtime" (unix seconds, up to 9 decimals, trailing zeros dropped, as
    swift.TimeToFloatString writes it). Without them `rclone sync
    --checksum` / `rclone check` see no hash and treat the file as equal."""
    import base64
    import hashlib

    ns = os.stat(path).st_mtime_ns
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "md5").digest()
    mtime = f"{ns // 10**9}.{ns % 10**9:09d}".rstrip("0").rstrip(".")
    return {"md5chksum": base64.b64encode(digest).decode(), "mtime": mtime}


def _restore_mtime(path: str, head: dict) -> None:
    """Give a downloaded file the mtime (and atime, as rclone does) in its
    rclone "mtime" metadata, else its LastModified, like `rsync -a`."""
    from decimal import Decimal

    try:
        ns = int(Decimal((head.get("Metadata") or {}).get("mtime")) * 10**9)
        os.utime(path, ns=(ns, ns))
        return
    except (TypeError, ArithmeticError, ValueError):  # missing or unparseable
        pass
    if modified := head.get("LastModified"):
        os.utime(path, (modified.timestamp(), modified.timestamp()))


def _release_lease(client, name: str, lease: str, team_id) -> None:
    """End a direct put's upload lease. Best-effort: an unreleased lease
    expires on its own (15 minutes), so a failure only gets a dim note."""
    try:
        client.release_volume_transfer(name, lease, team_id=team_id)
    except NotFoundError:
        pass  # a backend without the release route
    except Exception as exc:  # noqa: BLE001 - never fail the put over this
        console.print(f"[dim]Upload lease not released ({escape(str(exc))}); it expires.[/dim]")


def _run_r2_jobs(jobs, verb: str) -> None:
    """Run `jobs` ((size, fn(callback)) pairs) on a thread pool with one
    progress line: files done, bytes, rate, ETA. The first failure cancels
    what has not started and is re-raised."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from rich.filesize import decimal
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    total = sum(size for size, _ in jobs)
    console.print(f"{verb} {len(jobs)} files ({decimal(total)})")
    columns = (
        TextColumn("{task.fields[files]}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
    )
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("", total=total, files=f"0/{len(jobs)} files")

        def advance(n: int) -> None:
            progress.advance(task, n)

        pool = ThreadPoolExecutor(_R2_FILE_WORKERS)
        try:
            futures = [pool.submit(fn, advance) for _, fn in jobs]
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                progress.update(task, files=f"{done}/{len(jobs)} files")
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def _read_route(client, name: str, team_id, live: bool = False):
    """A root get's route: read-only credentials on the whole volume, or
    (`live`) a session onto the volume as its writer has it now."""
    try:
        route = client.route_volume_transfer(name, "get", "", None, team_id=team_id, live=live)
    except APIError as exc:
        raise RuntimeError(str(exc)) from exc
    if route.via != "r2" and not live:
        raise RuntimeError("a session started on the volume; rerun the command")
    return route


class _Live:
    """ls/du/cat's source while a run or read-write session holds the volume:
    the session (a live view of it, or the caller's own read-write one) and
    its ssh config. Commands run there with `run`."""

    def __init__(self, name: str, route):
        self.session, self.alias, _key, self.config, _ = _open_session(
            name, read_only=True, existing=route.session, ui=err_console
        )
        if not self.session.live_view_of:  # _open_session announced a live view
            err_console.print("Reading live from your read-write session.")

    def run(self, command: str, **kw) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["ssh", "-F", str(self.config), self.alias, command], check=False, **kw
        )


# Exit status of the remote commands below for a path that isn't there.
_LIVE_MISSING = 3
# One record per entry, NUL-terminated: size|type|mtime, a newline, then
# the path. A name may contain newlines and |, so a line can never bound a
# record, and BusyBox stat has no NUL escape — the shell loop prints the
# records' terminators itself, one process per find batch.
_RECORD = 'stat -c "%s|%F|%Y" "$f"; printf "%s\\0" "$f"'


def _live_stat(live: _Live, rel: str, *, depth: str) -> list[tuple[str, int, bool, int]]:
    """(volume-relative path, size, is_dir, mtime) for `rel` on the live
    volume: a file itself, or a directory's descendants (`depth`: find's
    -maxdepth option, or "" for all). `rel` is shell-safe (_remote_path)."""
    base = rel.rstrip("/")
    target = "/volume/" + base
    # "dir/" names a directory: a file there is missing, as on R2.
    file = "" if rel.endswith("/") else f"elif [ -e {target} ]; then f={target}; {_RECORD}; "
    script = (
        f"if [ -d {target} ]; then find {target} -mindepth 1 {depth} "
        f"-exec sh -c 'for f do {_RECORD}; done' _ {{}} +; "
        f"{file}else exit {_LIVE_MISSING}; fi"
    )
    done = live.run(script, capture_output=True, text=True)
    if done.returncode == _LIVE_MISSING:
        raise ValueError(f"No such file or directory on the volume: /{base}")
    if done.returncode:
        raise RuntimeError(f"live read failed: {done.stderr.strip() or done.returncode}")
    entries = []
    for record in done.stdout.split("\0"):
        head, newline, full = record.partition("\n")
        if not newline or not full.startswith("/volume/"):
            continue  # the empty tail after the last NUL
        size, kind, mtime = head.split("|", 2)
        path = full.removeprefix("/volume/")
        if not volume_objects.is_internal(path):
            entries.append((path, int(size), kind == "directory", int(mtime)))
    return entries


def _live_entries(live: _Live, rel: str, recursive: bool) -> list[volume_objects.VolumeObject]:
    """`ls` on the live volume, in the R2 listing's shape: directories end
    in "/" with no size."""
    return sorted(
        (
            volume_objects.VolumeObject(
                path + "/" if is_dir else path,
                None if is_dir else size,
                datetime.fromtimestamp(mtime, timezone.utc),
                is_dir,
            )
            for path, size, is_dir, mtime in _live_stat(
                live, rel, depth="" if recursive else "-maxdepth 1"
            )
        ),
        key=lambda entry: entry.path,
    )


def _live_usage(live: _Live, rel: str) -> dict:
    """`du` on the live volume, in read_usage's shape: files only (a live
    volume has no directory markers)."""
    base = rel.rstrip("/")
    # "file/" names a directory: the file it strips to is missing, as on R2.
    file_ok = not rel.endswith("/")
    exists = not base
    selected_bytes = selected_files = total_bytes = total_files = 0
    for path, size, is_dir, _ in _live_stat(live, "", depth=""):
        selected = not base or path.startswith(base + "/") or (path == base and (file_ok or is_dir))
        exists = exists or selected
        if is_dir:
            continue
        total_bytes += size
        total_files += 1
        if selected:
            selected_bytes += size
            selected_files += 1
    if not exists:
        raise ValueError(f"No such file or directory on the volume: /{base}")
    return {
        "path": rel or "/",
        "bytes": selected_bytes,
        "objects": selected_files,
        "volumeBytes": total_bytes,
        "volumeObjects": total_files,
    }


@contextmanager
def _volume_reads(name: str, path: str):
    """Open the volume for reading: live through an SSH session while a run
    or read-write session holds it (`s3` is None, `route` a _Live), else
    renewable root-read credentials on its storage. Diagnostics never go to
    stdout."""
    from botocore.exceptions import BotoCoreError, ClientError

    rel = _remote_path(path, error_console=err_console).removeprefix("/volume/")
    if volume_objects.is_internal(rel):
        err_console.print("Error: runs/.sessions/ contains internal sync metadata.")
        raise typer.Exit(2)
    s3 = None
    try:
        client, team_id = _client()
        route = _read_route(client, name, team_id, live=True)
        if route.via == "session":
            if route.session is None:
                raise RuntimeError("the backend routed the read to a session but sent none")
            yield client, team_id, None, _Live(name, route), rel
            return
        if getattr(route, "note", None):
            err_console.print(f"Note: {route.note}", markup=False, highlight=False)
        if not (
            route.bucket
            and route.prefix
            and route.prefix.endswith("/")
            and route.endpoint
            and route.access_key_id
            and route.secret_access_key
        ):
            raise ValueError("The backend did not return complete volume read credentials")
        _refuse_long(rel, route.prefix, path, error_console=err_console)
        s3 = _r2_client(lambda: _read_route(client, name, team_id), route)
        yield client, team_id, s3, route, rel
    except typer.Exit:
        raise
    except (APIError, BotoCoreError, ClientError, OSError, RuntimeError, ValueError) as exc:
        message = _storage_error(exc, path, "Couldn't read the volume; try again.")
        err_console.print(f"Error: {message}", markup=False, highlight=False, soft_wrap=True)
        raise typer.Exit(1) from exc
    finally:
        if s3 is not None:
            s3.close()


def _object_size(size: int, human: bool) -> str:
    if not human:
        return str(size)
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if value < 1024 or unit == "PiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return str(size)


@app.command("ls", no_args_is_help=True)
def ls(
    name: str = typer.Argument(..., help="Volume name; use volumes list to list volumes"),
    path: str = typer.Argument("/", help="Path in the volume; / is the volume root"),
    long: bool = typer.Option(False, "--long", "-l", help="Show size and modified time"),
    recursive: bool = typer.Option(False, "--recursive", "-R", help="List all descendants"),
    human: bool = typer.Option(False, "--human-readable", "-h", help="Show human-readable sizes"),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List files and directories on a volume, including runs/.

    While a run or read-write session holds the volume, lists it live (as
    the writer has it now) through a read-only SSH session, started or
    reused for you; otherwise lists the volume's storage.
    """
    validate_output_format(output, err_console)
    with _volume_reads(name, path) as (_, _, s3, route, rel):
        if s3 is None:
            entries = _live_entries(route, rel, recursive)
        else:
            entries = volume_objects.list_entries(
                s3, route.bucket, route.prefix, rel, recursive=recursive
            )
        if output == "json":
            output_data_as_json([entry.to_dict() for entry in entries], console)
            return
        base = rel.rstrip("/") + "/" if rel.rstrip("/") else ""
        if long:
            table = Table("Size", "Modified", "Name")
            for entry in entries:
                table.add_row(
                    "-" if entry.size is None else _object_size(entry.size, human),
                    entry.modified.isoformat() if entry.modified else "-",
                    Text(entry.path.removeprefix(base)),
                )
            console.print(table)
        else:
            for entry in entries:
                console.print(
                    entry.path.removeprefix(base),
                    markup=False,
                    highlight=False,
                    emoji=False,
                    soft_wrap=True,
                )


@app.command(no_args_is_help=True)
def du(
    name: str = typer.Argument(..., help="Volume name"),
    path: str = typer.Argument("/", help="File or directory in the volume"),
    human: bool = typer.Option(False, "--human-readable", "-h", help="Show human-readable sizes"),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Count bytes and objects, and compare whole-volume usage with its cap.

    While a run or read-write session holds the volume, counts its live
    files through a read-only SSH session; otherwise the stored objects.
    """
    validate_output_format(output, err_console)
    with _volume_reads(name, path) as (client, team_id, s3, route, rel):
        volume = next((v for v in client.list_volumes(team_id=team_id) if v.name == name), None)
        if volume is None:
            raise ValueError(f"Volume {name!r} is no longer available")
        if s3 is None:
            usage = _live_usage(route, rel)
        else:
            usage = volume_objects.read_usage(s3, route.bucket, route.prefix, rel)
        match = re.fullmatch(r"([0-9]+)(Gi|Ti)", volume.size or "")
        cap = int(match[1]) * 1024 ** (3 if match[2] == "Gi" else 4) if match else None
        usage.update(
            capacity=volume.size,
            capacityBytes=cap,
            usedPercent=100 * usage["volumeBytes"] / cap if cap else None,
        )
        if output == "json":
            output_data_as_json(usage, console)
            return
        suffix = "" if human else " bytes"
        console.print(
            f"{_object_size(usage['bytes'], human)}{suffix} in {usage['objects']} objects\t/{rel}",
            markup=False,
            highlight=False,
            emoji=False,
            soft_wrap=True,
        )
        used = _object_size(usage["volumeBytes"], human) + suffix
        if cap:
            limit = _object_size(cap, human) + suffix
            console.print(f"Volume usage: {used} / {limit} ({usage['usedPercent']:.1f}%)")
        else:
            console.print(f"Volume usage: {used} (cap unavailable)")


@app.command("cat", no_args_is_help=True)
def cat(
    name: str = typer.Argument(..., help="Volume name"),
    path: str = typer.Argument(..., help="File in the volume"),
) -> None:
    """Stream a file to stdout as bytes, with no added newline.

    While a run or read-write session holds the volume, reads the live file
    through a read-only SSH session; otherwise the stored one.
    """
    # Validate before making an API request, including directory operands.
    rel = _remote_path(path, error_console=err_console).removeprefix("/volume/")
    if not rel or rel.endswith("/"):
        err_console.print("Error: cat requires a file path, not a directory.")
        raise typer.Exit(2)
    with _volume_reads(name, path) as (_, _, s3, route, rel):
        if s3 is None:
            _live_cat(route, rel)
            return
        body = s3.get_object(Bucket=route.bucket, Key=route.prefix + rel)["Body"]
        try:
            for chunk in body.iter_chunks(chunk_size=64 * 1024):
                sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            # Avoid a second broken-pipe error when Python flushes at exit
            # (e.g. prime volumes cat ... | head). Never decode file bytes.
            with open(os.devnull, "wb") as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())
            raise typer.Exit(0)
        finally:
            body.close()


def _live_cat(live: _Live, rel: str) -> None:
    """Stream a live file to stdout as bytes."""
    target = "/volume/" + rel
    proc = subprocess.Popen(
        ["ssh", "-F", str(live.config), live.alias,
         f"[ -f {target} ] || exit {_LIVE_MISSING}; cat {target}"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    out = proc.stdout
    assert out is not None  # stdout=PIPE
    try:
        for chunk in iter(lambda: out.read(64 * 1024), b""):
            sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        proc.kill()
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        raise typer.Exit(0)
    finally:
        out.close()
        code = proc.wait()
    if code == _LIVE_MISSING:
        raise ValueError(f"No such file on the volume: /{rel}")
    if code:
        raise RuntimeError(f"live read failed ({code})")


def _r2_transfer(
    client, name: str, team_id, route, rel: str, local: str, upload: bool, entries=None
) -> None:
    mode = "put" if upload else "get"
    # Only put credentials carry a lease: refreshes extend it, and it is
    # released however the put ends (success, failure, Ctrl-C).
    lease = route.lease_id if upload else None
    s3 = _r2_client(
        lambda: client.route_volume_transfer(
            name, mode, rel, entries, team_id=team_id, lease_id=lease
        ),
        route,
    )
    try:
        _r2_run(client, name, team_id, s3, route, rel, local, upload)
    finally:
        if lease:
            _release_lease(client, name, lease, team_id)


def _r2_run(client, name: str, team_id, s3, route, rel: str, local: str, upload: bool) -> None:
    from boto3.exceptions import Boto3Error
    from boto3.s3.transfer import TransferConfig
    from botocore.exceptions import BotoCoreError, ClientError

    config = TransferConfig(
        multipart_threshold=_R2_PART_SIZE,
        multipart_chunksize=_R2_PART_SIZE,
        max_concurrency=_R2_PART_WORKERS,
    )
    bucket, prefix = route.bucket, route.prefix
    try:
        if upload:
            # Put credentials only reach the destination (its directory, or
            # its top-level names), not the ancestors and siblings planning
            # reads: those use a root get's read-only credentials.
            reads = _r2_client(
                lambda: _read_route(client, name, team_id), _read_route(client, name, team_id)
            )
            plan, skipped = _put_plan(reads, bucket, prefix, local, rel)
            for path, key, _ in plan:  # all of it, before any upload
                rel_key = key.removeprefix(prefix)
                _refuse_long(rel_key, prefix, path or rel_key)
            _refuse_file_dir_clash(reads, bucket, prefix, [key for _, key, _ in plan])

            def up(path, key):
                # ponytail: a second read of the file for the MD5 (the
                # metadata goes on CreateMultipartUpload, before any part).
                def run(cb):
                    if path is None:  # an empty directory's marker
                        s3.put_object(Bucket=bucket, Key=key, Body=b"")
                        return
                    extra = {"Metadata": _rclone_metadata(path)}
                    s3.upload_file(path, bucket, key, ExtraArgs=extra, Config=config, Callback=cb)

                return run

            jobs = [(size, up(path, key)) for path, key, size in plan]
        else:
            plan, skipped = _get_plan(s3, bucket, prefix, rel, local)
            _refuse_linked_dest(local, [path for _, path, _, _ in plan])

            def down(key, path, head):
                def run(cb):
                    if key.endswith("/"):  # an empty directory's marker
                        os.makedirs(path, exist_ok=True)
                        return
                    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                    s3.download_file(bucket, key, path, Config=config, Callback=cb)
                    # ponytail: a HEAD per listed file for its metadata
                    # (listings carry none); download_file HEADs internally too.
                    _restore_mtime(path, head or s3.head_object(Bucket=bucket, Key=key))

                return run

            jobs = [(size, down(key, path, head)) for key, path, size, head in plan]
        if skipped:
            what = "symbolic links" if upload else "objects with unsafe names"
            console.print(f"[yellow]Skipping {skipped} {what}.[/yellow]")
        if not jobs:
            console.print("Nothing to transfer.")
            return
        verb = f"Uploading to {escape(name)}:" if upload else f"Downloading from {escape(name)}:"
        _run_r2_jobs(jobs, verb)
    # upload_file/download_file wrap a ClientError in S3UploadFailedError
    # (a Boto3Error), so catch that family too. typer.Exit is a
    # RuntimeError: a refusal has already printed its reason.
    except typer.Exit:
        raise
    except (Boto3Error, BotoCoreError, ClientError, OSError, RuntimeError) as exc:
        message = _storage_error(exc, rel, "Couldn't transfer the files; try again.")
        console.print(f"[red]Transfer failed:[/red] {escape(message)}")
        raise typer.Exit(1) from exc


@app.command(no_args_is_help=True)
def get(
    name: str = typer.Argument(..., help="Volume name"),
    remote_path: str = typer.Argument(..., help="Path in the volume; / is the volume root"),
    local_dest: str = typer.Argument(".", help="Local destination"),
    direct: bool = typer.Option(False, "--direct", help=_DIRECT_HELP),
) -> None:
    """Download from a volume: live through a read-only SSH session while a
    run or read-write session holds it (started or reused for you), else
    straight from storage (rsync, else scp, over SSH)."""
    _transfer(name, True, remote_path, local_dest, upload=False, direct=direct)


@app.command(no_args_is_help=True)
def put(
    name: str = typer.Argument(..., help="Volume name"),
    local_path: str = typer.Argument(..., help="Local file or directory"),
    remote_path: str = typer.Argument("/", help="Path in the volume; trailing / = into directory"),
    direct: bool = typer.Option(False, "--direct", help=_DIRECT_HELP),
) -> None:
    """Upload to a volume (not under runs/): straight to storage, or through
    your live read-write session if you have one (rsync, else scp)."""
    _transfer(name, False, remote_path, local_path, upload=True, direct=direct)


# --- S3 import/export (ENG-6450) ------------------------------------------
# Copies run in the platform between AWS S3 and durable volume storage.
# Create returns a transfer ID; `transfers list --follow` polls to the end.

_TRANSFER_TERMINAL = ("succeeded", "failed", "cancelled")
_TRANSFER_POLL_SECONDS = 5


def _aws_credentials() -> dict:
    """S3 credentials from the standard AWS environment variables.

    Prime never takes credentials as flags: they travel in the create
    request body only, are encrypted while the transfer is active, and are
    removed when it finishes.
    """
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        missing = "AWS_ACCESS_KEY_ID" if not access_key else "AWS_SECRET_ACCESS_KEY"
        console.print(
            f"[red]Error:[/red] {missing} is not set. S3 credentials are read from the "
            "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN environment "
            "variables."
        )
        raise typer.Exit(1)
    return {
        "accessKeyId": access_key,
        "secretAccessKey": secret_key,
        "sessionToken": os.environ.get("AWS_SESSION_TOKEN"),
    }


def _short_number(value: str) -> str:
    """`412.345 GiB` -> `412.3 GiB` for readable progress."""
    number, _, unit = value.partition(" ")
    try:
        rounded = f"{float(number):.1f}"
    except ValueError:
        return value
    return f"{rounded} {unit}".strip()


def _short_eta(eta: str) -> str:
    """`1h48m0s` -> `1h48m` for readable progress."""
    return eta[:-2] if eta.endswith("m0s") else eta


def _duration(started_at: str | None, completed_at: str | None) -> str | None:
    """`2h21m` between two ISO timestamps, or None if either is unusable."""
    if not started_at or not completed_at:
        return None
    try:
        start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    seconds = int((end - start).total_seconds())
    if seconds < 0:
        return None
    hours, rem = divmod(seconds, 3600)
    minutes = rem // 60
    if hours:
        return f"{hours}h{minutes}m"
    if minutes:
        return f"{minutes}m"
    return f"{seconds}s"


def _progress_cell(transfer: VolumeTransfer) -> str:
    """Show live progress, completed size and duration, or a terminal error."""
    if transfer.status == "succeeded":
        progress = transfer.progress
        size = _short_number(progress.total) if progress and progress.total else "done"
        took = _duration(transfer.started_at, transfer.completed_at)
        return f"{size} in {took}" if took else size
    if transfer.status in ("failed", "cancelled"):
        return transfer.error_message or "-"
    progress = transfer.progress
    if progress is None:
        return "-"
    bits = []
    if progress.transferred or progress.total:
        size = _short_number(progress.transferred) if progress.transferred else "?"
        if progress.total:
            size += f" / {_short_number(progress.total)}"
        if progress.percentage is not None:
            size += f" ({progress.percentage}%)"
        bits.append(size)
    if progress.rate:
        bits.append(_short_number(progress.rate))
    if progress.eta:
        bits.append(f"ETA {_short_eta(progress.eta)}")
    return ", ".join(bits) if bits else "-"


def _transfers_table(transfers: list[VolumeTransfer]) -> Table:
    table = Table("ID", "DIRECTION", "PATH", "URL", "STATUS", "PROGRESS")
    for transfer in transfers:
        table.add_row(
            transfer.id,
            transfer.direction,
            escape(transfer.path or "/"),
            escape(transfer.url),
            transfer.status,
            escape(_progress_cell(transfer)),
        )
    return table


def _follow_transfer(client, name: str, transfer_id: str, team_id: str | None) -> None:
    """Poll one transfer and print each new state line until it is terminal.
    One failed poll (network blip, 5xx) is retried, like `volumes ssh`."""
    errors = 0
    shown = None
    while True:
        try:
            transfer = client.get_volume_transfer(name, transfer_id, team_id=team_id)
            errors = 0
        except APIError as exc:
            errors += 1
            if errors >= _MAX_POLL_ERRORS:
                console.print(f"[red]Error:[/red] {escape(str(exc))}")
                raise typer.Exit(1) from exc
            time.sleep(_TRANSFER_POLL_SECONDS)
            continue
        line = f"{transfer.status:<11}{_progress_cell(transfer)}"
        if line != shown:
            console.print(escape(line))
            shown = line
        if transfer.status == "failed":
            raise typer.Exit(1)
        if transfer.status in _TRANSFER_TERMINAL:
            return
        time.sleep(_TRANSFER_POLL_SECONDS)


def _start_transfer(
    name: str,
    direction: Literal["import", "export"],
    path: str,
    url: str,
    region: str | None,
    endpoint_url: str | None,
) -> None:
    path = _validate_s3_transfer(direction, path, url)
    credentials = _aws_credentials()
    client, team_id = _client()
    try:
        transfer = client.create_volume_transfer(
            name,
            direction=direction,
            path=path,
            url=url,
            credentials=credentials,
            region=region,
            endpoint_url=endpoint_url,
            team_id=team_id,
        )
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    where = f"{escape(name)}:{escape(path or '/')}"
    if direction == "export":
        summary = f"Started export of {where} to {escape(url)}"
    else:
        summary = f"Started import of {where} from {escape(url)}"
    console.print(f"[green]{summary}[/green]")
    check = f"prime volumes transfers list {escape(name)} --id {transfer.id}"
    console.print(f"Transfer id: {transfer.id}")
    console.print(f"Check status: {check}")
    console.print(f"Follow:       {check} --follow")


def _validate_s3_transfer(direction: str, path: str, url: str) -> str:
    """Validate copy arguments before loading credentials or making requests."""
    try:
        source = urlsplit(url)
    except ValueError as exc:
        console.print("[red]Error:[/red] Use an S3 URL: s3://bucket/prefix.")
        raise typer.Exit(2) from exc
    if (
        source.scheme != "s3"
        or not re.fullmatch(
            r"(?![0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$)(?!.*\.\.)(?!.*\.-)(?!.*-\.)"
            r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]",
            source.netloc,
        )
        or source.query
        or source.fragment
        or any(ord(char) < 32 or ord(char) == 127 for char in url)
        or "\\" in source.path
        or (
            source.path.strip("/")
            and any(part in ("", ".", "..") for part in source.path.strip("/").split("/"))
        )
    ):
        console.print("[red]Error:[/red] Use an S3 URL: s3://bucket/prefix.")
        raise typer.Exit(2)
    normalized = path.strip("/")
    parts = normalized.split("/") if normalized else []
    if direction == "import" and normalized in ("", "."):
        console.print(
            "[red]Error:[/red] Import needs a non-root destination directory, "
            "for example: prime volumes import data s3://bucket/prefix datasets/import."
        )
        raise typer.Exit(2)
    if (
        any(part in ("", ".", "..") for part in parts)
        or "\\" in path
        or any(ord(char) < 32 or ord(char) == 127 for char in path)
    ):
        console.print(
            "[red]Error:[/red] Use a volume directory without empty segments, '.', '..', "
            "backslashes or control characters."
        )
        raise typer.Exit(2)
    if ".prime" in parts or (direction == "import" and parts[0] == "runs"):
        console.print("[red]Error:[/red] runs/ outputs and .prime metadata are protected.")
        raise typer.Exit(2)
    if parts[:2] == ["runs", ".sessions"]:
        console.print("[red]Error:[/red] runs/.sessions/ contains internal sync metadata.")
        raise typer.Exit(2)
    _refuse_long(normalized, shown=path)
    return normalized


@app.command(no_args_is_help=True)
def export(
    name: str = typer.Argument(..., help="Volume name"),
    path: str = typer.Argument(..., help="Volume-relative directory to copy (its contents)"),
    url: str = typer.Argument(..., help="Destination s3://bucket/prefix"),
    region: str | None = typer.Option(None, "--region", help="S3 region (default: us-east-1)"),
    endpoint_url: str | None = typer.Option(
        None,
        "--endpoint-url",
        help="AWS S3 HTTPS endpoint override; other S3-compatible stores are unsupported",
    ),
) -> None:
    """Copy a volume directory's durable contents to AWS S3 asynchronously.

    Stop and sync active writers first to include their latest changes.
    Copies overwrite matching keys and keep other destination objects.
    AWS credentials come from the environment; no volume session is needed.

    Each object is limited to 156.25 GiB (167,772,160,000 bytes); the total
    dataset may be larger. Transfers have a 23-hour deadline.
    """
    _start_transfer(name, "export", path, url, region, endpoint_url)


@app.command("import", no_args_is_help=True)
def import_(
    name: str = typer.Argument(..., help="Volume name"),
    url: str = typer.Argument(..., help="Source s3://bucket/prefix"),
    path: str = typer.Argument(
        ..., help="Non-root volume directory to copy into, e.g. datasets/import"
    ),
    region: str | None = typer.Option(None, "--region", help="S3 region (default: us-east-1)"),
    endpoint_url: str | None = typer.Option(
        None,
        "--endpoint-url",
        help="AWS S3 HTTPS endpoint override; other S3-compatible stores are unsupported",
    ),
) -> None:
    """Copy an AWS S3 prefix into a non-root volume directory asynchronously.

    The volume must have no active writer. Root, runs/ and .prime metadata
    paths are protected. Matching keys are overwritten; other objects stay.
    AWS credentials come from the environment, are encrypted during the
    transfer, and are removed when it finishes. No volume session is needed.

    Each object is limited to 156.25 GiB (167,772,160,000 bytes); the total
    dataset may be larger. Transfers have a 23-hour deadline.
    """
    _start_transfer(name, "import", path, url, region, endpoint_url)


transfers_app = PlainTyper(
    help="List or cancel your own S3 transfers on a volume", no_args_is_help=True
)


@transfers_app.command("list")
def transfers_list(
    name: str = typer.Argument(..., help="Volume name"),
    transfer_id: str | None = typer.Option(None, "--id", help="Show one transfer by id"),
    follow: bool = typer.Option(False, "--follow", help="Poll one transfer until it finishes"),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List your own transfers on a volume, newest first, or one with --id."""
    validate_output_format(output, console)
    if follow:
        if not transfer_id:
            console.print("[red]Error:[/red] --follow needs --id (one transfer).")
            raise typer.Exit(2)
        if output == "json":
            console.print("[red]Error:[/red] --follow cannot be combined with --output json.")
            raise typer.Exit(2)
        client, team_id = _client()
        _follow_transfer(client, name, transfer_id, team_id)
        return
    client, team_id = _client()
    try:
        if transfer_id:
            transfers = [client.get_volume_transfer(name, transfer_id, team_id=team_id)]
        else:
            transfers = client.list_volume_transfers(name, team_id=team_id)
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    if output == "json":
        data = (
            transfers[0].model_dump(by_alias=True)
            if transfer_id
            else [t.model_dump(by_alias=True) for t in transfers]
        )
        output_data_as_json(data, console)
        return
    console.print(_transfers_table(transfers))


@transfers_app.command("cancel")
def transfers_cancel(
    name: str = typer.Argument(..., help="Volume name"),
    transfer_id: str = typer.Argument(..., help="Transfer ID"),
) -> None:
    """Cancel your own transfer; the volume and already copied objects stay."""
    client, team_id = _client()
    try:
        client.cancel_volume_transfer(name, transfer_id, team_id=team_id)
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    console.print(f"Cancellation requested for transfer {escape(transfer_id)}.")
    console.print(
        f"Confirm status: prime volumes transfers list {escape(name)} "
        f"--id {escape(transfer_id)} --follow"
    )


app.add_typer(transfers_app, name="transfers")


@app.command(hidden=True)
def proxy(
    sni: str = typer.Argument(..., help="Session hostname (vol-ssh-<hex>) the gateway routes on"),
    gateway: str = typer.Option(..., "--gateway", help="Gateway host:port"),
    cert_sha256: str = typer.Option(
        ..., "--cert-sha256", help="Pinned SHA-256 of the gateway cert"
    ),
) -> None:
    """ssh ProxyCommand: relay stdin/stdout to a session through the gateway."""
    try:
        relay(gateway, cert_sha256, sni, sys.stdin.fileno(), sys.stdout.fileno())
    except GatewayError as exc:
        typer.echo(f"prime volumes proxy: {exc}", err=True)
        raise typer.Exit(1) from exc


def _session_age(created_at: str | None) -> str:
    """The CREATED cell: kubectl-style age, "-" without a parsable createdAt."""
    if not created_at:
        return "-"
    try:
        return human_age(datetime.fromisoformat(created_at.replace("Z", "+00:00")))
    except ValueError:
        return "-"


@app.command("sessions")
def sessions(
    name: str | None = typer.Argument(None, help="Volume name (default: all your volumes)"),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List your volume SSH sessions (stop them with `prime volumes stop`)."""
    validate_output_format(output, console)
    client, team_id = _client()
    try:
        if name:
            per_volume = [(name, client.list_volume_sessions(name, team_id=team_id))]
        else:
            per_volume = [
                (v.name, client.list_volume_sessions(v.name, team_id=team_id))
                for v in client.list_volumes(team_id=team_id)
            ]
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    rows = [(volume, s) for volume, found in per_volume for s in found]
    if output == "json":
        output_data_as_json([s.model_dump(by_alias=True) for _, s in rows], console)
        return
    table = Table("VOLUME", "SESSION ID", "STATUS", "MODE", "CREATED")
    for volume, s in rows:
        mode = "ro" if s.read_only else "rw"
        table.add_row(volume, s.id, s.status, mode, _session_age(s.created_at))
    console.print(table)


@app.command()
def stop(
    name: str = typer.Argument(..., help="Volume name"),
    session_id: str = typer.Argument(..., help="Session ID"),
) -> None:
    """Stop a volume SSH session without deleting the volume."""
    client, team_id = _client()
    try:
        client.stop_volume_session(name, session_id, team_id=team_id)
    except APIError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc
    console.print(f"Stopping session {session_id}.")

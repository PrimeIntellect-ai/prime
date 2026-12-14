"""Usage telemetry for the Prime CLI.

One allowlisted `cli_command_executed` event is sent per CLI invocation to the
platform's cli-analytics endpoint (agent_analytics schema v2). Events are
anonymous before login (a random installation UUID only); once logged in, the
request authenticates with the API key, which links events to the account.
Telemetry never blocks the CLI, never changes its exit code or output, and
swallows every error silently. Only structural properties are captured:
no prompts, queries, paths, secrets, or custom URLs.
"""

import contextvars
import json
import os
import platform
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

import httpx

from ..core.config import Config

EVENT_NAME = "cli_command_executed"
SCHEMA_VERSION = 2

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

# Commands that never emit telemetry: kubectl credential-plugin calls happen
# on every kubectl request, and the volumes proxy is a long-running server.
SKIP_COMMANDS = {("auth", "k8s-token"), ("volumes", "proxy")}

# Typer groups that are registered a second time under an alias name,
# canonicalized for analytics; keys are full typed command paths.
GROUP_ALIASES: dict[tuple[str, ...], str] = {
    ("rl",): "train",
    ("update",): "upgrade",
    ("factory", "kubernetes"): "k8s",
}

# Structural bool/int/float params captured per command group. Values of any
# other type (strings, paths, names, prompts) are never captured.
ENRICHERS: dict[str, frozenset[str]] = {
    "train": frozenset(
        {
            "all_logs",
            "fft_only",
            "follow",
            "force",
            "limit",
            "mine",
            "num",
            "on_demand",
            "page",
            "raw",
            "restarts",
            "tail",
            "yes",
        }
    ),
    "eval": frozenset(
        {
            "allow_instances_access",
            "allow_sandbox_access",
            "allow_tunnel_access",
            "follow",
            "hosted",
            "is_public",
            "num",
            "page",
            "tail",
            "timeout_minutes",
        }
    ),
    "env": frozenset(
        {
            "auto_bump",
            "force",
            "mine",
            "no_upgrade",
            "num",
            "page",
            "prerelease",
            "rc",
            "starred",
            "yes",
        }
    ),
    "sandbox": frozenset(
        {
            "all_users",
            "cpu_cores",
            "disk_size_gb",
            "gang",
            "gpu_count",
            "idle_timeout_minutes",
            "limit",
            "memory_gb",
            "num",
            "only_mine",
            "spot",
            "timeout_minutes",
            "wake_on_request",
            "yes",
        }
    ),
    "inference": frozenset({"max_tokens", "stream"}),
    "traces": frozenset({"episodes", "limit", "no_compress", "page", "raw", "runs", "yes"}),
    "volumes": frozenset(
        {
            "direct",
            "follow",
            "human",
            "long",
            "only_mine",
            "read_only",
            "read_write",
            "recursive",
            "warm",
            "yes",
        }
    ),
    "factory": frozenset({"limit", "verbose", "yes"}),
}
_SDK_DISTRIBUTIONS = ("prime-sandboxes", "prime-evals", "prime-traces", "prime-tunnel")

_HTTP_TIMEOUT = httpx.Timeout(1.5, connect=0.5)
_DISPATCH_JOIN_SECONDS = 0.25


class _Invocation:
    """Mutable per-invocation state; shared via mutation, set once per CLI run."""

    def __init__(self, argv: list[str]) -> None:
        self.started = time.monotonic()
        self.argv = argv
        self.command_parts: list[str] = []
        self.used_alias = False
        self.alias_targets: dict[tuple[str, ...], str] = {}
        self.help_shown = False
        self.version_requested = False
        self.post_snapshot_registered = False
        self.plain_mode = False
        self.output_format: Optional[str] = None
        self.params: dict[str, Any] = {}
        self.http_status_code: Optional[int] = None
        self.error_category: Optional[str] = None
        self.interrupted = False
        self.skip = False
        self.config_snapshot: Optional[dict[str, Any]] = None


_invocation: contextvars.ContextVar[Optional[_Invocation]] = contextvars.ContextVar(
    "prime_cli_telemetry_invocation"
)


def _flag(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    return None


def telemetry_env_override() -> Optional[tuple[bool, str]]:
    """The (value, env var name) that decides telemetry, if one takes effect."""
    if _flag(os.getenv("DO_NOT_TRACK")) is True:
        return False, "DO_NOT_TRACK"
    if _flag(os.getenv("PRIME_DISABLE_TELEMETRY")) is True:
        return False, "PRIME_DISABLE_TELEMETRY"
    explicit = _flag(os.getenv("PRIME_TELEMETRY_ENABLED"))
    if explicit is not None:
        return explicit, "PRIME_TELEMETRY_ENABLED"
    return None


def telemetry_enabled(config: Optional[Config] = None) -> bool:
    """Effective opt-out decision; env vars beat the persisted config."""
    override = telemetry_env_override()
    if override is not None:
        return override[0]
    # Test runs stay silent unless a test points telemetry at its own server.
    if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("PRIME_TELEMETRY_URL"):
        return False
    try:
        return (config or Config()).telemetry_enabled
    except Exception:
        return False


def _telemetry_file() -> Path:
    return Path.home() / ".prime" / "telemetry.json"


def installation_id() -> str:
    """Persistent anonymous installation UUID; only written when telemetry runs."""
    path = _telemetry_file()
    try:
        value = json.loads(path.read_text())["installation_id"]
        return str(uuid.UUID(str(value)))
    except Exception:
        pass
    new_id = str(uuid.uuid4())
    try:
        path.parent.mkdir(mode=0o700, exist_ok=True)
        tmp = path.with_name(f".telemetry-{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"installation_id": new_id}))
        os.replace(tmp, path)
    except Exception:
        pass
    return new_id


def begin_invocation(
    args: Optional[list[str]], complete_var: Optional[str] = None
) -> Optional[tuple[_Invocation, contextvars.Token]]:
    """Start tracking the outermost CLI invocation; None when nested or completing."""
    try:
        if (complete_var or "_PRIME_COMPLETE") in os.environ:
            return None
        if _invocation.get(None) is not None:
            return None
        argv = list(args) if args is not None else list(sys.argv[1:])
        inv = _Invocation(argv)
        return inv, _invocation.set(inv)
    except Exception:
        return None


def end_invocation(
    state: tuple[_Invocation, contextvars.Token],
    exit_code: int,
    exception_type: Optional[str] = None,
) -> None:
    inv, token = state
    try:
        _invocation.reset(token)
        _finalize(inv, exit_code, exception_type)
    except Exception:
        pass


def _snapshot_config() -> Optional[dict[str, Any]]:
    """Capture the telemetry target while any --context override is still live.

    The root callback restores PRIME_CONTEXT when the Click context closes,
    which happens before _finalize runs, so _finalize must not read Config
    itself for anything context-dependent.
    """
    try:
        config = Config()
    except Exception:
        return None
    if os.getenv("PRIME_API_KEY"):
        auth_source = "env"
    elif config.config.get("api_key"):
        auth_source = "config_file"
    else:
        auth_source = "none"
    return {
        "telemetry_enabled": telemetry_enabled(config),
        "base_url": config.base_url,
        "api_key": config.api_key or None,
        "has_auth": bool(config.api_key),
        "auth_source": auth_source,
        "account_scope": "team" if config.team_id else "personal",
        "api_target": "production" if config.base_url == Config.DEFAULT_BASE_URL else "custom",
        "context_overridden": bool(config.context_override),
    }


def note_context(ctx: Any, *, leaf: bool) -> None:
    """Record the (deepest) command path, and leaf metadata/params."""
    inv = _invocation.get(None)
    if inv is None:
        return
    try:
        parts = str(ctx.command_path).split()[1:]
        if len(parts) >= len(inv.command_parts):
            inv.command_parts = parts
        if parts and not inv.post_snapshot_registered:
            # Snapshot when this context closes: the command has finished by
            # then (login/logout/set-telemetry state is final), and any
            # --context override is still applied because the root context
            # restores PRIME_CONTEXT only when it closes later.
            inv.post_snapshot_registered = True
            ctx.call_on_close(_refresh_snapshot)
        if not leaf:
            return
        from .plain import is_plain_mode

        inv.plain_mode = is_plain_mode()
        output = ctx.params.get("output")
        if isinstance(output, str) and output in ("table", "json"):
            inv.output_format = output
        inv.params = {
            name: value
            for name, value in ctx.params.items()
            if isinstance(value, (bool, int, float))
        }
    except Exception:
        pass


def note_resolved_command(ctx: Any, name: str) -> None:
    """Flag skip-listed commands at resolution time, so parse errors and
    --help on them send nothing even though the leaf never invokes."""
    inv = _invocation.get(None)
    if inv is None:
        return
    try:
        if tuple(str(ctx.command_path).split()[1:]) + (name,) in SKIP_COMMANDS:
            inv.skip = True
    except Exception:
        pass


def _refresh_snapshot() -> None:
    """Capture the post-command config state; skipped invocations do no I/O."""
    inv = _invocation.get(None)
    if inv is None or inv.skip or inv.help_shown:
        return
    try:
        snapshot = _snapshot_config()
        if snapshot is not None:
            inv.config_snapshot = snapshot
    except Exception:
        pass


def note_alias_resolved(ctx: Any, typed_name: str, canonical_name: str) -> None:
    """Record a COMMAND_ALIASES resolution at its exact command path."""
    inv = _invocation.get(None)
    if inv is None:
        return
    try:
        inv.used_alias = True
        path = tuple(str(ctx.command_path).split()[1:]) + (typed_name,)
        inv.alias_targets[path] = canonical_name
    except Exception:
        pass


def note_help_shown() -> None:
    """Help text was rendered: the command did not run, so send nothing."""
    inv = _invocation.get(None)
    if inv is not None:
        inv.help_shown = True


def note_version() -> None:
    """The root --version flag handled this invocation."""
    inv = _invocation.get(None)
    if inv is None:
        return
    try:
        inv.version_requested = True
        snapshot = _snapshot_config()
        if snapshot is not None:
            inv.config_snapshot = snapshot
    except Exception:
        pass


def mark_interrupted() -> None:
    inv = _invocation.get(None)
    if inv is not None:
        inv.interrupted = True


def record_api_failure(
    http_status_code: Optional[int] = None, category: Optional[str] = None
) -> None:
    """Called from the API clients before APIError propagates to the command."""
    inv = _invocation.get(None)
    if inv is None:
        return
    inv.http_status_code = http_status_code
    inv.error_category = category or _category_for_status(http_status_code)


def record_api_success() -> None:
    """A later request succeeded: drop failures the command already handled."""
    inv = _invocation.get(None)
    if inv is None:
        return
    inv.http_status_code = None
    inv.error_category = None


def _category_for_status(status_code: Optional[int]) -> Optional[str]:
    if status_code is None:
        return None
    mapping = {
        401: "unauthorized",
        402: "payment_required",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        422: "validation",
        429: "rate_limited",
    }
    if status_code in mapping:
        return mapping[status_code]
    if status_code >= 500:
        return "server_error"
    return "http_error"


def _finalize(inv: _Invocation, exit_code: int, exception_type: Optional[str]) -> None:
    if inv.skip or inv.help_shown:
        return
    if inv.interrupted:
        exit_code = 130
    if inv.command_parts:
        typed = tuple(inv.command_parts)
        parts = list(typed)
        for i in range(len(parts)):
            target = inv.alias_targets.get(typed[: i + 1]) or GROUP_ALIASES.get(typed[: i + 1])
            if target is not None and target != parts[i]:
                parts[i] = target
                inv.used_alias = True
        group = parts[0]
        subcommand = " ".join(parts[1:]) or None
    elif inv.version_requested:
        group, subcommand = "version", None
    else:
        # Bare `prime` or a parse that never reached a command.
        return
    if (group, subcommand) in SKIP_COMMANDS:
        return

    snapshot = inv.config_snapshot or _snapshot_config()
    if snapshot is None or not snapshot["telemetry_enabled"]:
        return

    properties = _build_properties(inv, snapshot, group, subcommand, exit_code, exception_type)
    event = {
        "id": str(uuid.uuid4()),
        "name": EVENT_NAME,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "properties": properties,
    }
    payload = {
        "installation_id": installation_id(),
        "schema_version": SCHEMA_VERSION,
        "events": [event],
    }
    url = os.getenv("PRIME_TELEMETRY_URL") or (
        f"{snapshot['base_url'].rstrip('/')}/api/v1/cli-analytics/events"
    )
    _dispatch(url, snapshot["api_key"], payload)


def _cli_version() -> str:
    from .. import __version__

    return __version__


def _build_properties(
    inv: _Invocation,
    snapshot: dict[str, Any],
    group: str,
    subcommand: Optional[str],
    exit_code: int,
    exception_type: Optional[str],
) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "product": "prime_cli",
        "cli_version": _cli_version(),
        "python_version": platform.python_version(),
        "os_family": platform.system(),
        "architecture": platform.machine(),
        "is_tty": bool(getattr(sys.stdout, "isatty", lambda: False)()),
        "is_ci": _flag(os.getenv("CI")) is True,
        "plain_mode": inv.plain_mode,
        "output_format": inv.output_format,
        "command_group": group,
        "subcommand": subcommand,
        "used_alias": inv.used_alias,
        "exit_code": exit_code,
        "success": exit_code == 0,
        "duration_ms": int((time.monotonic() - inv.started) * 1000),
        "has_auth": snapshot["has_auth"],
        "auth_source": snapshot["auth_source"],
        "account_scope": snapshot["account_scope"],
        "api_target": snapshot["api_target"],
        "context_overridden": snapshot["context_overridden"],
        "error_category": inv.error_category if exit_code != 0 else None,
        "http_status_code": inv.http_status_code if exit_code != 0 else None,
        "exception_type": exception_type,
    }

    for dist in _SDK_DISTRIBUTIONS:
        try:
            properties[f"{dist.replace('-', '_')}_version"] = metadata.version(dist)
        except Exception:
            pass

    allowed = ENRICHERS.get(group, frozenset())
    for name in sorted(allowed & inv.params.keys()):
        properties[f"param_{name}"] = inv.params[name]

    return {key: value for key, value in properties.items() if value is not None}


def _dispatch(url: str, api_key: Optional[str], payload: dict[str, Any]) -> None:
    """Send on a daemon thread; wait at most _DISPATCH_JOIN_SECONDS, then let
    the daemon thread finish on its own or die with the process. Telemetry
    never delays process exit beyond this single budget."""

    def send() -> None:
        try:
            headers = {
                "Content-Type": "application/json",
                "User-Agent": f"prime-cli/{_cli_version()}",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            with httpx.Client(follow_redirects=False, timeout=_HTTP_TIMEOUT) as client:
                client.post(url, content=json.dumps(payload), headers=headers)
        except Exception:
            pass

    try:
        thread = threading.Thread(target=send, name="prime-telemetry", daemon=True)
        thread.start()
        thread.join(_DISPATCH_JOIN_SECONDS)
    except Exception:
        pass

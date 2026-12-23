"""`prime train config`: read and update live orchestrator config for running RL runs.

Registered as a subgroup of ``prime train`` in ``commands/rl.py``.
``prime train config <run_id>`` defaults to ``prime train config get <run_id>``.
"""

from __future__ import annotations

import json
import math
import re
import time
import tomllib
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from prime_cli.api.training import ControlAction, HostedTrainingClient, LiveConfig
from prime_cli.core import APIClient, APIError, APITimeoutError, is_http_status
from prime_cli.utils import (
    DefaultCommandGroup,
    PlainTyper,
    get_console,
    json_output_help,
    output_data_as_json,
    validate_output_format,
)

console = get_console()

DEFAULT_WAIT_TIMEOUT_S = 120.0
POLL_INTERVAL_S = 2.0
MAX_POLL_REQUEST_TIMEOUT_S = 30.0

_INT_RE = re.compile(r"^-?[0-9]+$")
# Paths whose dict values are passed whole to the server rather than flattened
# into individual dotted subkeys (e.g. enabling a currently-null length_penalty
# or replacing an extra_body map from a patch file).
_LEAF_DICT_SUFFIXES = (".sampling.extra_body", ".algo.length_penalty")

TRAIN_CONFIG_GET_JSON_HELP = json_output_help(
    ". = {runId, revision, step?, config}",
    ".config = projected live-editable fields (batch_size, max_staleness, strict_staleness, "
    "concurrency, train.source[], eval.source[])",
)

TRAIN_CONFIG_SET_JSON_HELP = json_output_help(
    ". = {id, component, type, state, step?, changes[], baseRevision?}",
    ".changes[] = {path, old, new}",
)


class _TrainConfigGroup(DefaultCommandGroup):
    """``config RUN_ID`` keeps meaning ``config get RUN_ID``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, default_cmd_name="get", **kwargs)


app = PlainTyper(
    cls=_TrainConfigGroup,
    help=(
        "Read or update live orchestrator config on a running RL run. "
        "`prime train config <run_id>` shows the current live config."
    ),
    no_args_is_help=True,
)


class ConfigUpdateParseError(ValueError):
    """Invalid KEY=VALUE override or patch file supplied by the caller."""


def _validate_json_value(value: Any, *, context: str) -> Any:
    """Ensure a parsed value is strictly JSON-serializable (no NaN/Inf/datetime)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigUpdateParseError(
                f"Non-finite float {value!r} is not valid JSON in {context}."
            )
        return value
    if isinstance(value, list):
        return [_validate_json_value(item, context=context) for item in value]
    if isinstance(value, dict):
        validated: Dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ConfigUpdateParseError(f"Object keys must be strings in {context}.")
            validated[k] = _validate_json_value(v, context=context)
        return validated
    raise ConfigUpdateParseError(
        f"Value of type {type(value).__name__} is not valid JSON in {context}."
    )


def parse_scalar_value(raw: str) -> Any:
    """Coerce a CLI value token into the typed JSON value expected by the API.

    Rules:
      - ``null`` / ``none`` (case-insensitive) -> ``None``
      - ``true`` / ``false`` (case-insensitive) -> ``bool``
      - leading ``{``, ``[``, or ``"`` -> parsed strictly as JSON
      - integer literal -> ``int``
      - finite float literal -> ``float``
      - anything else -> raw string
    """
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered in ("null", "none"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if stripped.startswith(("{", "[", '"')):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigUpdateParseError(f"Invalid JSON value {raw!r}: {exc.msg}") from exc
        return _validate_json_value(parsed, context=f"value {raw!r}")
    if _INT_RE.match(stripped):
        return int(stripped)
    if stripped:
        try:
            value = float(stripped)
        except ValueError:
            return raw
        if math.isfinite(value):
            return value
    return raw


def parse_key_value_pair(pair: str) -> tuple[str, Any]:
    """Parse one ``KEY=VALUE`` argument into ``(dotted_path, typed_value)``."""
    if "=" not in pair:
        raise ConfigUpdateParseError(f"Expected KEY=VALUE update, got {pair!r} (missing '=').")
    key, raw_value = pair.split("=", 1)
    key = key.strip()
    if not key:
        raise ConfigUpdateParseError(f"Config key cannot be empty in {pair!r}.")
    return key, parse_scalar_value(raw_value)


def _is_leaf_dict_path(path: str) -> bool:
    return any(path.endswith(suffix) for suffix in _LEAF_DICT_SUFFIXES)


def flatten_patch_dict(
    data: Dict[str, Any],
    *,
    prefix: str = "",
    out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Flatten a nested TOML/JSON config patch into dotted-path updates.

    Accepts both flat dotted-path maps (e.g. ``{"max_staleness": 4,
    "train.source[0].sampling.temperature": 0.8}``) and nested dicts/arrays
    mirroring the ``GET /config`` shape (e.g. ``{"train": {"source":
    [{"sampling": {"temperature": 0.8}}]}}``). Dicts at ``sampling.extra_body``
    and ``algo.length_penalty`` are kept intact as leaf values. Empty dict
    entries inside source arrays act as index placeholders and are skipped.
    """
    result = {} if out is None else out
    for raw_key, value in data.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ConfigUpdateParseError("Patch file keys must be non-empty strings.")
        key = raw_key.strip()
        path = f"{prefix}.{key}" if prefix else key

        if _is_leaf_dict_path(path):
            result[path] = value
            continue

        if isinstance(value, dict):
            if not value:
                result[path] = {}
            else:
                flatten_patch_dict(value, prefix=path, out=result)
            continue

        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            for idx, item in enumerate(value):
                if not item:
                    continue
                flatten_patch_dict(item, prefix=f"{path}[{idx}]", out=result)
            continue

        result[path] = value
    return result


def load_patch_file(path: Path) -> Dict[str, Any]:
    """Load and flatten a ``.json`` or ``.toml`` patch file."""
    if not path.exists():
        raise ConfigUpdateParseError(f"Patch file not found: {path}")
    if path.is_dir():
        raise ConfigUpdateParseError(f"Patch path is a directory, not a file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigUpdateParseError(f"Could not read patch file {path}: {exc}") from exc

    suffix = path.suffix.lower()
    parsed: Any
    if suffix == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigUpdateParseError(f"Invalid JSON in {path}: {exc}") from exc
    elif suffix == ".toml":
        try:
            parsed = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigUpdateParseError(f"Invalid TOML in {path}: {exc}") from exc
    else:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                raise ConfigUpdateParseError(
                    f"Could not parse {path} as JSON or TOML: {exc}"
                ) from exc

    if not isinstance(parsed, dict):
        raise ConfigUpdateParseError(f"Patch file {path} must contain a JSON object or TOML table.")
    validated = _validate_json_value(parsed, context=f"patch file {path}")
    return flatten_patch_dict(validated)


def _set_nested_dict_value(target: Dict[str, Any], parts: List[str], value: Any) -> Dict[str, Any]:
    copied: Dict[str, Any] = dict(target)
    head = parts[0]
    if len(parts) == 1:
        copied[head] = value
        return copied
    existing = copied.get(head)
    child: Dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    copied[head] = _set_nested_dict_value(child, parts[1:], value)
    return copied


def _apply_override(updates: Dict[str, Any], key: str, value: Any) -> None:
    """Insert ``key=value`` while reconciling any overlapping ancestor/descendant keys."""
    dot_prefix = f"{key}."
    bracket_prefix = f"{key}["
    for existing in [
        k for k in updates if k.startswith(dot_prefix) or k.startswith(bracket_prefix)
    ]:
        del updates[existing]

    for existing in list(updates):
        if key.startswith(f"{existing}."):
            rel_parts = key[len(existing) + 1 :].split(".")
            if isinstance(updates[existing], dict):
                updates[existing] = _set_nested_dict_value(updates[existing], rel_parts, value)
                return
            del updates[existing]
            break
        if key.startswith(f"{existing}["):
            del updates[existing]
            break

    updates[key] = value


def collect_config_updates(
    pairs: Optional[List[str]],
    file_path: Optional[Path],
) -> Dict[str, Any]:
    """Merge updates from ``--file`` (base) and positional ``KEY=VALUE`` pairs (overrides)."""
    updates: Dict[str, Any] = {}
    if file_path is not None:
        for key, value in load_patch_file(file_path).items():
            _apply_override(updates, key, value)
    for pair in pairs or []:
        key, value = parse_key_value_pair(pair)
        _apply_override(updates, key, value)
    if not updates:
        raise ConfigUpdateParseError("Provide at least one KEY=VALUE update or --file <path>.")
    return updates


def _format_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


def _format_source_label(source: Dict[str, Any]) -> str:
    name = source.get("name")
    raw_env = source.get("env")
    env: Dict[str, Any] = raw_env if isinstance(raw_env, dict) else {}
    env_id = env.get("id") or ""
    raw_taskset = env.get("taskset")
    taskset: Dict[str, Any] = raw_taskset if isinstance(raw_taskset, dict) else {}
    taskset_id = taskset.get("id") or ""
    target = env_id or taskset_id
    if name and target and name != target:
        return f"{name} ({target})"
    return str(name or target or "-")


def _render_live_config(snapshot: LiveConfig, out: Console) -> None:
    step_str = str(snapshot.step) if snapshot.step is not None else "-"
    out.print(
        f"[bold]Run:[/bold] {rich_escape(snapshot.run_id)}  "
        f"[bold]Revision:[/bold] {snapshot.revision}  "
        f"[bold]Step:[/bold] {step_str}"
    )

    cfg = snapshot.config or {}

    top_rows: List[tuple[str, str]] = []
    for key in ("batch_size", "max_staleness", "strict_staleness"):
        if key in cfg:
            top_rows.append((key, _format_value(cfg[key])))

    concurrency = cfg.get("concurrency")
    if isinstance(concurrency, dict):
        for key in ("initial_inflight", "min_inflight", "max_inflight"):
            if key in concurrency:
                top_rows.append((f"concurrency.{key}", _format_value(concurrency[key])))
        for key, value in concurrency.items():
            if key not in ("initial_inflight", "min_inflight", "max_inflight"):
                top_rows.append((f"concurrency.{key}", _format_value(value)))

    known_top = {"batch_size", "max_staleness", "strict_staleness", "concurrency", "train", "eval"}
    for key, value in cfg.items():
        if key not in known_top:
            top_rows.append((key, _format_value(value)))

    if top_rows:
        table = Table(title="Live Orchestrator Config")
        table.add_column("Path", style="cyan", no_wrap=True)
        table.add_column("Value")
        for path, val in top_rows:
            table.add_row(rich_escape(path), rich_escape(val))
        out.print(table)

    train_block = cfg.get("train")
    train_sources = train_block.get("source") if isinstance(train_block, dict) else None
    if isinstance(train_sources, list) and train_sources:
        train_table = Table(title="Train Sources (train.source)", show_lines=len(train_sources) > 1)
        train_table.add_column("Index", style="cyan", justify="right", no_wrap=True)
        train_table.add_column("Source", style="green")
        train_table.add_column("Live Parameters")

        for idx, raw_src in enumerate(train_sources):
            src: Dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
            raw_sampling = src.get("sampling")
            sampling: Dict[str, Any] = raw_sampling if isinstance(raw_sampling, dict) else {}
            raw_algo = src.get("algo")
            algo: Dict[str, Any] = raw_algo if isinstance(raw_algo, dict) else {}

            entries: List[str] = []
            for field in ("ratio", "group_size"):
                if field in src:
                    entries.append(f"{field}={_format_value(src[field])}")
            for field in ("temperature", "max_completion_tokens", "extra_body"):
                if field in sampling:
                    entries.append(f"sampling.{field}={_format_value(sampling[field])}")
            if "length_penalty" in algo:
                entries.append(f"algo.length_penalty={_format_value(algo['length_penalty'])}")

            params_text = "\n".join(rich_escape(entry) for entry in entries) if entries else "-"
            train_table.add_row(
                str(idx),
                rich_escape(_format_source_label(src)),
                params_text,
            )
        out.print(train_table)

    eval_block = cfg.get("eval")
    eval_sources = eval_block.get("source") if isinstance(eval_block, dict) else None
    if isinstance(eval_sources, list) and eval_sources:
        eval_table = Table(title="Eval Sources (eval.source)")
        eval_table.add_column("Index", style="cyan", justify="right", no_wrap=True)
        eval_table.add_column("Source", style="green")
        eval_table.add_column("interval", justify="right")
        for idx, raw_src in enumerate(eval_sources):
            src = raw_src if isinstance(raw_src, dict) else {}
            interval_cell = (
                rich_escape(_format_value(src["interval"])) if "interval" in src else "-"
            )
            eval_table.add_row(
                str(idx),
                rich_escape(_format_source_label(src)),
                interval_cell,
            )
        out.print(eval_table)

    out.print(
        f"[dim]Update with: prime train config set {rich_escape(snapshot.run_id)} "
        f"KEY=VALUE --revision {snapshot.revision} --wait[/dim]"
    )


def _render_control_action(action: ControlAction, out: Console) -> None:
    if action.changes:
        table = Table(title="Config Changes")
        table.add_column("Path", style="cyan", no_wrap=True)
        table.add_column("Old")
        table.add_column("New", style="green")
        for change in action.changes:
            table.add_row(
                rich_escape(change.path),
                rich_escape(_format_value(change.old)),
                rich_escape(_format_value(change.new)),
            )
        out.print(table)
    else:
        out.print("[dim]No fields changed.[/dim]")

    step_part = f" at step {action.step}" if action.step is not None else ""
    if action.state == "applied":
        out.print(f"[green]✓ Config update applied{step_part}[/green]")
    else:
        out.print(f"[green]✓ Config update queued[/green] (state: {rich_escape(action.state)})")
    out.print(f"Action ID: {rich_escape(action.id)}")
    if action.base_revision is not None:
        out.print(f"Base revision: {action.base_revision}")


def _format_error_loc(loc: Any) -> str:
    if isinstance(loc, list):
        parts = [str(part) for part in loc if part != "body"]
        return ".".join(parts)
    if loc is None:
        return ""
    return str(loc)


def _print_control_error(error: APIError, run_id: str, out: Console) -> None:
    out.print(f"[red]Error:[/red] {rich_escape(str(error))}")
    detail = error.detail if isinstance(error.detail, dict) else None

    if error.status_code == 409 and detail and "currentRevision" in detail:
        current_rev = detail["currentRevision"]
        out.print(
            f"[dim]Current revision: {current_rev}. Re-read with "
            f"`prime train config {rich_escape(run_id)}` and retry with "
            f"`--revision {current_rev}`.[/dim]"
        )
        return

    if error.status_code == 422 and detail:
        frozen = detail.get("frozen")
        if isinstance(frozen, list) and frozen:
            out.print("[yellow]Frozen (non-live) fields:[/yellow]")
            for field in frozen:
                out.print(f"  - {rich_escape(str(field))}")
        errors = detail.get("errors")
        if isinstance(errors, list) and errors:
            out.print("[yellow]Validation errors:[/yellow]")
            for item in errors:
                if isinstance(item, dict):
                    loc = _format_error_loc(item.get("loc"))
                    msg = str(item.get("msg") or item.get("message") or item)
                    prefix = f"{rich_escape(loc)}: " if loc else ""
                    out.print(f"  - {prefix}{rich_escape(msg)}")
                else:
                    out.print(f"  - {rich_escape(str(item))}")
        return

    if error.status_code == 410:
        out.print(
            f"[dim]The run restarted while this update was pending; inspect the active "
            f"config with `prime train config {rich_escape(run_id)}`.[/dim]"
        )


def poll_control_action(
    client: HostedTrainingClient,
    run_id: str,
    action: ControlAction,
    *,
    timeout: float,
    poll_interval: float = POLL_INTERVAL_S,
) -> tuple[ControlAction, bool]:
    """Poll ``GET /training/runs/{run_id}/actions/{action_id}`` until ``applied``.

    Returns ``(latest_action, applied)`` where ``applied`` is ``False`` only if
    ``timeout`` expired before the action reached ``state == "applied"``.
    Transient 503 / timeout blips are retried until the deadline; 410 and other
    non-transient API errors propagate immediately.
    """
    current = action
    if current.state == "applied":
        return current, True

    deadline = time.monotonic() + max(0.0, timeout)
    first_poll = True
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return current, False
        if not first_poll or remaining > poll_interval:
            time.sleep(min(poll_interval, remaining))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return current, False
        first_poll = False
        req_timeout = min(remaining, MAX_POLL_REQUEST_TIMEOUT_S)
        request_timeout = httpx.Timeout(req_timeout, connect=min(10.0, req_timeout))
        try:
            polled = client.get_control_action(
                run_id,
                current.id,
                component=current.component or "orchestrator",
                timeout=request_timeout,
            )
        except APITimeoutError:
            if time.monotonic() >= deadline:
                return current, False
            continue
        except APIError as exc:
            if is_http_status(exc, 503) and time.monotonic() < deadline:
                continue
            raise
        if polled.base_revision is None and current.base_revision is not None:
            polled = polled.model_copy(update={"base_revision": current.base_revision})
        if not polled.changes and current.changes:
            polled = polled.model_copy(update={"changes": current.changes})
        current = polled
        if current.state == "applied":
            return current, True


@app.command("get", epilog=TRAIN_CONFIG_GET_JSON_HELP)
def get_live_config(
    run_id: str = typer.Argument(..., help="Run ID of a running RL run"),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Read the live-editable orchestrator config of a running RL run.

    Example:

        prime train config <run_id>

        prime train config get <run_id> --json
    """
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = get_console(stderr=True) if output == "json" else console

    client = HostedTrainingClient(APIClient())
    try:
        snapshot = client.get_live_config(run_id)
    except APIError as exc:
        _print_control_error(exc, run_id, err_console)
        raise typer.Exit(1)

    if output == "json":
        output_data_as_json(snapshot.model_dump(by_alias=True), console)
        return

    _render_live_config(snapshot, console)


@app.command("set", epilog=TRAIN_CONFIG_SET_JSON_HELP)
def set_live_config(
    run_id: str = typer.Argument(..., help="Run ID of a running RL run"),
    updates: Optional[List[str]] = typer.Argument(
        None,
        metavar="KEY=VALUE...",
        help=(
            "Dotted-path updates such as max_staleness=4, "
            "train.source[0].sampling.temperature=0.8, or concurrency.max_inflight=null."
        ),
    ),
    file: Optional[Path] = typer.Option(
        None,
        "--file",
        "-f",
        help="TOML or JSON patch file to load before applying KEY=VALUE overrides.",
    ),
    revision: Optional[int] = typer.Option(
        None,
        "--revision",
        min=0,
        help="Expected config revision for optimistic concurrency (from `prime train config`).",
    ),
    wait: bool = typer.Option(
        False,
        "--wait",
        help="Wait until the orchestrator applies the update at the next step boundary.",
    ),
    timeout: float = typer.Option(
        DEFAULT_WAIT_TIMEOUT_S,
        "--timeout",
        min=0.0,
        help="Maximum seconds to wait when --wait is set.",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Update live orchestrator config fields on a running RL run.

    Values are typed automatically: integers, floats, booleans (true/false),
    null/none, and JSON objects or arrays. Pass --revision to guard against
    concurrent updates, and --wait to block until the change takes effect.

    Examples:

        prime train config set <run_id> max_staleness=4

        prime train config set <run_id> train.source[0].sampling.temperature=0.8 --wait

        prime train config set <run_id> --file patch.toml --revision 2 --wait
    """
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = get_console(stderr=True) if output == "json" else console

    if not math.isfinite(timeout):
        err_console.print("[red]Error:[/red] --timeout must be a finite number of seconds.")
        raise typer.Exit(1)

    try:
        patch_updates = collect_config_updates(updates, file)
    except ConfigUpdateParseError as exc:
        err_console.print(f"[red]Error:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(1)

    client = HostedTrainingClient(APIClient())
    try:
        action = client.patch_live_config(
            run_id,
            patch_updates,
            expected_revision=revision,
        )
    except APIError as exc:
        _print_control_error(exc, run_id, err_console)
        raise typer.Exit(1)

    timed_out = False
    if wait and action.state != "applied":
        status_ctx = (
            console.status(
                "[bold blue]Waiting for config update to apply...[/bold blue]",
                spinner="dots",
            )
            if output != "json"
            else nullcontext()
        )
        try:
            with status_ctx:
                action, applied = poll_control_action(
                    client,
                    run_id,
                    action,
                    timeout=timeout,
                )
            timed_out = not applied
        except APIError as exc:
            _print_control_error(exc, run_id, err_console)
            err_console.print(f"[dim]Queued action ID: {rich_escape(action.id)}.[/dim]")
            raise typer.Exit(1)

    if output == "json":
        output_data_as_json(action.model_dump(by_alias=True), console)
        if timed_out:
            err_console.print(
                f"[yellow]Timed out after {timeout:g}s waiting for action "
                f"{rich_escape(action.id)} (state: {rich_escape(action.state)}).[/yellow]"
            )
            raise typer.Exit(1)
        return

    _render_control_action(action, console)
    if timed_out:
        console.print(
            f"[yellow]Timed out after {timeout:g}s waiting for update to apply "
            f"(action {rich_escape(action.id)} is still {rich_escape(action.state)}).[/yellow]"
        )
        raise typer.Exit(1)

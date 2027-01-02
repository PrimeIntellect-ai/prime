import argparse
import inspect
import json
import re
import sys
import time
from functools import wraps
from pathlib import Path
from typing import Any, Optional

import typer
from click.core import ParameterSource
from prime_evals import EvalsAPIError, EvalsClient, InvalidEvaluationError
from rich.progress import Progress
from rich.syntax import Syntax
from rich.table import Table

from ..client import APIClient, APIError
from ..core import Config, is_http_status
from ..utils import (
    DefaultCommandGroup,
    PlainTyper,
    get_console,
    json_output_help,
    output_data_as_json,
)
from ..utils.display import get_eval_viewer_url
from ..utils.env_metadata import find_environment_metadata
from ..utils.eval_config import (
    DEFAULT_ENDPOINTS_PATH,
    DEFAULT_ENV_DIR_PATH,
    DEFAULT_MODEL,
    build_extra_headers,
    build_hosted_eval_parser,
    load_endpoint_models,
    load_toml_config,
    merge_sampling_args,
    resolve_endpoints_file,
)
from ..utils.eval_environment import (
    _is_config_target,
    _resolve_environment_reference,
    _split_owner_and_name,
    _split_version,
)
from ..utils.eval_push import load_results_jsonl
from ..utils.hosted_eval import (
    EvalStatus,
    HostedEvalConfig,
    clean_logs,
    get_new_log_lines,
)

console = get_console()


LIST_EVALS_JSON_HELP = json_output_help(
    ".evaluations[] = {evaluation_id|id, environment_names[], model_name, status, metadata}",
    ".total = number",
)

EVAL_DETAIL_JSON_HELP = json_output_help(
    ". = evaluation object from Prime Evals",
    "Common keys: .evaluation_id? | .id, .environment_names[]?, .model_name?, "
    ".status?, .metadata?, .metrics?",
)

EVAL_SAMPLES_JSON_HELP = json_output_help(
    ".samples[] = sample object",
    "Common keys: .samples[].example_id?, .samples[].input?, .samples[].output?, .samples[].score?",
    ".total? = number",
    ".page? = number",
    ".limit? = number",
)

PUSH_EVAL_JSON_HELP = json_output_help(
    "Single push: .evaluation_id = string",
    "Auto-discovery batch push: .results[] = {path, status, eval_id?, error?}",
)

HOSTED_LOGS_DEFAULT_TAIL_LINES = 1000
HOSTED_LOGS_DEFAULT_POLL_INTERVAL_SECONDS = 5.0
HOSTED_RUN_DEFAULT_POLL_INTERVAL_SECONDS = 10.0
HOSTED_RUN_DEFAULT_NUM_EXAMPLES = 5
HOSTED_RUN_DEFAULT_ROLLOUTS_PER_EXAMPLE = 3
HOSTED_LOGS_RATE_LIMIT_THRESHOLD = 3
HOSTED_LOGS_RATE_LIMIT_WAIT_SECONDS = 30
HOSTED_LOGS_RETRY_WAIT_SECONDS = 10
HOSTED_LOGS_STATUS_UPDATE_EVERY_POLLS = 6
EVAL_TABLE_MAX_TEXT_WIDTH = 30
EVAL_RUN_EXAMPLE_COMMAND = "prime eval run primeintellect/gsm8k --hosted -n 10"
EVAL_HOSTED_LABEL = "HOSTED"
EVAL_LOCAL_LABEL = "LOCAL"
LOCAL_EVAL_REMOVED_MESSAGE = (
    "[red]Error:[/red] prime no longer runs evaluations locally. "
    "Add `--hosted` to run this one on the platform, or run it locally with prime-rl's "
    "`uv run eval` (or `vf-eval` from verifiers)."
)
EVAL_RUN_HELP = """\
Usage: prime eval run ENVIRONMENT --hosted [OPTIONS]

Run a hosted evaluation on the platform. ENVIRONMENT is an Environments Hub slug
(owner/name[@version]), a local environment name, or an eval TOML config.

Eval options:
  -m, --model TEXT                Model to evaluate (default: openai/gpt-4.1-mini)
  -n, --num-examples INTEGER      Examples to evaluate (-1 for all)
  -r, --rollouts-per-example INT  Rollouts per example
  -a, --env-args JSON             Environment arguments
  -x, --extra-env-kwargs JSON     Extra environment constructor arguments
  -S, --sampling-args JSON        Sampling arguments
  -t, --max-tokens INTEGER        Max tokens to generate
  -T, --temperature FLOAT         Sampling temperature
  -c, --max-concurrent INTEGER    Max concurrent requests
      --max-retries INTEGER       Max retries for transient errors
  -C, --state-columns TEXT        Comma-separated state columns to save
  -i, --independent-scoring       Score each rollout individually
  -v, --verbose                   Verbose runner output
  -b, --api-base-url TEXT         Inference base URL
  -k, --api-key-var TEXT          Environment variable holding the API key
      --api-client-type TEXT      Inference client type
      --header 'Name: Value'      Extra inference header (repeatable)
      --env-dir-path PATH         Local environments directory (default: ./environments)

Hosted options:
  --hosted                        Run on the platform (required)
  --env-path PATH                 Environment directory for upstream resolution
  --follow                        Stream logs until the evaluation finishes
  --poll-interval FLOAT           Log polling interval in seconds
  --timeout-minutes INTEGER       Evaluation timeout in minutes
  --allow-sandbox-access          Allow sandbox read/write access
  --allow-instances-access        Allow instance creation and management
  --allow-tunnel-access           Allow tunnel creation and management
  --custom-secrets JSON           Custom secrets for the runner
  --eval-name TEXT                Name for the evaluation

Related: prime eval logs EVAL_ID [-f], prime eval stop EVAL_ID
"""
# Legacy verifiers config fields/flags are accepted through the parser only so
# Prime can reject them with the hosted-specific unsupported-option message.
HOSTED_EVAL_CONFIG_EXTRA_FIELDS = {
    "debug",
    "timeout_minutes",
    "allow_sandbox_access",
    "allow_instances_access",
    "allow_tunnel_access",
    "eval_name",
}
HOSTED_LEGACY_UNSUPPORTED_FLAGS = {"--debug", "--tui", "-u"}
HOSTED_EVAL_CONFIG_FIELD_TYPES: dict[str, tuple[type[Any], str]] = {
    "env_dir_path": (str, "a non-empty string"),
    "num_examples": (int, "an integer"),
    "rollouts_per_example": (int, "an integer"),
    "timeout_minutes": (int, "an integer"),
    "allow_sandbox_access": (bool, "a boolean"),
    "allow_instances_access": (bool, "a boolean"),
    "allow_tunnel_access": (bool, "a boolean"),
    "max_tokens": (int, "an integer"),
    "max_concurrent": (int, "an integer"),
    "max_retries": (int, "an integer"),
    "independent_scoring": (bool, "a boolean"),
    "verbose": (bool, "a boolean"),
    "api_client_type": (str, "a non-empty string"),
    "api_base_url": (str, "a non-empty string"),
    "api_key_var": (str, "a non-empty string"),
    "eval_name": (str, "a non-empty string"),
}
HOSTED_SUPPORTED_TOML_FIELDS = {
    "allow_instances_access",
    "allow_sandbox_access",
    "allow_tunnel_access",
    "api_base_url",
    "api_client_type",
    "api_key_var",
    "endpoint_id",
    "endpoints_path",
    "env_id",
    "env_args",
    "env_dir_path",
    "eval_name",
    "extra_env_kwargs",
    "header",
    "headers",
    "independent_scoring",
    "max_concurrent",
    "verbose",
    "max_retries",
    "max_tokens",
    "model",
    "num_examples",
    "rollouts_per_example",
    "sampling_args",
    "state_columns",
    "temperature",
    "timeout_minutes",
}


class DefaultGroup(DefaultCommandGroup):
    def format_usage(self, ctx, formatter):
        formatter.write_usage(
            ctx.command_path,
            "[OPTIONS] ENVIRONMENT [ARGS]... | COMMAND [ARGS]...",
        )


subcommands_app = PlainTyper()


def _write_eval_run_help() -> None:
    sys.stdout.write(EVAL_RUN_HELP)
    sys.stdout.flush()


def handle_errors(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except typer.Exit:
            raise
        except EvalsAPIError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]Unexpected error:[/red] {e}")
            raise typer.Exit(1)

    return wrapper


def _validate_output_format(output: str, allowed: list[str]) -> None:
    if output not in allowed:
        console.print(f"[red]Error:[/red] output must be one of: {', '.join(allowed)}")
        raise typer.Exit(1)


def format_output(data: dict, output: str) -> None:
    if output == "json":
        output_data_as_json(data, console)
    else:
        syntax = Syntax(json.dumps(data, indent=2), "json", theme="monokai")
        console.print(syntax)


def _parse_json_object_option(raw: Optional[str], option_name: str) -> Optional[dict[str, Any]]:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        console.print(f"[red]Error:[/red] invalid {option_name}: {exc}")
        raise typer.Exit(1) from exc

    if type(parsed) is not dict:
        console.print(f"[red]Error:[/red] {option_name} must be a JSON object")
        raise typer.Exit(1)

    return parsed


def _parse_string_map_option(raw: Optional[str], option_name: str) -> Optional[dict[str, str]]:
    parsed = _parse_json_object_option(raw, option_name)
    if parsed is None:
        return None

    for key, value in parsed.items():
        if type(key) is not str or type(value) is not str:
            console.print(
                f"[red]Error:[/red] {option_name} must contain only string keys and values"
            )
            raise typer.Exit(1)

    return parsed


def _validate_json_object_field(merged: dict[str, Any], field_name: str) -> None:
    field_value = merged.get(field_name)
    if field_value is None:
        return
    if not isinstance(field_value, dict):
        console.print(f"[red]Error:[/red] hosted eval config `{field_name}` must be a TOML table")
        raise typer.Exit(1)

    try:
        json.dumps(field_value)
    except (TypeError, ValueError) as exc:
        console.print(
            "[red]Error:[/red] hosted eval config "
            f"`{field_name}` must contain only JSON-serializable values"
        )
        raise typer.Exit(1) from exc


def _coerce_hosted_headers(raw: dict[str, Any]) -> list[str] | None:
    try:
        normalized = build_extra_headers(raw)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc

    if not normalized:
        return None
    return [f"{name}: {value}" for name, value in normalized.items()]


def _parse_hosted_eval_args(
    environment: str, passthrough_args: list[str], sampling_args: Optional[str]
) -> tuple[argparse.Namespace, set[str]]:
    """Parse the eval flags a hosted evaluation accepts; return them and the ones given."""
    argv = [environment, *passthrough_args]
    if sampling_args is not None:
        argv.extend(["--sampling-args", sampling_args])

    explicit_parser = build_hosted_eval_parser()
    for action in explicit_parser._actions:
        if action.option_strings:
            action.default = argparse.SUPPRESS

    try:
        parsed, unknown = build_hosted_eval_parser().parse_known_args(argv)
        explicit, _ = explicit_parser.parse_known_args(argv)
    except SystemExit as exc:
        raise typer.Exit(exc.code) from exc

    unsupported_flags: list[str] = []
    for arg in unknown:
        flag = arg.split("=", 1)[0]
        if flag.startswith("-") and flag not in unsupported_flags:
            unsupported_flags.append(flag)
    if unsupported_flags:
        console.print(
            "[red]Error:[/red] hosted eval CLI does not support: "
            + ", ".join(f"`{flag}`" for flag in unsupported_flags)
        )
        raise typer.Exit(1)
    if unknown:
        console.print(f"[red]Error:[/red] unrecognized arguments: {' '.join(unknown)}")
        raise typer.Exit(2)

    provided_dests = {dest for dest in vars(explicit) if dest != "env_id_or_config"}
    return parsed, provided_dests


def _reject_legacy_unsupported_hosted_flags(passthrough_args: list[str]) -> None:
    unsupported_flags = []
    for arg in passthrough_args:
        flag = arg.split("=", 1)[0]
        if flag in HOSTED_LEGACY_UNSUPPORTED_FLAGS and flag not in unsupported_flags:
            unsupported_flags.append(flag)

    if not unsupported_flags:
        return

    console.print(
        "[red]Error:[/red] hosted eval CLI does not support: "
        + ", ".join(f"`{flag}`" for flag in unsupported_flags)
    )
    raise typer.Exit(1)


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze_json_value(nested)) for key, nested in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _validate_hosted_config_field(
    merged: dict[str, Any], field_name: str, expected_type: type[Any], description: str
) -> None:
    field_value = merged.get(field_name)
    if field_value is None:
        return
    if type(field_value) is not expected_type:
        console.print(f"[red]Error:[/red] `{field_name}` must be {description}")
        raise typer.Exit(1)
    if expected_type is str and not field_value:
        console.print(f"[red]Error:[/red] `{field_name}` must be {description}")
        raise typer.Exit(1)


def _resolve_hosted_config_model(raw_config: dict[str, Any], config_path: Path) -> str:
    raw_endpoint_id = raw_config.get("endpoint_id")
    raw_model = raw_config.get("model")

    if raw_endpoint_id is not None and raw_model is not None:
        console.print(
            "[red]Error:[/red] hosted eval config cannot set both `endpoint_id` and `model`"
        )
        raise typer.Exit(1)

    if raw_endpoint_id is None:
        if raw_model is None:
            return DEFAULT_MODEL
        if type(raw_model) is not str or not raw_model:
            console.print("[red]Error:[/red] `model` must be a non-empty string")
            raise typer.Exit(1)
        return raw_model

    if type(raw_endpoint_id) is not str or not raw_endpoint_id:
        console.print("[red]Error:[/red] `endpoint_id` must be a non-empty string")
        raise typer.Exit(1)

    endpoints_path = raw_config.get("endpoints_path", DEFAULT_ENDPOINTS_PATH)
    if type(endpoints_path) is not str or not endpoints_path:
        console.print("[red]Error:[/red] `endpoints_path` must be a non-empty string")
        raise typer.Exit(1)

    endpoints_path_obj = Path(endpoints_path)
    if "endpoints_path" in raw_config and not endpoints_path_obj.is_absolute():
        endpoints_path = str((config_path.parent / endpoints_path_obj).resolve())

    resolved_endpoints_file = resolve_endpoints_file(endpoints_path)
    if resolved_endpoints_file is None or resolved_endpoints_file.suffix != ".toml":
        console.print(
            "[red]Error:[/red] `endpoint_id` requires an endpoints.toml registry "
            "via `endpoints_path`"
        )
        raise typer.Exit(1)

    try:
        endpoints = load_endpoint_models(endpoints_path)
    except (OSError, ValueError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc
    if raw_endpoint_id not in endpoints:
        console.print(
            f"[red]Error:[/red] endpoint_id '{raw_endpoint_id}' not found in {endpoints_path}"
        )
        raise typer.Exit(1)

    endpoint_group = endpoints[raw_endpoint_id]
    endpoint_models = set(endpoint_group)
    if len(endpoint_models) != 1:
        console.print(
            f"[red]Error:[/red] endpoint_id '{raw_endpoint_id}' resolves to multiple models: "
            f"{sorted(endpoint_models)}"
        )
        raise typer.Exit(1)

    return endpoint_group[0]


def _validate_single_hosted_eval_config(
    merged: dict[str, Any], config_path: Path
) -> dict[str, Any]:
    unsupported_fields = sorted(
        field_name for field_name in merged if field_name not in HOSTED_SUPPORTED_TOML_FIELDS
    )
    if unsupported_fields:
        console.print(
            "[red]Error:[/red] hosted eval config does not support: "
            + ", ".join(f"`{field}`" for field in unsupported_fields)
        )
        raise typer.Exit(1)

    env_id = merged.get("env_id")
    if type(env_id) is not str or not env_id:
        console.print("[red]Error:[/red] hosted eval config requires a non-empty `env_id`")
        raise typer.Exit(1)

    _validate_json_object_field(merged, "env_args")
    _validate_json_object_field(merged, "sampling_args")
    _validate_json_object_field(merged, "extra_env_kwargs")
    state_columns = merged.get("state_columns")
    if state_columns is not None and (
        not isinstance(state_columns, list)
        or any(type(item) is not str or not item for item in state_columns)
    ):
        console.print("[red]Error:[/red] `state_columns` must be a list of non-empty strings")
        raise typer.Exit(1)

    headers = _coerce_hosted_headers(merged)
    merged.pop("header", None)
    merged.pop("headers", None)
    if headers is not None:
        merged["headers"] = headers

    for field_name, (expected_type, description) in HOSTED_EVAL_CONFIG_FIELD_TYPES.items():
        _validate_hosted_config_field(merged, field_name, expected_type, description)

    temperature = merged.get("temperature")
    if temperature is not None and type(temperature) not in {int, float}:
        console.print("[red]Error:[/red] `temperature` must be a number")
        raise typer.Exit(1)
    if type(temperature) is int:
        merged["temperature"] = float(temperature)

    merged["sampling_args"] = (
        merge_sampling_args(
            merged.get("sampling_args"),
            max_tokens=merged.pop("max_tokens", None),
            temperature=merged.pop("temperature", None),
            prefer_existing_keys=True,
        )
        or None
    )

    merged["model"] = _resolve_hosted_config_model(merged, config_path)
    return merged


def _load_hosted_eval_configs(config_path_str: str) -> list[dict[str, Any]]:
    config_path = Path(config_path_str)
    try:
        loaded_configs = load_toml_config(
            config_path,
            extra_valid_fields=HOSTED_EVAL_CONFIG_EXTRA_FIELDS,
        )
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc

    return [
        _validate_single_hosted_eval_config(dict(config), config_path) for config in loaded_configs
    ]


def _fetch_eval_status(client: APIClient, eval_id: str) -> dict[str, Any]:
    return client.get(f"/evaluations/{eval_id}")


def _fetch_logs(client: APIClient, eval_id: str) -> str:
    response = client.get(f"/hosted-evaluations/{eval_id}/logs")
    return response.get("logs") or ""


def _build_hosted_eval_config(config: HostedEvalConfig) -> dict[str, Any]:
    eval_config: dict[str, Any] = {
        "num_examples": config.num_examples,
        "rollouts_per_example": config.rollouts_per_example,
        "allow_sandbox_access": config.allow_sandbox_access,
        "allow_instances_access": config.allow_instances_access,
        "allow_tunnel_access": config.allow_tunnel_access,
    }

    if config.env_args:
        eval_config["env_args"] = config.env_args
    if config.timeout_minutes is not None:
        eval_config["timeout_minutes"] = config.timeout_minutes
    if config.custom_secrets:
        eval_config["custom_secrets"] = config.custom_secrets
    if config.sampling_args:
        eval_config["sampling_args"] = config.sampling_args
    if config.max_concurrent is not None:
        eval_config["max_concurrent"] = config.max_concurrent
    if config.max_retries is not None:
        eval_config["max_retries"] = config.max_retries
    if config.state_columns:
        eval_config["state_columns"] = config.state_columns
    if config.independent_scoring:
        eval_config["independent_scoring"] = True
    if config.verbose:
        eval_config["verbose"] = True
    if config.headers:
        eval_config["headers"] = config.headers
    if config.extra_env_kwargs:
        eval_config["extra_env_kwargs"] = config.extra_env_kwargs
    if config.api_client_type:
        eval_config["api_client_type"] = config.api_client_type
    if config.api_base_url:
        eval_config["api_base_url"] = config.api_base_url
    if config.api_key_var:
        eval_config["api_key_var"] = config.api_key_var

    return eval_config


def _create_hosted_evaluations(
    config: HostedEvalConfig, environment_ids: Optional[list[str]] = None
) -> dict[str, Any]:
    api_client = APIClient()
    # Explicit empty list stays empty; only None falls back to the config's
    # single environment.
    if environment_ids is None:
        environment_ids = [config.environment_id] if config.environment_id else []
    # Runs in place of environments, so it's sent only when there is one.
    taskset = {"taskset": config.taskset} if config.taskset else {}

    # team_id is not passed explicitly: the SDK falls back to the injected
    # client's config.team_id, same source as before the refactor.
    created = EvalsClient(api_client).create_hosted_evaluation(
        environment_ids,
        config.inference_model,
        _build_hosted_eval_config(config),
        name=config.name or None,
        **taskset,
    )
    evaluation_id = created.get("evaluation_id")
    evaluation_ids = created.get("evaluation_ids")

    if not evaluation_id and not evaluation_ids:
        raise APIError(f"Failed to get evaluation ID from response: {created}")

    return created


def _print_eval_status(eval_data: dict[str, Any]) -> None:
    status_str, status = _parse_eval_status(eval_data)
    color = status.color if status else "white"

    console.print(f"[{color}]Status: {status_str}[/{color}]")

    error_message = eval_data.get("error_message")
    if error_message:
        console.print(f"[red]Error:[/red] {error_message}")

    viewer_url = eval_data.get("viewer_url")
    if viewer_url:
        console.print(f"[dim]View: {viewer_url}[/dim]")
        return

    eval_id = eval_data.get("evaluation_id")
    if eval_id:
        console.print(f"[dim]View: {get_eval_viewer_url(eval_id)}[/dim]")


def _parse_eval_status(eval_data: dict[str, Any]) -> tuple[str, EvalStatus | None]:
    raw_status = eval_data.get("status")
    status_str = raw_status if type(raw_status) is str else "UNKNOWN"

    try:
        return status_str, EvalStatus(status_str)
    except ValueError:
        return status_str, None


def _handle_log_poll_error(eval_id: str, exc: APIError, consecutive_errors: int) -> None:
    if is_http_status(exc, 404):
        console.print(f"\n[red]Evaluation {eval_id} not found.[/red]")
        raise typer.Exit(1) from exc

    if not is_http_status(exc, 429):
        raise exc

    if consecutive_errors >= HOSTED_LOGS_RATE_LIMIT_THRESHOLD:
        console.print(
            f"[yellow]Rate limited. Waiting {HOSTED_LOGS_RATE_LIMIT_WAIT_SECONDS:.0f}s...[/yellow]"
        )
        time.sleep(HOSTED_LOGS_RATE_LIMIT_WAIT_SECONDS)
    else:
        time.sleep(HOSTED_LOGS_RETRY_WAIT_SECONDS)


def _display_logs_follow(eval_id: str, poll_interval: float) -> None:
    console.print(f"[dim]Watching logs for evaluation {eval_id}... (Ctrl+C to stop)[/dim]\n")

    client = APIClient()
    last_logs = ""
    consecutive_errors = 0
    no_logs_polls = 0

    while True:
        try:
            eval_data = _fetch_eval_status(client, eval_id)
            status_str, status = _parse_eval_status(eval_data)

            if status and status in EvalStatus.terminal_statuses():
                final_logs = clean_logs(_fetch_logs(client, eval_id))
                if final_logs and final_logs != last_logs:
                    for line in get_new_log_lines(last_logs, final_logs):
                        console.print(line)
                    last_logs = final_logs
                console.print()
                _print_eval_status(eval_data)
                if status != EvalStatus.COMPLETED:
                    raise typer.Exit(1)
                return

            raw_logs = _fetch_logs(client, eval_id)
            logs = clean_logs(raw_logs) if raw_logs else ""
            consecutive_errors = 0

            if logs and logs != last_logs:
                for line in get_new_log_lines(last_logs, logs):
                    console.print(line)
                last_logs = logs
                no_logs_polls = 0
            else:
                no_logs_polls += 1

            if no_logs_polls > 0 and no_logs_polls % HOSTED_LOGS_STATUS_UPDATE_EVERY_POLLS == 0:
                console.print(f"[dim]Evaluation status: {status_str} (waiting for logs...)[/dim]")
        except APIError as exc:
            consecutive_errors += 1
            _handle_log_poll_error(eval_id, exc, consecutive_errors)
            continue

        time.sleep(poll_interval)


def _display_logs_once(eval_id: str, tail: int) -> None:
    client = APIClient()
    eval_data = _fetch_eval_status(client, eval_id)
    raw_logs = _fetch_logs(client, eval_id)
    logs = clean_logs(raw_logs) if raw_logs else ""

    if logs:
        for line in logs.splitlines()[-tail:]:
            console.print(line)
    else:
        console.print("[yellow]No logs available.[/yellow]")

    console.print()
    _print_eval_status(eval_data)


def _display_logs(
    eval_id: str,
    tail: int,
    follow: bool,
    poll_interval: float = HOSTED_LOGS_DEFAULT_POLL_INTERVAL_SECONDS,
) -> None:
    try:
        if follow:
            _display_logs_follow(eval_id, poll_interval)
        else:
            _display_logs_once(eval_id, tail)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped watching logs. Evaluation continues running.[/dim]")
    except typer.Exit:
        raise
    except APIError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


def _resolve_stored_taskset(
    client: APIClient, owner: str, name: str, release: Optional[str]
) -> Optional[str]:
    """The taskset release to run, as owner/name@RELEASE. None if there is no such
    taskset, or the caller can't read it."""
    try:
        taskset = client.get(f"/hub/tasksets/{owner}/{name}")
    except APIError as exc:
        if is_http_status(exc, 404):
            return None
        raise

    if release in (None, "latest"):
        release = taskset.get("latest_release")
        if release is None:
            console.print(f"[red]Error:[/red] taskset {owner}/{name} has no releases yet")
            console.print(
                f"[yellow]Make one with `prime tasksets release {owner}/{name}` first.[/yellow]"
            )
            raise typer.Exit(1)
    return f"{owner}/{name}@{release}"


def _resolve_hosted_environment(
    environment: str,
    *,
    env_dir_path: Optional[str],
    env_path: Optional[str],
) -> tuple[str, Optional[str]]:
    """The environment to run, as its slug and ID.

    An owner's environments and stored tasksets share one set of names, so a slug
    that is no environment can be a taskset. That gives its release and no ID."""
    resolved = _resolve_environment_reference(environment, env_dir_path or DEFAULT_ENV_DIR_PATH)

    platform_slug = resolved.platform_slug or resolved.upstream_slug
    if platform_slug is None and env_path:
        metadata = find_environment_metadata(
            env_name=resolved.env_name,
            env_path=Path(env_path),
            module_name=resolved.env_name.replace("-", "_"),
        )
        owner = metadata.get("owner") if metadata else None
        name = metadata.get("name") if metadata else None
        if owner and name:
            platform_slug = f"{owner}/{name}"

    if platform_slug is None:
        console.print(
            "[red]Error:[/red] hosted evaluations require an upstream environment on the platform"
        )
        console.print(
            "[yellow]Use an environment slug or publish the local environment "
            "with `prime env push`.[/yellow]"
        )
        raise typer.Exit(1)

    parts = _split_owner_and_name(platform_slug)
    if parts is None:
        console.print(f"[red]Error:[/red] invalid environment slug: {platform_slug}")
        raise typer.Exit(1)

    owner, env_name = parts
    api_client = APIClient()
    try:
        response = api_client.get(f"/environmentshub/{owner}/{env_name}/@latest")
    except APIError as exc:
        if is_http_status(exc, 404) or "not found" in str(exc).lower():
            if resolved.install_mode == "remote":
                release = _split_version(environment)[1]
                taskset = _resolve_stored_taskset(api_client, owner, env_name, release)
                if taskset is not None:
                    console.print(f"[dim]Using stored taskset {taskset}[/dim]")
                    return taskset, None
            console.print(
                "[red]Error:[/red] hosted evaluations require an environment "
                "that is published to the platform"
            )
            console.print(f"[yellow]Publish {platform_slug} with `prime env push` first.[/yellow]")
            if resolved.install_mode == "remote":
                console.print(
                    "[yellow]If it is a stored taskset, check its name and that you can "
                    "read it.[/yellow]"
                )
            raise typer.Exit(1) from exc
        raise

    details = response.get("data", response)
    environment_id = details.get("id")
    if not environment_id:
        console.print(f"[red]Error:[/red] could not resolve environment id for {platform_slug}")
        raise typer.Exit(1)

    if resolved.install_mode == "local" and resolved.recommend_push:
        console.print(
            "[yellow]Local environment code differs from the latest published version of "
            f"{platform_slug}.[/yellow]"
        )
    console.print(
        f"[dim]Hosted evaluations always use the latest published version of {platform_slug}.[/dim]"
    )
    console.print(f"[dim]Using hosted environment {platform_slug}@latest[/dim]")
    return platform_slug, str(environment_id)


@subcommands_app.command("list", epilog=LIST_EVALS_JSON_HELP)
@handle_errors
def list_evals(
    output: str = typer.Option("table", "--output", "-o", help="table|json"),
    num: int = typer.Option(20, "--num", "-n", help="Items per page"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    env: Optional[str] = typer.Option(
        None,
        "--env",
        "--env-name",
        "-e",
        help="Filter by environment (e.g., 'gsm8k' or 'owner/gsm8k')",
    ),
) -> None:
    """List evaluations."""
    _validate_output_format(output, ["table", "json"])

    if num < 1 or page < 1:
        console.print("[red]Error:[/red] --num and --page must be at least 1")
        raise typer.Exit(1)

    try:
        api_client = APIClient()
        config = Config()
        client = EvalsClient(api_client)

        skip = (page - 1) * num
        data = client.list_evaluations(
            env_name=env,
            team_id=config.team_id,
            skip=skip,
            limit=num,
        )

        if output == "json":
            output_data_as_json(data, console)
            return

        evals = data.get("evaluations", [])

        if not evals:
            if page > 1:
                console.print("[yellow]No more results.[/yellow]")
            else:
                console.print("[yellow]No evaluations found.[/yellow]")
            return

        table = Table(title="Evaluations")
        table.add_column("ID", style="cyan")
        table.add_column("Environment", style="blue")
        table.add_column("Model", style="magenta")
        table.add_column("Status", style="yellow")
        table.add_column("Type", style="green", justify="center")
        table.add_column("Examples", style="dim", justify="right")
        table.add_column("Rollouts", style="dim", justify="right")

        for e in evals:
            eval_id = str(e.get("evaluation_id", e.get("id", "")))
            metadata = e.get("metadata", {})
            num_examples = metadata.get("num_examples", "-")
            rollouts_per_example = metadata.get("rollouts_per_example", "-")

            env_name = "-"
            environment_names = e.get("environment_names", [])
            if environment_names and len(environment_names) > 0:
                env_name = environment_names[0]

            is_hosted = bool(e.get("is_hosted"))
            execution_mode = EVAL_HOSTED_LABEL if is_hosted else EVAL_LOCAL_LABEL

            table.add_row(
                eval_id if eval_id else "",
                str(env_name)[:EVAL_TABLE_MAX_TEXT_WIDTH],
                str(e.get("model_name", ""))[:EVAL_TABLE_MAX_TEXT_WIDTH],
                str(e.get("status", "")),
                execution_mode,
                str(num_examples),
                str(rollouts_per_example),
            )

        console.print(table)
        total = data.get("total", 0)
        if total > page * num:
            console.print(
                f"\n[yellow]Showing page {page} of results. "
                f"Use --page {page + 1} to see more.[/yellow]"
            )
        else:
            console.print(f"\n[dim]Total: {total} evaluation(s)[/dim]")

    except EvalsAPIError as e:
        console.print(f"[red]API Error:[/red] {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        console.print(
            "[yellow]Response may contain invalid data. "
            "Try --output json to see raw response.[/yellow]"
        )
        raise typer.Exit(1)


@subcommands_app.command("get", epilog=EVAL_DETAIL_JSON_HELP)
@handle_errors
def get_eval(
    eval_id: str = typer.Argument(..., help="The ID of the evaluation to retrieve"),
    output: str = typer.Option("json", "--output", "-o", help="json|pretty"),
) -> None:
    _validate_output_format(output, ["json", "pretty"])

    api_client = APIClient()
    client = EvalsClient(api_client)
    data = client.get_evaluation(eval_id)
    format_output(data, output)


@subcommands_app.command("samples", epilog=EVAL_SAMPLES_JSON_HELP)
@handle_errors
def get_samples(
    eval_id: str = typer.Argument(..., help="The ID of the evaluation"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    num: int = typer.Option(100, "--num", "-n", help="Items per page"),
    output: str = typer.Option("json", "--output", "-o", help="json|pretty"),
) -> None:
    _validate_output_format(output, ["json", "pretty"])

    api_client = APIClient()
    client = EvalsClient(api_client)
    data = client.get_samples(eval_id, page=page, limit=num)
    format_output(data, output)


def _load_eval_directory(directory: Path) -> dict:
    with open(directory / "metadata.json") as f:
        metadata = json.load(f)

    env_field = metadata.get("env_id") or metadata.get("env")
    if not env_field or "model" not in metadata:
        raise ValueError(
            f"Missing required 'env_id' or 'model' field in {directory / 'metadata.json'}"
        )

    results = load_results_jsonl(directory / "results.jsonl")

    for sample in results:
        if "id" in sample and "example_id" not in sample:
            sample["example_id"] = sample["id"]

    avg_pattern = re.compile(r"^avg_(.+)$")
    metrics = {}
    metadata_copy = {}
    for key, value in metadata.items():
        if match := avg_pattern.match(key):
            metrics[match.group(1)] = value
        else:
            metadata_copy[key] = value

    return {
        "eval_name": f"{env_field}-{metadata['model']}",
        "model_name": metadata["model"],
        "env": env_field,
        "metrics": metrics,
        "metadata": metadata_copy,
        "results": results,
    }


def _has_eval_files(directory: Path) -> bool:
    return (directory / "metadata.json").exists() and (directory / "results.jsonl").exists()


def _validate_eval_path(path_str: str) -> Path:
    """Validate and return the evaluation directory path."""
    path = Path(path_str)

    if path.is_file():
        # Auto-correct: if user passed metadata.json or results.jsonl, use parent directory
        if path.name in ("metadata.json", "results.jsonl"):
            parent = path.parent
            if _has_eval_files(parent):
                return parent
            raise ValueError(
                f"Directory '{parent}' must contain both metadata.json and results.jsonl"
            )
        raise ValueError(
            f"Expected a directory path, but got file: {path}\n"
            f"Pass a directory containing metadata.json and results.jsonl"
        )

    if path.is_dir():
        if _has_eval_files(path):
            return path

        has_metadata = (path / "metadata.json").exists()
        has_results = (path / "results.jsonl").exists()
        if has_metadata and not has_results:
            raise ValueError(f"Directory '{path}' is missing results.jsonl")
        elif has_results and not has_metadata:
            raise ValueError(f"Directory '{path}' is missing metadata.json")
        else:
            raise ValueError(f"Directory '{path}' is missing both metadata.json and results.jsonl")

    raise FileNotFoundError(f"Path not found: {path}")


def _discover_eval_outputs() -> list[Path]:
    outputs_dir = Path("outputs/evals")
    if not outputs_dir.exists():
        return []

    eval_dirs = []
    for env_dir in outputs_dir.iterdir():
        if not env_dir.is_dir():
            continue
        for run_dir in env_dir.iterdir():
            if run_dir.is_dir() and _has_eval_files(run_dir):
                eval_dirs.append(run_dir)

    return sorted(eval_dirs)


def _resolve_eval_viewer_url(evaluation_id: str, response: Optional[dict[str, Any]] = None) -> str:
    viewer_url = response.get("viewer_url") if response else None
    if viewer_url:
        return str(viewer_url)
    return get_eval_viewer_url(evaluation_id)


def _push_samples_with_progress(
    client: EvalsClient, evaluation_id: str, samples: list[dict[str, Any]]
) -> None:
    if not console.is_terminal or not _push_samples_accepts_progress_callback(client):
        client.push_samples(evaluation_id, samples)
        return

    with Progress(console=console, transient=True) as progress:
        task_id = progress.add_task("Uploading samples", total=len(samples))
        client.push_samples(
            evaluation_id,
            samples,
            progress_callback=lambda uploaded: progress.update(task_id, advance=uploaded),
        )


def _push_samples_accepts_progress_callback(client: EvalsClient) -> bool:
    try:
        parameters = inspect.signature(client.push_samples).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "progress_callback" or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _require_published_environment_for_eval_push(env_name: str, eval_path: Path) -> None:
    console.print("[red]Error:[/red] Evaluation uploads require a pushed environment.")
    console.print(
        f"[yellow]Push '{env_name}' before uploading this evaluation:[/yellow] "
        f"prime env push {env_name}"
    )
    console.print("[dim]Then retry with an owner-qualified environment:[/dim]")
    console.print(f"[dim]  --env <owner>/{env_name}[/dim]")
    console.print(f"[dim]Example: prime eval push {eval_path} --env <owner>/{env_name}[/dim]")
    raise typer.Exit(1)


def _push_single_eval(
    config_path: str,
    env_slug: Optional[str],
    run_id: Optional[str],
    eval_id: Optional[str],
    is_public: bool = False,
    name: Optional[str] = None,
) -> str:
    path = _validate_eval_path(config_path)
    eval_data = _load_eval_directory(path)
    eval_name = name or eval_data["eval_name"]
    console.print(f"[blue]✓ Loaded eval data:[/blue] {path}")

    detected_env = eval_data.get("env_id") or eval_data.get("env")
    if not env_slug and detected_env and not run_id and not eval_id:
        env_slug = detected_env

    environments = None
    if env_slug and not run_id and not eval_id:
        if "/" not in env_slug:
            _require_published_environment_for_eval_push(env_slug, path)
        environments = [{"slug": env_slug}]

    console.print()

    api_client = APIClient()
    client = EvalsClient(api_client)

    if eval_id:
        console.print(f"[blue]Checking evaluation:[/blue] {eval_id}")
        try:
            client.get_evaluation(eval_id)
            console.print("[green]✓ Found existing evaluation[/green]")

            console.print("[blue]Updating evaluation...[/blue]")
            client.update_evaluation(
                evaluation_id=eval_id,
                name=eval_name,
                model_name=eval_data.get("model_name"),
                framework=eval_data.get("metadata", {}).get("framework", "verifiers"),
                task_type=eval_data.get("metadata", {}).get("task_type"),
                metadata=eval_data.get("metadata"),
                metrics=eval_data.get("metrics"),
                tags=eval_data.get("tags", []),
            )
            console.print(f"[green]✓ Updated evaluation:[/green] {eval_id}")
        except Exception as e:
            console.print(f"[red]Error:[/red] Could not update evaluation {eval_id}: {e}")
            raise
        console.print()
    else:
        console.print("[blue]Creating evaluation...[/blue]")
        create_response = client.create_evaluation(
            name=eval_name,
            environments=environments,
            run_id=run_id,
            model_name=eval_data.get("model_name"),
            framework=eval_data.get("metadata", {}).get("framework", "verifiers"),
            task_type=eval_data.get("metadata", {}).get("task_type"),
            metadata=eval_data.get("metadata"),
            metrics=eval_data.get("metrics"),
            tags=eval_data.get("tags", []),
            is_public=is_public,
        )

        eval_id = create_response.get("evaluation_id")
        if not eval_id:
            raise ValueError("Failed to get evaluation ID from response")

        console.print(f"[green]✓ Created evaluation:[/green] {eval_id}")
        console.print()

    results = eval_data.get("results", [])
    if results:
        console.print(f"[blue]Pushing {len(results)} samples...[/blue]")
        _push_samples_with_progress(client, eval_id, results)
        console.print("[green]✓ Samples pushed successfully[/green]")
        console.print()

    console.print("[blue]Finalizing evaluation...[/blue]")
    finalize_response = client.finalize_evaluation(eval_id, metrics=eval_data.get("metrics"))
    viewer_url = _resolve_eval_viewer_url(eval_id, finalize_response)
    console.print("[green]✓ Evaluation finalized[/green]")
    console.print()

    console.print("[green]✓ Success[/green]")
    console.print(f"[blue]Evaluation ID:[/blue] {eval_id}")
    console.print(f"[dim]View results:[/dim] {viewer_url}")
    console.print()
    console.print("[dim]Inspect evaluation data:[/dim]")
    console.print(f"  prime eval get {eval_id}")
    console.print(f"  prime eval samples {eval_id}")

    return eval_id


@subcommands_app.command("push", epilog=PUSH_EVAL_JSON_HELP)
@handle_errors
def push_eval(
    config_path: Optional[str] = typer.Argument(
        None,
        help=(
            "Path to eval directory containing metadata.json and results.jsonl. "
            "If not provided, auto-discovers from outputs/evals/"
        ),
    ),
    env_id: Optional[str] = typer.Option(
        None,
        "--env",
        "--env-id",
        "-e",
        help=(
            "Published environment slug (owner/name). "
            "Push local environments with `prime env push` first."
        ),
    ),
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        "-r",
        help="Link to existing training run id",
    ),
    eval_id: Optional[str] = typer.Option(
        None,
        "--eval",
        "--eval-id",
        help="Push to existing evaluation id",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="Explicit evaluation name override",
    ),
    output: str = typer.Option("pretty", "--output", "-o", help="json|pretty"),
    is_public: bool = typer.Option(
        False,
        "--public",
        help="Make the pushed evaluation public. Evaluations are private by default.",
    ),
) -> None:
    """Push evaluation data to Prime Evals.

    The directory must contain metadata.json and results.jsonl files.

    \b
    Examples:
        prime eval push                                    # Push current dir or auto-discover
        prime eval push outputs/evals/gsm8k--gpt-4/abc123  # Push specific directory
        prime eval push --env owner/gsm8k                  # Push with environment override
        prime eval push --name "gsm8k smoke test"         # Override evaluation display name
        prime eval push --public                           # Create a public evaluation
        prime eval push --eval xyz789 --name "rerun"      # Update an existing evaluation name
    """
    try:
        if eval_id and is_public:
            console.print(
                "[red]Error:[/red] The --public flag cannot be used with --eval-id. "
                "Visibility can only be set when creating a new evaluation."
            )
            raise typer.Exit(1)

        if config_path is None and eval_id:
            console.print("[red]Error:[/red] Cannot use --eval-id with auto-discovery")
            console.print()
            console.print("[yellow]Tip:[/yellow] Specify an explicit path when using --eval-id:")
            console.print("  prime eval push /path/to/eval/data --eval-id <eval-id>")
            console.print("  prime eval push outputs/evals/env--model/run-id --eval-id <eval-id>")
            raise typer.Exit(1)

        if config_path is None:
            current_dir = Path(".")
            if _has_eval_files(current_dir):
                result_eval_id = _push_single_eval(".", env_id, run_id, eval_id, is_public, name)
                if output == "json":
                    console.print()
                    output_data_as_json({"evaluation_id": result_eval_id}, console)
                return

            eval_dirs = _discover_eval_outputs()
            if not eval_dirs:
                console.print("[red]Error:[/red] No evaluation outputs found")
                console.print(
                    "[yellow]Hint:[/yellow] Run from a directory with "
                    "metadata.json and results.jsonl, or from a directory containing outputs/evals/"
                )
                raise typer.Exit(1)

            console.print(f"[blue]Found {len(eval_dirs)} evaluation(s) to push:[/blue]")
            for eval_dir in eval_dirs:
                console.print(f"  - {eval_dir}")
            console.print()

            results = []
            for eval_dir in eval_dirs:
                try:
                    result_eval_id = _push_single_eval(
                        str(eval_dir), env_id, run_id, eval_id, is_public, name
                    )
                    results.append(
                        {"path": str(eval_dir), "eval_id": result_eval_id, "status": "success"}
                    )
                except Exception as e:
                    console.print(f"[red]Failed to push {eval_dir}:[/red] {e}")
                    results.append({"path": str(eval_dir), "error": str(e), "status": "failed"})
                console.print()

            success_count = sum(1 for r in results if r["status"] == "success")
            console.print(
                f"[blue]Summary:[/blue] {success_count}/{len(eval_dirs)} "
                f"evaluations pushed successfully"
            )

            if output == "json":
                output_data_as_json({"results": results}, console)

            if success_count < len(eval_dirs):
                raise typer.Exit(1)

            return

        result_eval_id = _push_single_eval(config_path, env_id, run_id, eval_id, is_public, name)

        if output == "json":
            console.print()
            output_data_as_json({"evaluation_id": result_eval_id}, console)

    except FileNotFoundError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    except json.JSONDecodeError as e:
        console.print(f"[red]Error:[/red] Invalid JSON in metadata.json: {e}")
        raise typer.Exit(1)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    except InvalidEvaluationError as e:
        console.print(f"[red]Error:[/red] {e}")
        console.print()
        console.print("[yellow]Tip:[/yellow] You must provide one of:")
        console.print("  --eval <eval_id>     (to update an existing evaluation)")
        console.print("  --run-id <run_id>    (to link to an existing training run)")
        console.print("  --env <env>          (published environment slug, e.g., 'owner/gsm8k')")
        console.print("  [or ensure owner/name 'env' or 'env_id' is set in metadata.json]")
        raise typer.Exit(1)
    except KeyError as e:
        console.print(f"[red]Error:[/red] Missing required field: {e}")
        console.print(
            "[yellow]Hint:[/yellow] metadata.json must contain 'env' (or 'env_id') and 'model'"
        )
        raise typer.Exit(1)
    except EvalsAPIError as e:
        console.print(f"[red]API Error:[/red] {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


app = PlainTyper(
    cls=DefaultGroup,
    help=(
        "Run evaluations or manage results (list, get, push, samples).\n\n"
        "By default, 'prime eval <environment>' runs 'prime eval run <environment>'."
    ),
    no_args_is_help=True,
)

app.add_typer(subcommands_app, name="")


@app.command("logs", no_args_is_help=True)
def logs_cmd(
    eval_id: str = typer.Argument(..., help="Evaluation id to get logs for"),
    tail: int = typer.Option(
        HOSTED_LOGS_DEFAULT_TAIL_LINES,
        "--tail",
        "-n",
        help="Number of lines to show",
    ),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output"),
    poll_interval: float = typer.Option(
        HOSTED_LOGS_DEFAULT_POLL_INTERVAL_SECONDS,
        "--poll-interval",
        help="Polling interval in seconds when following logs",
    ),
) -> None:
    """Get logs for a hosted evaluation."""
    _display_logs(eval_id, tail, follow, poll_interval=poll_interval)


@app.command("stop", no_args_is_help=True)
def stop_cmd(
    eval_id: str = typer.Argument(..., help="Evaluation id to stop"),
) -> None:
    """Stop a running hosted evaluation."""
    try:
        result = EvalsClient(APIClient()).cancel_hosted_evaluation(eval_id)
        message = result.get("message") or f"Evaluation {eval_id} cancelled."
        console.print(f"[green]✓ {message}[/green]")
        console.print(f"[dim]View results:[/dim] {get_eval_viewer_url(eval_id)}")
    except APIError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


@app.command(
    "run",
    help="Run a hosted evaluation on the platform",
    no_args_is_help=True,
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
        "help_option_names": [],
    },
)
def run_eval_cmd(
    ctx: typer.Context,
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment name/slug or TOML config path",
    ),
    env_path: Optional[str] = typer.Option(
        None,
        "--env-path",
        help=(
            "Path to the environment directory "
            "(used to locate .prime/.env-metadata.json for upstream resolution)"
        ),
    ),
    hosted: bool = typer.Option(
        False,
        "--hosted",
        help="Run the evaluation on the platform (required)",
    ),
    poll_interval: float = typer.Option(
        HOSTED_RUN_DEFAULT_POLL_INTERVAL_SECONDS,
        "--poll-interval",
        help="Polling interval in seconds for hosted evaluation status",
    ),
    follow: bool = typer.Option(
        False,
        "--follow",
        help="Follow hosted evaluation status and stream logs until completion",
    ),
    timeout_minutes: Optional[int] = typer.Option(
        None,
        "--timeout-minutes",
        help="Timeout in minutes for hosted evaluation",
    ),
    allow_sandbox_access: bool = typer.Option(
        False,
        "--allow-sandbox-access",
        help="Allow sandbox read/write access for hosted evaluations",
    ),
    allow_instances_access: bool = typer.Option(
        False,
        "--allow-instances-access",
        help="Allow instance creation and management for hosted evaluations",
    ),
    allow_tunnel_access: bool = typer.Option(
        False,
        "--allow-tunnel-access",
        help="Allow tunnel creation and management for hosted evaluations",
    ),
    custom_secrets: Optional[str] = typer.Option(
        None,
        "--custom-secrets",
        help='Custom secrets for hosted eval as JSON (e.g. \'{"API_KEY":"xxx"}\')',
    ),
    sampling_args: Optional[str] = typer.Option(
        None,
        "--sampling-args",
        help=(
            "Sampling args as JSON. "
            'Example: {"temperature": 0.7, "extra_body": {"provider": {"order": ["azure"]}}}'
        ),
    ),
    eval_name: Optional[str] = typer.Option(
        None,
        "--eval-name",
        help="Custom name for the hosted evaluation",
    ),
) -> None:
    """Run a hosted evaluation on the platform."""
    passthrough_args = list(ctx.args)

    if environment in ("-h", "--help") or any(arg in ("-h", "--help") for arg in passthrough_args):
        _write_eval_run_help()
        raise typer.Exit(0)

    if environment is None:
        console.print("[red]Error:[/red] Missing argument 'ENVIRONMENT'.")
        console.print(f"[dim]Example: {EVAL_RUN_EXAMPLE_COMMAND}[/dim]")
        raise typer.Exit(2)

    if environment.startswith("-"):
        console.print("[red]Error:[/red] Environment/config must be the first argument.")
        console.print(f"[dim]Example: {EVAL_RUN_EXAMPLE_COMMAND}[/dim]")
        raise typer.Exit(2)

    env_dir_path: Optional[str] = None
    poll_interval_was_provided = (
        ctx.get_parameter_source("poll_interval") == ParameterSource.COMMANDLINE
    )
    if not hosted:
        hosted_only_args = {
            "--follow": follow,
            "--poll-interval": poll_interval_was_provided,
            "--timeout-minutes": timeout_minutes is not None,
            "--allow-sandbox-access": allow_sandbox_access,
            "--allow-instances-access": allow_instances_access,
            "--allow-tunnel-access": allow_tunnel_access,
            "--custom-secrets": custom_secrets is not None,
            "--eval-name": eval_name is not None,
        }
        used_hosted_only_args = [flag for flag, used in hosted_only_args.items() if used]
        if used_hosted_only_args:
            console.print(
                "[red]Error:[/red] hosted-only options require `--hosted`: "
                + ", ".join(used_hosted_only_args)
            )
            raise typer.Exit(1)
        console.print(LOCAL_EVAL_REMOVED_MESSAGE)
        raise typer.Exit(1)

    if hosted:
        _reject_legacy_unsupported_hosted_flags(passthrough_args)
        parsed_args, cli_overrides = _parse_hosted_eval_args(
            environment,
            passthrough_args,
            sampling_args,
        )
        env_dir_path = parsed_args.env_dir_path if "env_dir_path" in cli_overrides else None

        cli_headers = None
        if "header" in cli_overrides:
            cli_headers = _coerce_hosted_headers({"header": parsed_args.header})

        hosted_target_configs: list[dict[str, Any]] = []
        if _is_config_target(environment):
            hosted_target_configs = _load_hosted_eval_configs(environment)
        else:
            hosted_target_configs = [
                {
                    "env_id": environment,
                    "env_dir_path": env_dir_path,
                    "model": DEFAULT_MODEL,
                    "num_examples": HOSTED_RUN_DEFAULT_NUM_EXAMPLES,
                    "rollouts_per_example": HOSTED_RUN_DEFAULT_ROLLOUTS_PER_EXAMPLE,
                    "env_args": None,
                    "timeout_minutes": None,
                    "allow_sandbox_access": True,
                    "allow_instances_access": False,
                    "allow_tunnel_access": True,
                    "sampling_args": None,
                    "max_concurrent": None,
                    "max_retries": None,
                    "state_columns": None,
                    "independent_scoring": False,
                    "verbose": False,
                    "headers": None,
                    "extra_env_kwargs": None,
                    "api_client_type": None,
                    "api_base_url": None,
                    "api_key_var": None,
                    "eval_name": None,
                }
            ]

        parsed_custom_secrets = _parse_string_map_option(custom_secrets, "--custom-secrets")

        effective_targets: list[dict[str, Any]] = []
        for target_config in hosted_target_configs:
            try:
                default_num_examples = int(
                    target_config.get("num_examples", HOSTED_RUN_DEFAULT_NUM_EXAMPLES)
                )
                default_rollouts_per_example = int(
                    target_config.get(
                        "rollouts_per_example",
                        HOSTED_RUN_DEFAULT_ROLLOUTS_PER_EXAMPLE,
                    )
                )
                num_examples = (
                    parsed_args.num_examples
                    if "num_examples" in cli_overrides
                    else default_num_examples
                )
                rollouts_per_example = (
                    parsed_args.rollouts_per_example
                    if "rollouts_per_example" in cli_overrides
                    else default_rollouts_per_example
                )
            except ValueError as exc:
                console.print(
                    "[red]Error:[/red] --num-examples and --rollouts-per-example must be integers"
                )
                raise typer.Exit(1) from exc

            if num_examples < -1 or rollouts_per_example < 1:
                console.print(
                    "[red]Error:[/red] --num-examples must be >= -1 and "
                    "--rollouts-per-example must be >= 1"
                )
                raise typer.Exit(1)

            explicit_sampling_args = "sampling_args" in cli_overrides
            base_sampling_args_raw = (
                parsed_args.sampling_args
                if explicit_sampling_args
                else target_config.get("sampling_args")
            )
            if base_sampling_args_raw is None:
                base_sampling_args = None
            elif isinstance(base_sampling_args_raw, dict):
                base_sampling_args = base_sampling_args_raw
            else:
                console.print("[red]Error:[/red] `sampling_args` must be a JSON object")
                raise typer.Exit(1)
            effective_sampling_args = (
                merge_sampling_args(
                    base_sampling_args,
                    max_tokens=(parsed_args.max_tokens if "max_tokens" in cli_overrides else None),
                    temperature=(
                        parsed_args.temperature if "temperature" in cli_overrides else None
                    ),
                    prefer_existing_keys=explicit_sampling_args,
                )
                or None
            )

            effective_targets.append(
                {
                    "env_id": target_config["env_id"],
                    "env_dir_path": (
                        parsed_args.env_dir_path
                        if "env_dir_path" in cli_overrides
                        else target_config.get("env_dir_path")
                    ),
                    "model": (
                        parsed_args.model if "model" in cli_overrides else target_config["model"]
                    ),
                    "num_examples": num_examples,
                    "rollouts_per_example": rollouts_per_example,
                    "env_args": (
                        parsed_args.env_args
                        if "env_args" in cli_overrides
                        else target_config.get("env_args")
                    ),
                    "timeout_minutes": (
                        timeout_minutes
                        if timeout_minutes is not None
                        else target_config.get("timeout_minutes")
                    ),
                    "allow_sandbox_access": (
                        allow_sandbox_access
                        if allow_sandbox_access
                        else target_config.get("allow_sandbox_access", True)
                    ),
                    "allow_instances_access": (
                        allow_instances_access
                        if allow_instances_access
                        else target_config.get("allow_instances_access", False)
                    ),
                    "allow_tunnel_access": (
                        allow_tunnel_access
                        if allow_tunnel_access
                        else target_config.get("allow_tunnel_access", True)
                    ),
                    "custom_secrets": parsed_custom_secrets,
                    "sampling_args": effective_sampling_args,
                    "max_concurrent": (
                        parsed_args.max_concurrent
                        if "max_concurrent" in cli_overrides
                        else target_config.get("max_concurrent")
                    ),
                    "max_retries": (
                        parsed_args.max_retries
                        if "max_retries" in cli_overrides
                        else target_config.get("max_retries")
                    ),
                    "state_columns": (
                        parsed_args.state_columns
                        if "state_columns" in cli_overrides
                        else target_config.get("state_columns")
                    ),
                    "independent_scoring": (
                        parsed_args.independent_scoring
                        if "independent_scoring" in cli_overrides
                        else target_config.get("independent_scoring", False)
                    ),
                    "verbose": (
                        parsed_args.verbose
                        if "verbose" in cli_overrides
                        else target_config.get("verbose", False)
                    ),
                    "headers": (
                        cli_headers if "header" in cli_overrides else target_config.get("headers")
                    ),
                    "extra_env_kwargs": (
                        parsed_args.extra_env_kwargs
                        if "extra_env_kwargs" in cli_overrides
                        else target_config.get("extra_env_kwargs")
                    ),
                    "api_client_type": (
                        parsed_args.api_client_type
                        if "api_client_type" in cli_overrides
                        else target_config.get("api_client_type")
                    ),
                    "api_base_url": (
                        parsed_args.api_base_url
                        if "api_base_url" in cli_overrides
                        else target_config.get("api_base_url")
                    ),
                    "api_key_var": (
                        parsed_args.api_key_var
                        if "api_key_var" in cli_overrides
                        else target_config.get("api_key_var")
                    ),
                    "eval_name": eval_name or target_config.get("eval_name"),
                }
            )

        if follow and len(effective_targets) > 1:
            console.print(
                "[red]Error:[/red] `--follow` is only supported for a single hosted evaluation"
            )
            raise typer.Exit(1)

        grouped_targets: dict[tuple[Any, ...], dict[str, Any]] = {}
        target_order: list[tuple[Any, ...]] = []
        for target in effective_targets:
            group_key = (
                target["model"],
                target["num_examples"],
                target["rollouts_per_example"],
                _freeze_json_value(target.get("env_args")),
                target.get("timeout_minutes"),
                target.get("allow_sandbox_access", True),
                target.get("allow_instances_access", False),
                target.get("allow_tunnel_access", True),
                _freeze_json_value(target.get("sampling_args")),
                target.get("max_concurrent"),
                target.get("max_retries"),
                _freeze_json_value(target.get("state_columns")),
                target.get("independent_scoring", False),
                target.get("verbose", False),
                _freeze_json_value(target.get("headers")),
                _freeze_json_value(target.get("extra_env_kwargs")),
                target.get("api_client_type"),
                target.get("api_base_url"),
                target.get("api_key_var"),
                target.get("eval_name"),
            )
            if group_key not in grouped_targets:
                grouped_targets[group_key] = {
                    "target": target,
                    "targets": [],
                    "platform_slugs": [],
                    "environment_ids": [],
                    "tasksets": [],
                }
                target_order.append(group_key)
            grouped_targets[group_key]["targets"].append(target)

        try:
            for group_key in target_order:
                group = grouped_targets[group_key]
                for grouped_target in group["targets"]:
                    platform_slug, environment_id = _resolve_hosted_environment(
                        grouped_target["env_id"],
                        env_dir_path=grouped_target["env_dir_path"],
                        env_path=env_path,
                    )
                    if environment_id is None:
                        group["tasksets"].append(platform_slug)
                        continue
                    group["platform_slugs"].append(platform_slug)
                    group["environment_ids"].append(environment_id)
        except APIError as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(1) from exc

        # One request takes several environments, or a single taskset.
        requests: list[tuple[dict[str, Any], list[str], list[str], Optional[str]]] = []
        for group_key in target_order:
            group = grouped_targets[group_key]
            if group["environment_ids"]:
                requests.append(
                    (group["target"], group["platform_slugs"], group["environment_ids"], None)
                )
            requests.extend(
                (group["target"], [taskset], [], taskset) for taskset in group["tasksets"]
            )

        all_platform_slugs: list[str] = []
        all_evaluation_ids: list[str] = []
        try:
            for target, platform_slugs, environment_ids, taskset in requests:
                hosted_config = HostedEvalConfig(
                    environment_id=environment_ids[0] if environment_ids else None,
                    inference_model=target["model"],
                    num_examples=target["num_examples"],
                    rollouts_per_example=target["rollouts_per_example"],
                    env_args=target.get("env_args"),
                    name=target.get("eval_name"),
                    timeout_minutes=target.get("timeout_minutes"),
                    allow_sandbox_access=target.get("allow_sandbox_access", True),
                    allow_instances_access=target.get("allow_instances_access", False),
                    allow_tunnel_access=target.get("allow_tunnel_access", True),
                    custom_secrets=target.get("custom_secrets"),
                    sampling_args=target.get("sampling_args"),
                    max_concurrent=target.get("max_concurrent"),
                    max_retries=target.get("max_retries"),
                    state_columns=target.get("state_columns"),
                    independent_scoring=target.get("independent_scoring", False),
                    verbose=target.get("verbose", False),
                    headers=target.get("headers"),
                    extra_env_kwargs=target.get("extra_env_kwargs"),
                    api_client_type=target.get("api_client_type"),
                    api_base_url=target.get("api_base_url"),
                    api_key_var=target.get("api_key_var"),
                    taskset=taskset,
                )
                result = _create_hosted_evaluations(
                    hosted_config,
                    environment_ids=environment_ids,
                )
                all_platform_slugs.extend(platform_slugs)
                all_evaluation_ids.extend(result.get("evaluation_ids") or [result["evaluation_id"]])
        except APIError as exc:
            console.print(f"[red]Hosted evaluation failed:[/red] {exc}")
            # Only a 4xx says that nothing started. A timeout, a lost connection or a
            # server error can come after the platform started it.
            if not 400 <= (getattr(exc, "status_code", None) or 0) < 500:
                console.print(
                    "[yellow]It may have started anyway. Check `prime eval list` before you "
                    "run it again.[/yellow]"
                )
            if all_evaluation_ids:
                console.print("[yellow]These had already started, and are still running:[/yellow]")
                console.print(f"[cyan]Environments:[/cyan] {', '.join(all_platform_slugs)}")
                console.print(f"[cyan]Evaluation IDs:[/cyan] {', '.join(all_evaluation_ids)}")
                console.print(
                    "[yellow]Before you run the config again, stop them with "
                    "`prime eval stop EVAL_ID` or take them out of it. "
                    "Otherwise they will start twice.[/yellow]"
                )
            raise typer.Exit(1) from exc

        subject_label = "Taskset" if requests[0][3] else "Environment"
        if follow:
            console.print("[green]✓ Hosted evaluation started[/green]")
            console.print(f"[cyan]{subject_label}:[/cyan] {all_platform_slugs[0]}")
            console.print(f"[cyan]Evaluation ID:[/cyan] {all_evaluation_ids[0]}")
            console.print()
            _display_logs(
                all_evaluation_ids[0],
                tail=HOSTED_LOGS_DEFAULT_TAIL_LINES,
                follow=True,
                poll_interval=poll_interval,
            )
            return

        console.print("[green]✓ Hosted evaluation started[/green]")
        if len(all_platform_slugs) == 1:
            console.print(f"[cyan]{subject_label}:[/cyan] {all_platform_slugs[0]}")
            console.print(f"[cyan]Evaluation ID:[/cyan] {all_evaluation_ids[0]}")
            console.print(
                f"[green]View results:[/green] {get_eval_viewer_url(all_evaluation_ids[0])}"
            )
            console.print("[dim]View logs:[/dim] prime eval logs " + all_evaluation_ids[0] + " -f")
            return

        console.print(f"[cyan]Environments:[/cyan] {', '.join(all_platform_slugs)}")
        console.print(f"[cyan]Evaluation IDs:[/cyan] {', '.join(all_evaluation_ids)}")
        console.print("[dim]View logs:[/dim] prime eval logs <evaluation-id> -f")
        return

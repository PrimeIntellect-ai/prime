"""Shared utilities for CLI commands."""

# Re-export the most commonly used functions
from .config import BaseConfig, load_toml
from .context import require_persistent_context
from .display import (
    api_detail,
    build_table,
    get_eval_viewer_url,
    get_traces_viewer_url,
    output_data_as_json,
    status_color,
    validate_output_format,
)
from .formatters import (
    format_ip_display,
    format_price,
    format_resources,
    obfuscate_env_vars,
    obfuscate_secrets,
    strip_ansi,
)
from .json_help import json_help, json_output_help
from .params import optional_team_params
from .plain import DefaultCommandGroup, PlainAwareTyperGroup, PlainTyper, get_console, is_plain_mode
from .prompt import (
    any_provided,
    confirm_or_skip,
    parse_selection,
    prompt_for_value,
    prompt_validated,
    require_selection,
    select_item_interactive,
    select_many_interactive,
    validate_env_var_name,
)
from .time_utils import human_age, iso_timestamp, sort_by_created

__all__ = [
    "api_detail",
    "output_data_as_json",
    "validate_output_format",
    "build_table",
    "status_color",
    "get_eval_viewer_url",
    "get_traces_viewer_url",
    "human_age",
    "iso_timestamp",
    "sort_by_created",
    "obfuscate_env_vars",
    "obfuscate_secrets",
    "format_ip_display",
    "format_price",
    "format_resources",
    "strip_ansi",
    "json_help",
    "json_output_help",
    "any_provided",
    "confirm_or_skip",
    "parse_selection",
    "prompt_for_value",
    "prompt_validated",
    "select_item_interactive",
    "select_many_interactive",
    "require_selection",
    "validate_env_var_name",
    "load_toml",
    "BaseConfig",
    "optional_team_params",
    "require_persistent_context",
    "DefaultCommandGroup",
    "PlainAwareTyperGroup",
    "PlainTyper",
    "get_console",
    "is_plain_mode",
]

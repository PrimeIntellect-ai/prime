import os
import re
from typing import Optional

import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from prime_cli.core import Config, dpop

from ..client import APIClient, APIError
from ..utils import PlainTyper, get_console, kube_token_cache, require_persistent_context
from .teams import fetch_teams

app = PlainTyper(help="Configure the CLI", no_args_is_help=True)
console = get_console()

# Team ID validation pattern: CUID (v1)
TEAM_ID_PATTERN = re.compile(r"^c[a-z0-9]{24}$")


def validate_team_id(team_id: str) -> bool:
    """Validate team ID format.

    Args:
        team_id: The team ID to validate

    Returns:
        True if valid, False otherwise
    """
    if not team_id:  # Empty string is valid (means personal account)
        return True
    return bool(TEAM_ID_PATTERN.match(team_id))


@app.command()
def view() -> None:
    """View current configuration"""
    config = Config()
    settings = config.view()

    table = Table(title="Prime CLI Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    def _env_set(*names: str) -> bool:
        return any((val := os.getenv(n)) and val.strip() for n in names)

    # Show current environment
    table.add_row("Current Environment", settings["current_environment"])

    api_key = settings["api_key"]
    if api_key:
        masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "***"
        if _env_set("PRIME_API_KEY"):
            masked_key += " (from env var)"
    else:
        masked_key = "Not set"
    table.add_row("API Key", masked_key)

    # Show Team
    team_id = settings["team_id"]
    team_from_env = _env_set("PRIME_TEAM_ID")
    if team_id:
        if team_from_env:
            team_label = f"{team_id} (from env var)"
        else:
            team_name = settings.get("team_name")
            team_label = f"{team_name} ({team_id})" if team_name else team_id
    else:
        team_label = "Personal Account"
    table.add_row("Team", Text(team_label))

    # Show User
    user_id = settings.get("user_id")
    if user_id:
        if _env_set("PRIME_USER_ID"):
            user_label = f"{user_id} (from env var)"
        else:
            user_name = settings.get("user_name")
            user_label = f"{user_name} ({user_id})" if user_name else user_id
    else:
        user_label = "Not set"
    table.add_row("User", Text(user_label))

    # Show base URL
    base_label = settings["base_url"]
    if _env_set("PRIME_API_BASE_URL", "PRIME_BASE_URL"):
        base_label += " (from env var)"
    table.add_row("Base URL", base_label)

    # Show frontend URL
    front_label = settings["frontend_url"]
    if _env_set("PRIME_FRONTEND_URL"):
        front_label += " (from env var)"
    table.add_row("Frontend URL", front_label)

    # Show inference URL
    inf_label = settings["inference_url"]
    if _env_set("PRIME_INFERENCE_URL"):
        inf_label += " (from env var)"
    table.add_row("Inference URL", inf_label)

    # Show traces URL (effective value: falls back to the traces service default)
    traces_label = settings["traces_url"]
    if _env_set("PRIME_TRACES_URL"):
        traces_label += " (from env var)"
    table.add_row("Traces URL", Text(traces_label))

    # Show SSH key path
    ssh_label = settings["ssh_key_path"]
    if _env_set("PRIME_SSH_KEY_PATH"):
        ssh_label += " (from env var)"
    table.add_row("SSH Key Path", ssh_label)

    # Show whether runs opt out of Prime Traces (samples go to the legacy tables)
    opt_out_label = str(settings.get("traces_opt_out", False))
    if _env_set("PRIME_TRACES_OPT_OUT"):
        opt_out_label = f"{os.environ['PRIME_TRACES_OPT_OUT']} (from env var)"
    table.add_row("Traces Opt Out", opt_out_label)

    console.print(table)


def _print_bound_key_help() -> None:
    console.print(
        "[yellow]This key is bound to another device. If it is bound to a"
        f" public key pasted in the dashboard, run this again with"
        f" {dpop.DPOP_KEY_ENV_VAR} set to its private key, from"
        " 'prime auth keygen'.[/yellow]"
    )


@app.command()
def set_api_key(
    api_key: Optional[str] = typer.Argument(
        None,
        help="Your Prime Intellect API key. If not provided, you'll be prompted securely.",
    ),
) -> None:
    """Set your API key (prompts securely if not provided)"""
    require_persistent_context()

    if api_key is None:
        # Interactive mode with secure prompt
        api_key = typer.prompt(
            "Enter your Prime Intellect API key (or press Enter to clear)",
            hide_input=True,
            confirmation_prompt=False,
            default="",
        )

    if not api_key:
        config = Config()
        config.set_api_key("")
        console.print("[green]API key cleared successfully![/green]")
        return

    try:
        env_key = dpop.env_device_key()
    except ValueError as e:
        console.print(f"[red]Error: Invalid {dpop.DPOP_KEY_ENV_VAR}: {e}[/red]")
        raise typer.Exit(code=1)

    masked_key = f"{api_key[:6]}***{api_key[-4:]}" if len(api_key) > 10 else "***"
    whoami_resp = None
    key_to_store = None

    # Probe /user/whoami before saving: unbound keys stay on Bearer even when
    # PRIME_DPOP_KEY is in the environment, and rejected bindings never
    # overwrite an existing device key or config.
    try:
        with dpop.override_device_key(api_key, None):
            whoami_resp = APIClient(api_key=api_key).get("/user/whoami")
    except APIError as e:
        if "binds to the first device" in str(e):
            first_use_key = env_key or dpop.generate_key()
            try:
                with dpop.override_device_key(api_key, first_use_key):
                    whoami_resp = APIClient(api_key=api_key).get("/user/whoami")
            except Exception as retry_err:
                console.print(
                    f"[red]Error: Failed to bind API key to this device: {retry_err}[/red]"
                )
                raise typer.Exit(code=1)
            key_to_store = first_use_key
        elif "bound to a device" in str(e) or "different device key" in str(e):
            try:
                candidate_key = env_key or dpop.load_device_key(api_key)
            except ValueError as key_err:
                console.print(f"[red]Error: Invalid device key: {key_err}[/red]")
                raise typer.Exit(code=1)
            if candidate_key is None:
                _print_bound_key_help()
                raise typer.Exit(code=1)
            try:
                with dpop.override_device_key(api_key, candidate_key):
                    whoami_resp = APIClient(api_key=api_key).get("/user/whoami")
            except APIError as retry_err:
                if "bound to a device" in str(retry_err) or "different device key" in str(
                    retry_err
                ):
                    _print_bound_key_help()
                    raise typer.Exit(code=1)
                console.print(f"[red]Error: {retry_err}[/red]")
                raise typer.Exit(code=1)
            except Exception as retry_err:
                console.print(f"[red]Error: {retry_err}[/red]")
                raise typer.Exit(code=1)
            if env_key is not None:
                key_to_store = env_key
    except Exception:
        pass

    if key_to_store is not None:
        dpop.store_device_key(api_key, key_to_store)

    config = Config()
    config.set_api_key(api_key)

    data = whoami_resp.get("data") if isinstance(whoami_resp, dict) else None
    if isinstance(data, dict):
        user_id = data.get("id")
        if user_id:
            config.set_user_id(user_id, user_name=data.get("name"))
            config.update_current_environment_file()

    console.print(f"[green]API key {masked_key} configured successfully![/green]")
    console.print("[blue]You can verify your API key with 'prime config view'[/blue]")
    console.print(
        "\n[yellow]Tip: Get your API key at https://app.primeintellect.ai/dashboard/tokens[/yellow]"
    )


@app.command()
def set_team_id(
    team_id: str = typer.Argument(
        ...,
        help="Your Prime Intellect team ID.",
    ),
) -> None:
    """Set your team ID."""
    require_persistent_context()
    config = Config()

    # Validate team ID format
    if not validate_team_id(team_id):
        console.print(
            "[red]Error: Invalid team ID format. "
            "Team ID must be a CUID v1 (start with 'c' followed by 24 lowercase "
            "alphanumeric characters).[/red]"
        )
        raise typer.Exit(code=1)

    team_name = None
    team_role = None
    if team_id:
        try:
            client = APIClient()
            teams = fetch_teams(client)
            for team in teams:
                if team.get("teamId") == team_id:
                    team_name = team.get("name")
                    team_role = team.get("role")
                    break
        except (APIError, Exception):
            pass

    config.set_team(team_id, team_name=team_name, team_role=team_role)
    if team_id:
        if team_name:
            console.print(f"[green]Team '{team_name}' ({team_id}) configured successfully![/green]")
        else:
            console.print(f"[green]Team ID '{team_id}' configured successfully![/green]")
    else:
        console.print("[green]Team ID cleared. Using personal account.[/green]")


@app.command()
def remove_team_id() -> None:
    """Remove team ID to use personal account"""
    require_persistent_context()
    config = Config()
    config.set_team(None)
    console.print("[green]Team ID removed. Using personal account.[/green]")


@app.command()
def set_base_url(
    url: Optional[str] = typer.Argument(
        None,
        help="Base URL for the Prime Intellect API. If not provided, you'll be prompted.",
    ),
) -> None:
    """Set the API base URL (prompts if not provided)"""
    require_persistent_context()

    if not url:
        config = Config()
        url = typer.prompt(
            "Enter the base URL for the Prime Intellect API",
            default=config.base_url,
        )
        if not url:
            console.print("[red]Base URL is required[/red]")
            return

    config = Config()
    config.set_base_url(url)
    console.print(f"[green]Base URL set to: {url}[/green]")


@app.command()
def set_frontend_url(
    url: Optional[str] = typer.Argument(
        None,
        help="Frontend URL for the Prime Intellect web app. If not provided, you'll be prompted.",
    ),
) -> None:
    """Set the frontend URL (prompts if not provided)"""
    require_persistent_context()

    if not url:
        config = Config()
        url = typer.prompt(
            "Enter the frontend URL for the Prime Intellect web app",
            default=config.frontend_url,
        )
        if not url:
            console.print("[red]Frontend URL is required[/red]")
            return

    config = Config()
    config.set_frontend_url(url)
    console.print(f"[green]Frontend URL set to: {url}[/green]")


@app.command()
def set_inference_url(
    url: Optional[str] = typer.Argument(
        None,
        help="Inference URL for Prime Inference API. If not provided, you'll be prompted.",
    ),
) -> None:
    """Set the inference URL (prompts if not provided)"""
    require_persistent_context()

    if not url:
        config = Config()
        url = typer.prompt(
            "Enter the inference URL for Prime Inference API",
            default=config.inference_url,
        )
        if not url:
            console.print("[red]Inference URL is required[/red]")
            return

    config = Config()
    config.set_inference_url(url)
    console.print(f"[green]Inference URL set to: {url}[/green]")


@app.command()
def set_traces_url(
    url: Optional[str] = typer.Argument(
        None,
        help=(
            "URL of the Prime Traces service. Pass '' or - to clear the override "
            "and follow the base URL. If not provided, you'll be prompted."
        ),
    ),
) -> None:
    """Set the Prime Traces service URL (prompts if not provided)"""
    require_persistent_context()

    if url is None:
        config = Config()
        url = typer.prompt(
            "Enter the URL of the Prime Traces service ('-' follows the base URL)",
            default=config._configured_traces_url() or "",
        )

    if url == "-":
        url = ""

    config = Config()
    try:
        config.set_traces_url_for_active_environment(url)
    except ValueError as e:
        console.print(f"[red]Error: {escape(str(e))}[/red]")
        raise typer.Exit(1)
    if url:
        console.print(f"[green]Traces URL set to: {escape(url)}[/green]")
    else:
        console.print("[green]Traces URL override cleared; following the base URL[/green]")


# Helper functions (not commands)
def _set_environment(
    env: str,
) -> None:
    """Set URLs for a specific environment"""
    require_persistent_context()
    config = Config()

    # Try to load the environment (handles both built-in and custom)
    try:
        if config.load_environment(env):
            console.print(f"[green]Switched to environment '{env}'![/green]")
        else:
            console.print(f"[red]Unknown environment: {env}[/red]")
            console.print("[yellow]Available environments:[/yellow]")
            for env_name in config.list_environments():
                console.print(f"  - {env_name}")
            raise typer.Exit(1)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    console.print("[blue]Run 'prime config view' to see the current configuration[/blue]")


def _save_environment(
    name: str,
) -> None:
    """Save current configuration as a named environment (including API key)"""
    require_persistent_context()
    try:
        config = Config()
        config.save_environment(name)
        console.print(f"[green]Saved current configuration as environment '{name}'![/green]")
        console.print("[yellow]Note: This includes your API key and team ID[/yellow]")
        console.print(f"[blue]Use 'prime config use {name}' to load it later[/blue]")
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


def _list_environments() -> None:
    """List all available environments"""
    config = Config()
    environments = config.list_environments()

    table = Table(title="Available Environments")
    table.add_column("Environment", style="cyan")
    table.add_column("Type", style="green")

    for env in environments:
        env_type = "Built-in" if env == "production" else "Custom"
        table.add_row(env, env_type)

    console.print(table)


def _delete_environment(
    name: str,
) -> None:
    """Delete a named saved environment."""
    require_persistent_context()
    try:
        config = Config()
        config.delete_environment(name)
        console.print(f"[green]Deleted environment '{name}'![/green]")
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command(no_args_is_help=True)
def set_traces_opt_out(
    enabled: str = typer.Argument(
        ...,
        help="Opt out of Prime Traces (run samples go to the legacy tables): true or false",
    ),
) -> None:
    """Opt runs out of Prime Traces; their samples upload to the legacy tables instead"""
    require_persistent_context()
    value = enabled.lower()
    if value not in ("true", "false"):
        console.print("[red]Error: Value must be 'true' or 'false'[/red]")
        raise typer.Exit(1)

    config = Config()
    config.set_traces_opt_out(value == "true")
    console.print(f"[green]Traces opt-out set to: {value}[/green]")


@app.command(no_args_is_help=True)
def set_ssh_key_path(
    path: str = typer.Argument(
        ...,
        help="Path to your SSH private key file",
    ),
) -> None:
    """Set the SSH private key path"""
    require_persistent_context()
    config = Config()
    config.set_ssh_key_path(path)
    console.print("[green]SSH key path configured successfully![/green]")


@app.command()
def reset(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """Reset configuration to defaults"""
    require_persistent_context()
    if yes or typer.confirm("Are you sure you want to reset all settings?"):
        config = Config()
        config.set_api_key("")
        config.set_team(None)
        config.set_user_id(None)
        config.set_base_url(Config.DEFAULT_BASE_URL)
        config.set_frontend_url(Config.DEFAULT_FRONTEND_URL)
        config.set_inference_url(Config.DEFAULT_INFERENCE_URL)
        config.set_traces_url("")
        config.set_ssh_key_path(Config.DEFAULT_SSH_KEY_PATH)
        config.set_traces_opt_out(False)
        config.set_current_environment("production")
        try:
            kube_token_cache.clear_all()
        except OSError as e:
            console.print(f"[yellow]Could not clear cached Kubernetes credentials: {e}[/yellow]")
        console.print("[green]Configuration reset to defaults![/green]")


# Environment commands
@app.command(name="use", no_args_is_help=True)
def use_environment(
    env: str = typer.Argument(
        ..., help="Environment name: 'production' or a custom saved environment"
    ),
) -> None:
    """Switch to a different environment"""
    _set_environment(env)


@app.command(name="save", no_args_is_help=True)
def save_env(name: str = typer.Argument(..., help="Name for the environment")) -> None:
    """Save current config as environment (including API key)"""
    _save_environment(name)


@app.command(name="delete", no_args_is_help=True)
def delete_env(name: str = typer.Argument(..., help="Name of the saved environment")) -> None:
    """Delete a saved environment"""
    _delete_environment(name)


@app.command(name="envs")
def list_envs() -> None:
    """List available environments"""
    _list_environments()

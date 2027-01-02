import sys
from typing import Optional

import typer

from . import __version__
from .commands.auth import app as auth_app
from .commands.billing import app as billing_app
from .commands.config import app as config_app
from .commands.env import app as env_app
from .commands.evals import app as evals_app
from .commands.factory import app as factory_app
from .commands.feedback import app as feedback_app
from .commands.fork import FORK_JSON_HELP, deprecated_fork
from .commands.images import app as images_app
from .commands.inference import app as inference_app
from .commands.lab import app as lab_app
from .commands.login import app as login_app
from .commands.logout import app as logout_app
from .commands.pipelines import app as pipelines_app
from .commands.pods import app as pods_app
from .commands.rl import app as train_app
from .commands.sandbox import app as sandbox_app
from .commands.secrets import app as secret_app
from .commands.switch import app as switch_app
from .commands.tasks import app as tasks_app
from .commands.tasksets import app as tasksets_app
from .commands.teams import app as teams_app
from .commands.traces import app as traces_app
from .commands.tunnel import app as tunnel_app
from .commands.upgrade import app as upgrade_app
from .commands.volumes import app as volumes_app
from .commands.wallet import app as wallet_app
from .commands.whoami import app as whoami_app
from .core import Config
from .utils import PlainTyper, get_console
from .utils.version_check import check_for_update

app = PlainTyper(
    name="prime",
    help=f"Prime Intellect CLI (v{__version__})",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

# Inference commands
app.add_typer(inference_app, name="inference", rich_help_panel="Inference")

# Data Factory commands
app.add_typer(traces_app, name="traces", rich_help_panel="Data Factory")
# Hidden while pipelines are behind their flag on the platform.
app.add_typer(pipelines_app, name="pipelines", rich_help_panel="Data Factory", hidden=True)
# Hidden until stored tasksets can be used in hosted evals and training.
app.add_typer(tasks_app, name="tasks", rich_help_panel="Data Factory", hidden=True)
app.add_typer(tasksets_app, name="tasksets", rich_help_panel="Data Factory", hidden=True)
app.add_typer(env_app, name="env", rich_help_panel="Data Factory")
app.command(
    "fork",
    help="Deprecated alias for `prime env fork`.",
    rich_help_panel="Data Factory",
    hidden=True,
    epilog=FORK_JSON_HELP,
)(deprecated_fork)

# Model Factory commands
app.add_typer(lab_app, name="lab", hidden=True, deprecated=True)
app.add_typer(evals_app, name="eval", rich_help_panel="Model Factory")
app.add_typer(train_app, name="train", rich_help_panel="Model Factory")
app.add_typer(factory_app, name="factory", rich_help_panel="Model Factory")
app.add_typer(volumes_app, name="volumes", rich_help_panel="Model Factory")
app.add_typer(
    train_app,
    name="rl",
    help="Deprecated alias for `prime train`.",
    hidden=True,
    rich_help_panel="Model Factory",
)

# Compute commands
app.add_typer(sandbox_app, name="sandbox", rich_help_panel="Compute")
app.add_typer(images_app, name="images", rich_help_panel="Compute")
app.add_typer(pods_app, name="pods", rich_help_panel="Compute")
app.add_typer(tunnel_app, name="tunnel", rich_help_panel="Compute")

# Account commands
app.add_typer(login_app, name="login", rich_help_panel="Account")
app.add_typer(logout_app, name="logout", rich_help_panel="Account")
app.add_typer(whoami_app, name="whoami", rich_help_panel="Account")
app.add_typer(switch_app, name="switch", rich_help_panel="Account")
app.add_typer(config_app, name="config", rich_help_panel="Account")
# Credential-plugin entry point: invoked by kubectl, not usually by hand.
app.add_typer(auth_app, name="auth", rich_help_panel="Account")
app.add_typer(teams_app, name="teams", rich_help_panel="Account")
app.add_typer(secret_app, name="secret", rich_help_panel="Account")
app.add_typer(wallet_app, name="wallet", rich_help_panel="Account")
app.add_typer(billing_app, name="billing", rich_help_panel="Account")
app.add_typer(upgrade_app, name="upgrade", rich_help_panel="Account")
app.add_typer(upgrade_app, name="update", rich_help_panel="Account", hidden=True)
app.add_typer(feedback_app, name="feedback", rich_help_panel="Account")


@app.callback(invoke_without_command=True)
def callback(
    ctx: typer.Context,
    version_flag: bool = typer.Option(False, "--version", "-v", help="Show version and exit"),
    context: Optional[str] = typer.Option(
        None,
        "--context",
        "-c",
        help="Use a specific config context/environment for this command",
    ),
) -> None:
    """Prime Intellect CLI"""
    if version_flag:
        typer.echo(f"Prime CLI version: {__version__}")
        raise typer.Exit()

    if context:
        import os

        # Ignore any inherited PRIME_CONTEXT while validating the explicit
        # selector, then fully load it before any command can construct a
        # client. A filename alone is not proof that a context is usable.
        config = Config(use_context=False)
        try:
            context_loaded = config.load_environment(context, persist=False)
        except (ValueError, TypeError, AttributeError) as e:
            typer.echo(f"Error: Failed to load context '{context}': {e}", err=True)
            raise typer.Exit(1)

        if not context_loaded:
            typer.echo(f"Error: Unknown context '{context}'", err=True)
            typer.echo("Available contexts:", err=True)
            for env_name in config.list_environments():
                typer.echo(f"  - {env_name}", err=True)
            raise typer.Exit(1)

        # Set the environment variable so Config instances in subcommands and
        # SDK packages pick it up. Restore it when Click closes the context so
        # embedded/CliRunner invocations in the same process do not leak state.
        previous_context = os.environ.get("PRIME_CONTEXT")
        os.environ["PRIME_CONTEXT"] = context

        def restore_context() -> None:
            if previous_context is None:
                os.environ.pop("PRIME_CONTEXT", None)
            else:
                os.environ["PRIME_CONTEXT"] = previous_context

        ctx.call_on_close(restore_context)

    # Check for updates (only when a subcommand is being executed)
    if ctx.invoked_subcommand is not None:
        update_available, latest = check_for_update()
        if update_available and latest:
            console = get_console(stderr=True, force_terminal=sys.stderr.isatty())
            console.print(
                f"[yellow]A new version of prime is available: {latest} "
                f"(installed: {__version__})[/yellow]"
            )
            console.print("[dim]Run: prime upgrade[/dim]")
            console.print("[dim]Set PRIME_DISABLE_VERSION_CHECK=1 to disable this check[/dim]\n")


def run() -> None:
    """Entry point for the CLI"""
    try:
        app()
    except typer.Abort:
        typer.echo("\nOperation cancelled")
        raise typer.Exit(0)


if __name__ == "__main__":
    run()

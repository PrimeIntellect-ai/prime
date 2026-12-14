import re
from typing import Any, Callable, Dict, List, Optional

import typer
from rich.markup import escape

from .plain import get_console

console = get_console()

_ENV_VAR_NAME_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")


def validate_env_var_name(name: str, item_type: str = "secret") -> bool:
    if _ENV_VAR_NAME_PATTERN.match(name):
        return True

    console.print(f"[red]Invalid {item_type} name: '{name}'[/red]")
    console.print(
        f"[dim]{item_type.capitalize()} names must be uppercase letters, digits, "
        "and underscores, starting with a letter (e.g., MY_SECRET, API_KEY_2).[/dim]"
    )
    return False


def confirm_or_skip(message: str, yes_flag: bool, default: bool = False, err: bool = False) -> bool:
    """Show confirmation prompt or skip if --yes flag is provided.

    ``err=True`` writes the prompt to stderr so JSON stdout stays pure data.
    """
    if yes_flag:
        return True
    return bool(typer.confirm(message, default=default, err=err))


def any_provided(*values: Any) -> bool:
    return any(v is not None for v in values)


def _default_display_fn(item: Dict[str, Any]) -> str:
    """Default display function for interactive selection."""
    name = item.get("name", "")
    desc = item.get("description") or ""
    return f"{name} - {desc}" if desc else name


def require_selection(
    items: List[Dict[str, Any]],
    action: str,
    empty_message: str,
    item_type: str = "item",
    display_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    page_size: Optional[int] = None,
) -> Dict[str, Any]:
    if not items:
        console.print(f"[yellow]{empty_message}[/yellow]")
        raise typer.Exit()

    selected = select_item_interactive(
        items, action, item_type=item_type, display_fn=display_fn, page_size=page_size
    )
    if not selected:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()

    return selected


def select_item_interactive(
    items: List[Dict[str, Any]],
    action: str = "select",
    item_type: str = "item",
    display_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    page_size: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Display items and let user select one interactively.

    Args:
        items: List of items to select from
        action: Action verb for the prompt (e.g., "delete", "update")
        item_type: Type of item being selected (e.g., "secret", "variable")
        display_fn: Function to format each item for display.
                   Defaults to showing 'name' and 'description' fields.
        page_size: When set and there are more items than this, show them
                   page_size at a time with [n]ext / [p]rev navigation.

    Returns:
        Selected item or None if cancelled
    """
    if not items:
        return None

    formatter = display_fn or _default_display_fn

    if page_size is not None and len(items) > page_size:
        return _select_item_paged(items, action, item_type, formatter, page_size)

    console.print(f"\n[bold]Select a {item_type} to {action}:[/bold]\n")
    for i, item in enumerate(items, 1):
        console.print(f"  {i}. {formatter(item)}")
    console.print()

    while True:
        try:
            selection_str = typer.prompt("Select (empty to cancel)", default="")
            if not selection_str:
                return None
            selection = int(selection_str)
            if 1 <= selection <= len(items):
                return items[selection - 1]
            console.print(f"[red]Please enter a number between 1 and {len(items)}[/red]")
        except ValueError:
            console.print("[red]Please enter a valid number[/red]")
        except KeyboardInterrupt:
            return None


def _select_item_paged(
    items: List[Dict[str, Any]],
    action: str,
    item_type: str,
    formatter: Callable[[Dict[str, Any]], str],
    page_size: int,
) -> Optional[Dict[str, Any]]:
    """Paged variant of the interactive selector with next/prev navigation.

    Selection numbers are global (1..len(items)) — the number printed next to an
    item is what you type, on any page.
    """
    total = len(items)
    total_pages = (total + page_size - 1) // page_size
    page = 0

    while True:
        start = page * page_size
        end = min(start + page_size, total)

        console.print(
            f"\n[bold]Select a {item_type} to {action} (page {page + 1}/{total_pages}):[/bold]\n"
        )
        for i in range(start, end):
            console.print(f"  {i + 1}. {formatter(items[i])}")

        nav = []
        if page + 1 < total_pages:
            nav.append("[n] next page")
        if page > 0:
            nav.append("[p] prev page")
        console.print(f"\n[dim]{escape('  '.join(nav))}[/dim]\n")

        try:
            choice = typer.prompt("Select (empty to cancel)", default="").strip()
        except KeyboardInterrupt:
            return None

        if not choice:
            return None

        lowered = choice.lower()
        if lowered == "n":
            if page + 1 < total_pages:
                page += 1
            else:
                console.print("[red]Already on the last page[/red]")
            continue
        if lowered == "p":
            if page > 0:
                page -= 1
            else:
                console.print("[red]Already on the first page[/red]")
            continue

        try:
            selection = int(choice)
        except ValueError:
            console.print("[red]Please enter a number, or 'n'/'p' to navigate[/red]")
            continue
        if 1 <= selection <= total:
            return items[selection - 1]
        console.print(f"[red]Please enter a number between 1 and {total}[/red]")


def prompt_for_value(
    prompt_text: str,
    required: bool = True,
    hide_input: bool = False,
) -> Optional[str]:
    """Prompt for a value with optional cancellation.

    Args:
        prompt_text: Text to display for the prompt
        required: If True, empty input cancels. If False, empty input is allowed.
        hide_input: If True, hide the input (for passwords/secrets)

    Returns:
        The entered value, or None if cancelled
    """
    try:
        suffix = " (empty to cancel)" if required else ""
        value = typer.prompt(f"{prompt_text}{suffix}", default="", hide_input=hide_input)
        if required and not value:
            return None
        return value
    except KeyboardInterrupt:
        return None


def parse_selection(text: str, count: int) -> List[int]:
    """Parse `1,3-5` or `all` into sorted 0-based indexes into `count` items.

    Raises ValueError with a user-facing message on anything else.
    """
    text = text.strip().lower()
    if text == "all":
        return list(range(count))
    picked = set()
    for part in text.replace(" ", ",").split(","):
        if not part:
            continue
        lo_text, sep, hi_text = part.partition("-")
        try:
            lo = int(lo_text)
            hi = int(hi_text) if sep else lo
        except ValueError:
            raise ValueError(f"'{part}' is not a number or a range like 3-5") from None
        if lo > hi:
            lo, hi = hi, lo
        if lo < 1 or hi > count:
            raise ValueError(f"'{part}' is outside 1-{count}")
        picked.update(range(lo - 1, hi))
    return sorted(picked)


def select_many_interactive(
    items: List[Dict[str, Any]],
    item_type: str = "item",
    display_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    preselected: Optional[List[int]] = None,
    min_count: int = 0,
    max_count: Optional[int] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Let the user pick several items by number, ranges or `all`.

    Items in `preselected` (0-based) are marked and kept when the user just
    presses enter. Returns the chosen items in list order, or None when the
    user cancels with `q` or Ctrl-C.
    """
    formatter = display_fn or _default_display_fn
    chosen = sorted(set(preselected or []))

    console.print(f"\n[bold]Select {item_type}s:[/bold]\n")
    width = len(str(len(items)))
    for i, item in enumerate(items):
        mark = "[green]x[/green]" if i in chosen else " "
        console.print(f"  \\[{mark}] {i + 1:>{width}}. {formatter(item)}")
    console.print()
    hint = "numbers or ranges like 1,3-5, or all"
    if chosen:
        hint += "; enter keeps the marked ones"
    console.print(f"[dim]{escape(hint)}; q cancels[/dim]")

    while True:
        try:
            answer = typer.prompt("Select", default="", show_default=False).strip()
        except (KeyboardInterrupt, typer.Abort):
            return None
        if answer.lower() == "q":
            return None
        if answer:
            try:
                picked = parse_selection(answer, len(items))
            except ValueError as e:
                console.print(f"[red]{escape(str(e))}[/red]")
                continue
        else:
            picked = chosen
        if len(picked) < min_count:
            console.print(f"[red]Pick at least {min_count} {item_type}(s)[/red]")
            continue
        if max_count is not None and len(picked) > max_count:
            console.print(f"[red]Pick at most {max_count} {item_type}s[/red]")
            continue
        return [items[i] for i in picked]


def prompt_validated(
    prompt_text: str,
    validate: Callable[[str], Optional[str]],
    default: str = "",
) -> Optional[str]:
    """Prompt until `validate` returns None (it returns the error otherwise).

    Returns the value, or None when the user cancels with Ctrl-C.
    """
    while True:
        try:
            value = typer.prompt(prompt_text, default=default, show_default=bool(default))
        except (KeyboardInterrupt, typer.Abort):
            return None
        value = value.strip()
        error = validate(value)
        if error is None:
            return value
        console.print(f"[red]{escape(error)}[/red]")

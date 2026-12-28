"""Pass the user's API key to `uv`/`pip` for installs from the Environments Hub index.

The hub's simple index accepts HTTP Basic auth with username ``__token__`` and the
API key as password. Both `uv` and `pip` read Basic credentials from the netrc file
named by the ``NETRC`` environment variable, so the key goes into a private
temporary netrc rather than into argv or an index URL, where `uv`/`pip` could echo
it. Entries from the user's own netrc are carried over so other indexes keep working.
"""

from __future__ import annotations

import contextlib
import netrc
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

HUB_TOKEN_USERNAME = "__token__"


def _netrc_token(value: str) -> str:
    if value and not any(c.isspace() or c in '"\\' for c in value) and not value.startswith("#"):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _netrc_entry(host: Optional[str], login: str, password: str, account: str = "") -> str:
    parts = [f"machine {_netrc_token(host)}" if host else "default"]
    if login:
        parts.append(f"login {_netrc_token(login)}")
    if account:
        parts.append(f"account {_netrc_token(account)}")
    if password:
        parts.append(f"password {_netrc_token(password)}")
    return " ".join(parts) + "\n"


def _existing_netrc_path() -> Optional[Path]:
    """The netrc `uv`/`pip` would read if ``NETRC`` were left alone."""
    configured = os.environ.get("NETRC")
    if configured:
        return Path(configured).expanduser()
    home = Path.home()
    for name in (".netrc", "_netrc") if os.name == "nt" else (".netrc",):
        candidate = home / name
        if candidate.is_file():
            return candidate
    return None


def _existing_netrc_entries(skip_hosts: Iterable[str]) -> List[str]:
    path = _existing_netrc_path()
    if path is None or not path.is_file():
        return []
    try:
        parsed = netrc.netrc(str(path))
    except (netrc.NetrcParseError, OSError, UnicodeDecodeError):
        return []

    skip = {h.lower() for h in skip_hosts}
    entries: List[str] = []
    default: Optional[Tuple[str, Optional[str], Optional[str]]] = None
    for host, (login, account, password) in parsed.hosts.items():
        if host == "default":
            default = (login, account, password)
            continue
        if host.lower() in skip:
            continue
        entries.append(_netrc_entry(host, login or "", password or "", account or ""))
    if default is not None:
        login, account, password = default
        entries.append(_netrc_entry(None, login or "", password or "", account or ""))
    return entries


def build_hub_netrc(hosts: Iterable[str], api_key: str) -> str:
    """Netrc text with hub credentials for ``hosts`` followed by the user's other entries."""
    unique_hosts = sorted({h.lower() for h in hosts if h})
    lines = [_netrc_entry(host, HUB_TOKEN_USERNAME, api_key) for host in unique_hosts]
    lines.extend(_existing_netrc_entries(unique_hosts))
    return "".join(lines)


@contextlib.contextmanager
def hub_credentials_env(
    hosts: Iterable[str], api_key: Optional[str]
) -> Iterator[Optional[Dict[str, str]]]:
    """Subprocess environment whose ``NETRC`` grants ``hosts`` the API key.

    Yields ``None`` (inherit the parent environment) when there is nothing to
    authenticate. The temporary netrc is mode 0600 inside a private directory and
    is removed on exit, including on errors and interrupts.
    """
    hosts = [h for h in hosts if h]
    if not hosts or not api_key:
        yield None
        return

    content = build_hub_netrc(hosts, api_key)
    tmp_dir = tempfile.mkdtemp(prefix="prime-netrc-")
    try:
        path = Path(tmp_dir) / "netrc"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        env = os.environ.copy()
        env["NETRC"] = str(path)
        yield env
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

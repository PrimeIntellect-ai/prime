"""Copy text to the user's clipboard from a terminal, including over SSH."""

import base64
import os
import shutil
import subprocess
import sys
from enum import Enum
from typing import List, Optional, TextIO

LOCAL_COPY_TIMEOUT_SECONDS = 2


class CopyResult(str, Enum):
    LOCAL = "local"
    """A local clipboard tool accepted the text."""
    TERMINAL = "terminal"
    """Only the OSC 52 sequence was sent; terminals don't report whether they honored it."""
    FAILED = "failed"


def osc52_sequence(text: str) -> str:
    payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return f"\x1b]52;c;{payload}\x07"


def write_osc52(text: str, stream: Optional[TextIO] = None) -> bool:
    """Ask the terminal to set its clipboard. This reaches the user's machine over SSH."""
    stream = stream if stream is not None else sys.stdout
    try:
        if not stream.isatty():
            return False
        stream.write(osc52_sequence(text))
        stream.flush()
    except (AttributeError, OSError, ValueError):
        return False
    return True


def is_ssh_session() -> bool:
    return any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))


def local_clipboard_commands() -> List[List[str]]:
    # Over SSH these tools fill the remote host's clipboard, not the user's.
    if is_ssh_session():
        return []
    candidates: List[List[str]] = []
    if sys.platform == "darwin":
        candidates.append(["pbcopy"])
    elif sys.platform == "win32":
        candidates.append(["clip"])
    else:
        if os.environ.get("WAYLAND_DISPLAY"):
            candidates.append(["wl-copy"])
        if os.environ.get("DISPLAY"):
            candidates.append(["xclip", "-selection", "clipboard"])
            candidates.append(["xsel", "--clipboard", "--input"])
        # WSL exposes the Windows clipboard through clip.exe.
        candidates.append(["clip.exe"])
    return [command for command in candidates if shutil.which(command[0])]


def copy_local(text: str) -> bool:
    for command in local_clipboard_commands():
        try:
            # xclip and wl-copy fork a child that keeps serving the selection, so the
            # output pipes must not be captured or run() would wait on that child.
            completed = subprocess.run(
                command,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=LOCAL_COPY_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if completed.returncode == 0:
            return True
    return False


def copy_to_clipboard(text: str, stream: Optional[TextIO] = None) -> CopyResult:
    sent_to_terminal = write_osc52(text, stream)
    if copy_local(text):
        return CopyResult.LOCAL
    return CopyResult.TERMINAL if sent_to_terminal else CopyResult.FAILED

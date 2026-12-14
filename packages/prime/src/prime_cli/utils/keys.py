"""Read single keypresses without blocking while a command waits on something else."""

import os
import sys
import time
from typing import Callable, List, Optional, TextIO

if sys.platform == "win32":
    import msvcrt
else:
    import select
    import termios
    import tty

WINDOWS_POLL_SECONDS = 0.05


def is_interactive(stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> bool:
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    try:
        return bool(stdin.isatty() and stdout.isatty())
    except (AttributeError, ValueError):
        return False


class KeyListener:
    """Puts the terminal in cbreak mode so keys arrive unbuffered while Ctrl+C still works.

    Inactive unless stdin and stdout are both terminals; then `wait` is a plain sleep.
    """

    def __init__(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout
        self._fd: Optional[int] = None
        self._saved_mode: Optional[List] = None
        self._eof = False
        self.active = False

    def start(self) -> bool:
        if self.active:
            return True
        if not is_interactive(self._stdin, self._stdout):
            return False
        if sys.platform != "win32":
            try:
                fd = self._stdin.fileno()
                saved_mode = termios.tcgetattr(fd)
                tty.setcbreak(fd, termios.TCSANOW)
            except (OSError, ValueError, termios.error):
                return False
            self._fd = fd
            self._saved_mode = saved_mode
        self._eof = False
        self.active = True
        return True

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        if sys.platform != "win32" and self._fd is not None and self._saved_mode is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_mode)
            except (OSError, termios.error):
                pass
        self._fd = None
        self._saved_mode = None

    def __enter__(self) -> "KeyListener":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def read_keys(self, timeout: float) -> str:
        """Return the keys typed within `timeout` seconds, or "" once it elapses."""
        if sys.platform == "win32":
            deadline = time.monotonic() + timeout
            while True:
                keys = ""
                while msvcrt.kbhit():
                    keys += msvcrt.getwch()
                remaining = deadline - time.monotonic()
                if keys or remaining <= 0:
                    return keys
                time.sleep(min(WINDOWS_POLL_SECONDS, remaining))
        if self._fd is None:
            time.sleep(timeout)
            return ""
        ready, _, _ = select.select([self._fd], [], [], timeout)
        if not ready:
            return ""
        data = os.read(self._fd, 64)
        if not data:
            self._eof = True
        return data.decode("utf-8", errors="ignore")

    def wait(self, seconds: float, on_key: Callable[[str], None]) -> None:
        """Sleep for `seconds`, calling `on_key` for each key pressed meanwhile."""
        if not self.active:
            time.sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            if self._eof:
                time.sleep(remaining)
                return
            for key in self.read_keys(remaining):
                if key == "\x03":
                    raise KeyboardInterrupt
                on_key(key)

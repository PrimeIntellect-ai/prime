"""Read single keypresses without blocking while a command waits on something else."""

import os
import signal
import sys
import time
from types import FrameType
from typing import Any, Callable, Dict, List, Optional, TextIO

if sys.platform == "win32":
    import msvcrt
else:
    import select
    import termios
    import tty

WINDOWS_POLL_SECONDS = 0.05
# Signals that end the process without running `finally`, so cbreak mode would outlive it.
RESTORE_ON_SIGNALS = ("SIGTERM", "SIGHUP")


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
        self._previous_handlers: Dict[int, Any] = {}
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
            self._install_signal_handlers()
        self._eof = False
        self.active = True
        return True

    def stop(self) -> None:
        if not self.active:
            return
        # Stays active until the restore succeeds, so an interrupted restore (a second
        # Ctrl+C) is retried by the caller's next stop().
        if sys.platform == "win32":
            while msvcrt.kbhit():
                msvcrt.getwch()
        elif self._fd is not None and self._saved_mode is not None:
            try:
                # TCSAFLUSH discards unread keys so they don't leak into the next prompt.
                termios.tcsetattr(self._fd, termios.TCSAFLUSH, self._saved_mode)
            except (OSError, termios.error):
                pass
        self._restore_signal_handlers()
        self._fd = None
        self._saved_mode = None
        self.active = False

    def _install_signal_handlers(self) -> None:
        for name in RESTORE_ON_SIGNALS:
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            try:
                previous = signal.getsignal(signum)
                if previous == signal.SIG_IGN:
                    continue
                signal.signal(signum, self._restore_and_reraise)
            except (ValueError, OSError):
                # signal.signal only works on the main thread.
                continue
            self._previous_handlers[signum] = previous if previous is not None else signal.SIG_DFL

    def _restore_signal_handlers(self) -> None:
        for signum, previous in self._previous_handlers.items():
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError, TypeError):
                pass
        self._previous_handlers = {}

    def _restore_and_reraise(self, signum: int, frame: Optional[FrameType]) -> None:
        previous = self._previous_handlers.get(signum, signal.SIG_DFL)
        self.stop()
        if callable(previous):
            previous(signum, frame)
        else:
            os.kill(os.getpid(), signum)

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

import base64
import io
import os
import signal
import subprocess
import sys
from typing import Any, Callable, Dict, Iterator, List, TextIO, Tuple

import pytest
from prime_cli.commands import login as login_cmd
from prime_cli.main import app
from prime_cli.utils import clipboard, keys
from prime_cli.utils.clipboard import CopyResult
from prime_cli.utils.keys import KeyListener, is_interactive
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "COLUMNS": "200",
    "LINES": "50",
    "PRIME_DISABLE_VERSION_CHECK": "1",
}
URL = "https://app.primeintellect.ai/dashboard/tokens/challenge?code=abc"


SSH_VARS = ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")


@pytest.fixture(autouse=True)
def no_ssh(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SSH_VARS:
        monkeypatch.delenv(name, raising=False)


class FakeStream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


# --- clipboard -------------------------------------------------------------


def test_osc52_sequence_encodes_full_text() -> None:
    sequence = clipboard.osc52_sequence(URL)

    assert sequence.startswith("\x1b]52;c;")
    assert sequence.endswith("\x07")
    assert base64.b64decode(sequence[len("\x1b]52;c;") : -1]).decode() == URL


def test_write_osc52_writes_to_tty() -> None:
    stream = FakeStream(tty=True)

    assert clipboard.write_osc52(URL, stream) is True
    assert stream.getvalue() == clipboard.osc52_sequence(URL)


def test_write_osc52_skips_non_tty() -> None:
    stream = FakeStream(tty=False)

    assert clipboard.write_osc52(URL, stream) is False
    assert stream.getvalue() == ""


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("darwin", {}, [["pbcopy"]]),
        ("win32", {}, [["clip"]]),
        ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, [["wl-copy"], ["clip.exe"]]),
        (
            "linux",
            {"DISPLAY": ":0"},
            [
                ["xclip", "-selection", "clipboard"],
                ["xsel", "--clipboard", "--input"],
                ["clip.exe"],
            ],
        ),
        ("linux", {}, [["clip.exe"]]),
    ],
)
def test_local_clipboard_commands_per_platform(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    env: Dict[str, str],
    expected: List[List[str]],
) -> None:
    monkeypatch.setattr(clipboard.sys, "platform", platform)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(clipboard.shutil, "which", lambda name: f"/usr/bin/{name}")

    assert clipboard.local_clipboard_commands() == expected


def test_local_clipboard_commands_skips_missing_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(
        clipboard.shutil, "which", lambda name: "/usr/bin/xsel" if name == "xsel" else None
    )

    assert clipboard.local_clipboard_commands() == [["xsel", "--clipboard", "--input"]]


@pytest.mark.parametrize("ssh_var", SSH_VARS)
def test_ssh_session_uses_terminal_clipboard_only(
    monkeypatch: pytest.MonkeyPatch, ssh_var: str
) -> None:
    monkeypatch.setattr(clipboard.sys, "platform", "darwin")
    monkeypatch.setenv(ssh_var, "10.0.0.1 22 10.0.0.2 22")
    monkeypatch.setattr(clipboard.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        clipboard.subprocess, "run", lambda *_a, **_kw: pytest.fail("ran a host tool over SSH")
    )
    stream = FakeStream(tty=True)

    assert clipboard.local_clipboard_commands() == []
    assert clipboard.copy_to_clipboard(URL, stream) is CopyResult.TERMINAL
    assert stream.getvalue() == clipboard.osc52_sequence(URL)


def _fake_run(outcomes: Dict[str, Any], calls: List[Dict[str, Any]]) -> Callable[..., Any]:
    def run(command: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append({"command": command, **kwargs})
        outcome = outcomes[command[0]]
        if isinstance(outcome, BaseException):
            raise outcome
        return subprocess.CompletedProcess(command, outcome)

    return run


def test_copy_local_falls_through_to_next_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel"]]
    monkeypatch.setattr(clipboard, "local_clipboard_commands", lambda: commands)
    calls: List[Dict[str, Any]] = []
    outcomes = {
        "wl-copy": OSError("no compositor"),
        "xclip": subprocess.TimeoutExpired("xclip", 2),
        "xsel": 0,
    }
    monkeypatch.setattr(clipboard.subprocess, "run", _fake_run(outcomes, calls))

    assert clipboard.copy_local(URL) is True
    assert [call["command"][0] for call in calls] == ["wl-copy", "xclip", "xsel"]
    assert calls[-1]["input"] == URL.encode()
    assert calls[-1]["stdout"] is subprocess.DEVNULL
    assert calls[-1]["timeout"] == clipboard.LOCAL_COPY_TIMEOUT_SECONDS


def test_copy_local_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard, "local_clipboard_commands", lambda: [["pbcopy"]])
    monkeypatch.setattr(clipboard.subprocess, "run", _fake_run({"pbcopy": 1}, []))

    assert clipboard.copy_local(URL) is False


def test_copy_local_without_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard, "local_clipboard_commands", lambda: [])

    assert clipboard.copy_local(URL) is False


@pytest.mark.parametrize(
    ("tty", "local", "expected"),
    [
        (True, True, CopyResult.LOCAL),
        (False, True, CopyResult.LOCAL),
        (True, False, CopyResult.TERMINAL),
        (False, False, CopyResult.FAILED),
    ],
)
def test_copy_to_clipboard_result(
    monkeypatch: pytest.MonkeyPatch, tty: bool, local: bool, expected: CopyResult
) -> None:
    monkeypatch.setattr(clipboard, "copy_local", lambda _text: local)
    stream = FakeStream(tty=tty)

    assert clipboard.copy_to_clipboard(URL, stream) is expected
    assert (clipboard.osc52_sequence(URL) in stream.getvalue()) is tty


# --- TTY gating ------------------------------------------------------------


@pytest.mark.parametrize(
    ("stdin_tty", "stdout_tty"), [(False, False), (True, False), (False, True)]
)
def test_key_listener_stays_off_without_both_ttys(
    monkeypatch: pytest.MonkeyPatch, stdin_tty: bool, stdout_tty: bool
) -> None:
    stdin, stdout = FakeStream(stdin_tty), FakeStream(stdout_tty)
    listener = KeyListener(stdin=stdin, stdout=stdout)
    sleeps: List[float] = []
    monkeypatch.setattr(keys.time, "sleep", sleeps.append)

    assert is_interactive(stdin, stdout) is False
    assert listener.start() is False
    listener.wait(5, lambda _key: pytest.fail("no keys without a TTY"))
    listener.stop()

    assert listener.active is False
    assert sleeps == [5]


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX pseudo-terminal")
def test_key_listener_reads_keys_from_tty_and_restores_mode() -> None:
    import pty
    import termios

    master, slave = pty.openpty()
    stdin = os.fdopen(slave, "r", closefd=False)
    try:
        original = termios.tcgetattr(slave)
        assert original[3] & termios.ICANON

        received: List[str] = []
        with KeyListener(stdin=stdin, stdout=stdin) as listener:
            assert listener.active is True
            mode = termios.tcgetattr(slave)
            assert not mode[3] & termios.ICANON
            assert not mode[3] & termios.ECHO
            assert mode[3] & termios.ISIG  # Ctrl+C still raises KeyboardInterrupt

            os.write(master, b"c")
            listener.wait(0.3, received.append)
            os.write(master, b"C")
            listener.wait(0.3, received.append)

        assert received == ["c", "C"]
        assert termios.tcgetattr(slave) == original
    finally:
        stdin.close()
        os.close(slave)
        os.close(master)


@pytest.fixture
def pty_stdin() -> Iterator[Tuple[int, int, TextIO]]:
    if sys.platform == "win32":
        pytest.skip("uses a POSIX pseudo-terminal")
    import pty

    master, slave = pty.openpty()
    stdin = os.fdopen(slave, "r", closefd=False)
    try:
        yield master, slave, stdin
    finally:
        stdin.close()
        os.close(slave)
        os.close(master)


def test_key_listener_discards_unread_keys_on_stop(pty_stdin: Tuple[int, int, TextIO]) -> None:
    import select

    master, slave, stdin = pty_stdin
    listener = KeyListener(stdin=stdin, stdout=stdin)
    assert listener.start() is True

    os.write(master, b"c")
    listener.stop()

    assert select.select([slave], [], [], 0.1)[0] == []


def test_key_listener_retries_interrupted_restore(
    pty_stdin: Tuple[int, int, TextIO], monkeypatch: pytest.MonkeyPatch
) -> None:
    import termios

    _master, slave, stdin = pty_stdin
    original = termios.tcgetattr(slave)
    listener = KeyListener(stdin=stdin, stdout=stdin)
    assert listener.start() is True

    real_tcsetattr = termios.tcsetattr
    calls: List[int] = []

    def interrupted_once(fd: int, when: int, mode: Any) -> None:
        calls.append(fd)
        if len(calls) == 1:
            raise KeyboardInterrupt
        real_tcsetattr(fd, when, mode)

    monkeypatch.setattr(keys.termios, "tcsetattr", interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        listener.stop()
    assert listener.active is True

    listener.stop()

    assert listener.active is False
    assert termios.tcgetattr(slave) == original


def test_key_listener_restores_mode_on_sigterm(pty_stdin: Tuple[int, int, TextIO]) -> None:
    import termios

    _master, slave, stdin = pty_stdin
    original = termios.tcgetattr(slave)
    received: List[int] = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _frame: received.append(signum))
    try:
        listener = KeyListener(stdin=stdin, stdout=stdin)
        assert listener.start() is True
        assert signal.getsignal(signal.SIGTERM) == listener._restore_and_reraise

        os.kill(os.getpid(), signal.SIGTERM)

        assert received == [signal.SIGTERM]
        assert listener.active is False
        assert termios.tcgetattr(slave) == original
        assert signal.getsignal(signal.SIGTERM) != listener._restore_and_reraise
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_key_listener_leaves_ignored_signals_alone(pty_stdin: Tuple[int, int, TextIO]) -> None:
    _master, _slave, stdin = pty_stdin
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        listener = KeyListener(stdin=stdin, stdout=stdin)
        with listener:
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


# --- login integration -----------------------------------------------------


class FakeResponse:
    def __init__(self, payload: Dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> Dict[str, Any]:
        return self._payload


class FakeListener:
    def __init__(self, active: bool, keys_per_wait: str = "") -> None:
        self.would_start = active
        self.keys_per_wait = keys_per_wait
        self.active = False
        self.stops = 0
        self.waits = 0

    def start(self) -> bool:
        self.active = self.would_start
        return self.active

    def stop(self) -> None:
        self.active = False
        self.stops += 1

    def wait(self, seconds: float, on_key: Callable[[str], None]) -> None:
        self.waits += 1
        for key in self.keys_per_wait:
            on_key(key)


@pytest.fixture
def login_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """Challenge endpoints that approve on the second poll, so the CLI waits once."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRIME_API_KEY", raising=False)
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))
    monkeypatch.setattr(login_cmd, "generate_ephemeral_keypair", lambda: (object(), "PUBKEY"))
    monkeypatch.setattr(login_cmd, "decrypt_challenge_response", lambda _k, _d: b"pit_key")
    monkeypatch.setattr(login_cmd, "fetch_and_select_team", lambda _c, _cfg: None)
    monkeypatch.setattr(
        login_cmd.httpx,
        "post",
        lambda *_a, **_kw: FakeResponse({"challenge": "abc", "status_auth_token": "tok"}),
    )
    polls: List[Any] = []

    def get(*_a: Any, **_kw: Any) -> FakeResponse:
        polls.append(1)
        if len(polls) == 1:
            return FakeResponse({})
        return FakeResponse({"result": base64.b64encode(b"encrypted").decode()})

    monkeypatch.setattr(login_cmd.httpx, "get", get)
    monkeypatch.setattr(login_cmd.APIClient, "get", lambda _self, _p, params=None: {})
    return polls


def test_login_without_tty_shows_no_copy_hint(login_env: List[Any]) -> None:
    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "Press c to copy" not in result.output
    assert "Successfully logged in!" in result.output
    assert len(login_env) == 2


def test_login_copies_url_on_c(login_env: List[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    listener = FakeListener(active=True, keys_per_wait="xcC")
    monkeypatch.setattr(login_cmd, "KeyListener", lambda: listener)
    copied: List[str] = []
    monkeypatch.setattr(
        login_cmd, "copy_to_clipboard", lambda text: copied.append(text) or CopyResult.LOCAL
    )

    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "Press c to copy the URL" in result.output
    assert result.output.count("Copied to clipboard") == 2
    assert len(copied) == 2
    assert all(url.endswith("/dashboard/tokens/challenge?code=abc") for url in copied)
    assert all(url in result.output for url in copied)
    assert "Successfully logged in!" in result.output
    assert listener.active is False
    assert listener.stops >= 1


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (CopyResult.TERMINAL, "via terminal"),
        (CopyResult.FAILED, "Couldn't copy to clipboard"),
    ],
)
def test_login_reports_copy_fallbacks(
    login_env: List[Any], monkeypatch: pytest.MonkeyPatch, result: CopyResult, message: str
) -> None:
    monkeypatch.setattr(login_cmd, "KeyListener", lambda: FakeListener(True, "c"))
    monkeypatch.setattr(login_cmd, "copy_to_clipboard", lambda _text: result)

    outcome = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert outcome.exit_code == 0, outcome.output
    assert message in outcome.output


def test_login_restores_terminal_on_ctrl_c(
    login_env: List[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    listener = FakeListener(active=True)

    def interrupt(seconds: float, on_key: Callable[[str], None]) -> None:
        raise KeyboardInterrupt

    listener.wait = interrupt  # type: ignore[method-assign]
    monkeypatch.setattr(login_cmd, "KeyListener", lambda: listener)

    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert result.exit_code == 1
    assert "Login cancelled by user" in result.output
    assert listener.active is False
    assert listener.stops >= 1


def test_login_restores_terminal_on_expired_challenge(
    login_env: List[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    listener = FakeListener(active=True)
    monkeypatch.setattr(login_cmd, "KeyListener", lambda: listener)
    monkeypatch.setattr(login_cmd.httpx, "get", lambda *_a, **_kw: FakeResponse({}, 404))

    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert "Challenge expired" in result.output
    assert listener.active is False
    assert listener.stops >= 1

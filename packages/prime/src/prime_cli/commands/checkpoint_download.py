"""`prime train checkpoints download`: copy a run's checkpoint to local disk.

Presigned storage URLs carry signatures, so they are never printed, logged,
or put into error messages, and storage requests never carry the API key.
"""

import json
import logging
import os
import random
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import httpx
import typer
from rich.console import Console
from rich.filesize import decimal
from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from ..api.rl import CheckpointDownloadPage, RLCheckpoint, RLClient
from ..client import APIClient, APIError, APITimeoutError, ServerError, UnauthorizedError
from ..core.client import ValidationError, default_user_agent
from ..utils import get_console, json_output_help, output_data_as_json, validate_output_format
from ..utils.prompt import confirm_or_skip

console = get_console()

CHECKPOINT_DOWNLOAD_JSON_HELP = json_output_help(
    ". = {checkpoint_id, run_id, step?, out_dir, file_count, total_size, "
    "downloaded_files, skipped_files, downloaded_bytes}",
    "Progress and notes go to stderr; stdout carries only the result.",
)

# prime-rl writes the DCP metadata file last; its presence marks a complete step.
MARKER_PATH = "trainer/.metadata"
PAGE_LIMIT = 1000
CONFIRM_THRESHOLD_BYTES = 5 * 10**9
DEFAULT_CONCURRENCY = 8
MAX_CONCURRENCY = 64
FILE_ATTEMPTS = 5
URL_REFRESHES = 3
API_ATTEMPTS = 5
# A transfer only needs a valid URL when it starts; refresh shortly before expiry.
EXPIRY_MARGIN = timedelta(seconds=60)
# A URL refused this soon after it was issued was not refused for expiring.
FRESH_URL_SECONDS = 30.0
PART_SUFFIX = ".part"
# Records which checkpoint a destination holds, so reruns never mix checkpoints.
STATE_FILE = ".prime-download.json"

NOT_FOUND_MESSAGE = "Checkpoint not found, or you don't have access to it."
_STATUS_PREFIX = re.compile(r"^HTTP (\d{3})\b")
_URL = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+")


class DownloadError(Exception):
    """A failure whose message is safe to print (no URLs, no keys)."""


class _Interrupted(Exception):
    pass


class _UrlRejected(Exception):
    pass


class _Retryable(Exception):
    pass


def _redact(text: str) -> str:
    return _URL.sub("<url>", text)


def _status(error: APIError) -> Optional[int]:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    if isinstance(error, ValidationError):
        return 422
    match = _STATUS_PREFIX.match(str(error))
    return int(match.group(1)) if match else None


def _backoff(attempt: int) -> float:
    return min(30.0, 2.0**attempt) + random.uniform(0, 1)


def _wait(stop: Optional[threading.Event], seconds: float) -> None:
    """Sleep between retries; raise _Interrupted as soon as `stop` is set."""
    if stop is None:
        time.sleep(seconds)
    elif stop.wait(seconds):
        raise _Interrupted


def safe_relative_path(raw: str) -> str:
    """The server's path if it stays inside the step directory, else DownloadError."""
    bad = (
        not raw
        or "\x00" in raw
        or "\\" in raw
        or raw.startswith("/")
        or re.match(r"^[A-Za-z]:", raw) is not None
        or (os.name == "nt" and ":" in raw)
    )
    parts = raw.split("/") if raw else []
    if bad or any(part in ("", ".", "..") for part in parts):
        raise DownloadError(
            f"Refusing to download: the server returned an unsafe file path {raw!r}."
        )
    return raw


@dataclass
class _Page:
    offset: int
    expires_at: Optional[datetime]
    generation: int = 0
    refreshed_at: Optional[float] = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


@dataclass
class _Entry:
    path: str
    size: int
    page: _Page
    url: str = field(repr=False)


class Manifest:
    """Every file of a checkpoint, with URLs refreshed one page at a time."""

    def __init__(self, rl: RLClient, checkpoint_id: str) -> None:
        self.rl = rl
        self.checkpoint_id = checkpoint_id
        self.entries: Dict[str, _Entry] = {}
        self.first: Optional[CheckpointDownloadPage] = None
        # Set while transfers run, so page retries end promptly on Ctrl-C or a failure.
        self.stop: Optional[threading.Event] = None

    def fetch_page(self, offset: int) -> CheckpointDownloadPage:
        for attempt in range(API_ATTEMPTS):
            if self.stop is not None and self.stop.is_set():
                raise _Interrupted
            try:
                return self.rl.get_checkpoint_download_page(
                    self.checkpoint_id, offset=offset, limit=PAGE_LIMIT
                )
            except APIError as e:
                status = _status(e)
                if status == 404:
                    raise DownloadError(NOT_FOUND_MESSAGE) from None
                if status == 409:
                    raise DownloadError(
                        f"Checkpoint {self.checkpoint_id} is not complete yet; "
                        "try again once its status is READY."
                    ) from None
                if isinstance(e, UnauthorizedError) or status in (401, 403, 422):
                    raise DownloadError(_redact(str(e))) from None
                retry = status in (429, 503) or isinstance(e, (ServerError, APITimeoutError))
                if not retry or attempt == API_ATTEMPTS - 1:
                    raise DownloadError(_redact(str(e))) from None
                _wait(self.stop, _backoff(attempt + 1))
        raise AssertionError("unreachable")

    def load(self) -> CheckpointDownloadPage:
        offset = 0
        while True:
            page = self.fetch_page(offset)
            if self.first is None:
                self.first = page
            holder = _Page(offset=offset, expires_at=page.expires_at)
            for f in page.files:
                path = safe_relative_path(f.path)
                if path in self.entries:
                    raise DownloadError(f"The server listed {path!r} twice; refusing to download.")
                self.entries[path] = _Entry(path=path, size=f.size, page=holder, url=f.url)
            if len(self.entries) > self.first.file_count:
                raise DownloadError(
                    "The checkpoint listing changed while it was read; run the command again."
                )
            if page.next_offset is None:
                break
            if not page.files or page.next_offset <= offset:
                raise DownloadError("The checkpoint listing did not advance; try again later.")
            offset = page.next_offset
        first = self.first
        if (
            len(self.entries) != first.file_count
            or sum(e.size for e in self.entries.values()) != first.total_size
        ):
            raise DownloadError(
                "The checkpoint listing changed while it was read; run the command again."
            )
        self._check_layout()
        return first

    def _check_layout(self) -> None:
        paths = set(self.entries)
        if STATE_FILE in paths or STATE_FILE + PART_SUFFIX in paths:
            raise DownloadError(f"Refusing to download: the checkpoint lists {STATE_FILE!r}.")
        for path in paths:
            if path + PART_SUFFIX in paths:
                raise DownloadError(
                    f"Refusing to download: {path!r} clashes with the temporary file of another."
                )
            parts = path.split("/")
            for i in range(1, len(parts)):
                if "/".join(parts[:i]) in paths:
                    raise DownloadError(
                        f"Refusing to download: {path!r} is inside another listed file."
                    )

    def _recently_refreshed(self, page: _Page) -> bool:
        return (
            page.refreshed_at is not None
            and time.monotonic() - page.refreshed_at < FRESH_URL_SECONDS
        )

    def url_for(self, entry: _Entry) -> tuple[str, int]:
        page = entry.page
        generation = page.generation
        # The recency check bounds refreshes when the local clock runs ahead.
        if page.expires_at is not None and not self._recently_refreshed(page):
            expires = page.expires_at
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) >= expires - EXPIRY_MARGIN:
                self.refresh(page, generation, refused=False)
        return entry.url, page.generation

    def refresh(self, page: _Page, seen_generation: int, refused: bool = True) -> None:
        """Fetch a page's URLs again, once, however many transfers ask for it."""
        with page.lock:
            if page.generation != seen_generation:
                return
            if refused and self._recently_refreshed(page):
                raise DownloadError("Storage refused freshly issued download URLs.")
            fresh = self.fetch_page(page.offset)
            expected = {path for path, e in self.entries.items() if e.page is page}
            if {f.path for f in fresh.files} != expected:
                raise DownloadError(
                    "The checkpoint changed on the server during the download; "
                    "run the command again."
                )
            for f in fresh.files:
                entry = self.entries.get(safe_relative_path(f.path))
                if entry is None or entry.page is not page or entry.size != f.size:
                    raise DownloadError(
                        "The checkpoint changed on the server during the download; "
                        "run the command again."
                    )
                entry.url = f.url
            page.expires_at = fresh.expires_at
            page.refreshed_at = time.monotonic()
            page.generation += 1


def _content_range_start(value: Optional[str]) -> Optional[int]:
    match = re.match(r"^bytes (\d+)-\d+/(\d+|\*)$", (value or "").strip())
    return int(match.group(1)) if match else None


def _part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + PART_SUFFIX)


def download_file(
    storage: httpx.Client,
    manifest: Manifest,
    entry: _Entry,
    dest: Path,
    stop: threading.Event,
    advance: Callable[[int], None],
) -> int:
    """Stream one file into `<dest>.part`, resuming with Range, then rename it
    into place. Returns the bytes transferred over the network."""
    part = _part_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    counted = part.stat().st_size if part.exists() else 0
    if counted > entry.size:
        part.unlink()
        counted = 0
    advance(counted)
    transferred = 0
    attempts = 0
    refreshes = 0

    def restart() -> None:
        nonlocal counted
        part.unlink(missing_ok=True)
        advance(-counted)
        counted = 0

    while True:
        if stop.is_set():
            raise _Interrupted
        if counted == entry.size:
            if not part.exists():
                part.touch()
            os.replace(part, dest)
            return transferred
        url, generation = manifest.url_for(entry)
        headers = {"Range": f"bytes={counted}-"} if counted else {}
        try:
            with storage.stream("GET", url, headers=headers) as response:
                code = response.status_code
                if code in (400, 401, 403):
                    raise _UrlRejected
                if code == 416:
                    restart()
                    raise _Retryable("HTTP 416")
                if code == 404:
                    raise DownloadError(f"{entry.path}: not found in storage (HTTP 404).")
                if code == 429 or code >= 500:
                    raise _Retryable(f"HTTP {code}")
                if code == 206:
                    if _content_range_start(response.headers.get("content-range")) != counted:
                        restart()
                        raise _Retryable("unexpected Content-Range")
                    mode = "ab"
                elif code == 200:
                    if counted:
                        restart()
                    mode = "wb"
                else:
                    raise DownloadError(f"{entry.path}: storage returned HTTP {code}.")
                oversized = False
                with open(part, mode) as fh:
                    for chunk in response.iter_bytes():
                        if stop.is_set():
                            raise _Interrupted
                        if counted + len(chunk) > entry.size:
                            oversized = True
                            break
                        fh.write(chunk)
                        counted += len(chunk)
                        transferred += len(chunk)
                        advance(len(chunk))
            if oversized:
                # Never write past the listed size: free space was checked against it.
                restart()
                raise DownloadError(
                    f"{entry.path}: storage sent more bytes than the listed {entry.size}."
                )
            if counted < entry.size:
                raise _Retryable("connection closed early")
        except _UrlRejected:
            refreshes += 1
            if refreshes > URL_REFRESHES:
                raise DownloadError(
                    f"{entry.path}: storage refused the download even with fresh URLs."
                ) from None
            manifest.refresh(entry.page, generation)
        except (_Retryable, httpx.TransportError) as e:
            attempts += 1
            if attempts >= FILE_ATTEMPTS:
                reason = str(e) if isinstance(e, _Retryable) else type(e).__name__
                raise DownloadError(
                    f"{entry.path}: failed after {attempts} attempts ({_redact(reason)})."
                ) from None
            _wait(stop, _backoff(attempts))


@dataclass
class _Plan:
    to_fetch: List[_Entry]
    skipped: List[_Entry]
    remaining_bytes: int


def _destination(out_dir: Path, path: str) -> Path:
    return out_dir.joinpath(*path.split("/"))


def _refuse_links(out_dir: Path, paths: List[str]) -> None:
    """A symlink below out_dir on a planned path would make writes land elsewhere."""
    seen = set()
    for path in paths:
        current = out_dir
        parts = path.split("/")
        for i, part in enumerate(parts):
            current = current / part
            candidates = [current]
            if i == len(parts) - 1:
                candidates.append(_part_path(current))
            for candidate in candidates:
                if candidate in seen:
                    continue
                seen.add(candidate)
                if candidate.is_symlink():
                    raise DownloadError(
                        f"{candidate} is a symlink inside the destination; remove it "
                        "or choose another --out."
                    )
            if not current.exists():
                break
            if i < len(parts) - 1 and not current.is_dir():
                raise DownloadError(f"{current} is a file where a directory is needed.")
        if current.is_dir() and current != out_dir:
            raise DownloadError(f"{current} is a directory where a file is needed.")


def _check_state(manifest: Manifest, out_dir: Path) -> None:
    """Files and .part files may only be reused for the checkpoint that wrote them."""
    state = out_dir / STATE_FILE
    if state.is_symlink() or (state.exists() and not state.is_file()):
        raise DownloadError(f"{state} is not a regular file; remove it or choose another --out.")
    if state.is_file():
        try:
            recorded = json.loads(state.read_text()).get("checkpoint_id")
        except (ValueError, AttributeError, OSError):
            recorded = None
        if recorded != manifest.checkpoint_id:
            raise DownloadError(
                f"{out_dir} holds a download of "
                f"{'another checkpoint' if recorded is None else f'checkpoint {recorded}'}, "
                f"not {manifest.checkpoint_id}; choose another --out or empty it."
            )
        return
    for path in manifest.entries:
        dest = _destination(out_dir, path)
        if dest.exists() or _part_path(dest).exists():
            raise DownloadError(
                f"{out_dir} already has checkpoint files that this command did not record "
                f"downloading for {manifest.checkpoint_id}; choose another --out or empty it."
            )


def write_state(manifest: Manifest, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = out_dir / STATE_FILE
    tmp = state.with_name(state.name + PART_SUFFIX)
    tmp.write_text(json.dumps({"checkpoint_id": manifest.checkpoint_id}) + "\n")
    os.replace(tmp, state)


def plan_download(manifest: Manifest, out_dir: Path) -> _Plan:
    if out_dir.exists() and not out_dir.is_dir():
        raise DownloadError(f"{out_dir} exists and is not a directory.")
    _refuse_links(out_dir, list(manifest.entries))
    _check_state(manifest, out_dir)
    to_fetch, skipped, remaining = [], [], 0
    for path in sorted(manifest.entries):
        entry = manifest.entries[path]
        dest = _destination(out_dir, path)
        part = _part_path(dest)
        if dest.is_file() and dest.stat().st_size == entry.size:
            skipped.append(entry)
            continue
        have = part.stat().st_size if part.is_file() else 0
        remaining += entry.size - have if have <= entry.size else entry.size
        to_fetch.append(entry)
    return _Plan(to_fetch=to_fetch, skipped=skipped, remaining_bytes=remaining)


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


class _Progress:
    """One overall bar plus a line per file in flight."""

    def __init__(self, ui: Console, total: int, files: int, already: int) -> None:
        self.files = files
        self.done = 0
        self.progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=ui,
            transient=False,
        )
        self.overall = self.progress.add_task(self._label(), total=total, completed=already)

    def _label(self) -> str:
        return f"{self.done}/{self.files} files"

    def __enter__(self) -> "_Progress":
        self.progress.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.progress.__exit__(*exc)

    def start_file(self, path: str, size: int) -> TaskID:
        return self.progress.add_task(f"  {escape(path)}", total=size)

    def advance(self, task: TaskID, n: int) -> None:
        self.progress.advance(task, n)
        self.progress.advance(self.overall, n)

    def finish_file(self, task: TaskID, ok: bool) -> None:
        self.progress.remove_task(task)
        if ok:
            self.done += 1
            self.progress.update(self.overall, description=self._label())


def _storage_client() -> httpx.Client:
    # No Authorization header: the URL's signature is the credential.
    return httpx.Client(
        headers={"User-Agent": default_user_agent(), "Accept-Encoding": "identity"},
        follow_redirects=False,
        timeout=httpx.Timeout(60.0, connect=10.0),
    )


def run_transfers(
    manifest: Manifest,
    plan: _Plan,
    out_dir: Path,
    concurrency: int,
    ui: Console,
    storage: Optional[httpx.Client] = None,
) -> int:
    """Download the planned files, `trainer/.metadata` strictly last."""
    marker = next((e for e in plan.to_fetch if e.path == MARKER_PATH), None)
    rest = [e for e in plan.to_fetch if e is not marker]
    marker_entry = manifest.entries.get(MARKER_PATH)
    marker_dest = _destination(out_dir, MARKER_PATH)
    if rest and marker is None and marker_entry is not None:
        # A complete-looking marker over an incomplete copy: park it until the end.
        os.replace(marker_dest, _part_path(marker_dest))
        marker = marker_entry
    elif rest and marker is not None and marker_dest.is_file():
        # A wrong-size marker is replaced anyway; it must not sit beside partial shards.
        marker_dest.unlink()

    owns_storage = storage is None
    client = storage or _storage_client()
    stop = threading.Event()
    manifest.stop = stop
    total = sum(e.size for e in plan.to_fetch) + (
        marker.size if marker is not None and marker not in plan.to_fetch else 0
    )
    transferred = 0
    lock = threading.Lock()
    httpx_logger = logging.getLogger("httpx")
    previous_level = httpx_logger.level
    httpx_logger.setLevel(logging.WARNING)

    def one(entry: _Entry, progress: _Progress) -> None:
        nonlocal transferred
        task = progress.start_file(entry.path, entry.size)
        ok = False
        try:
            n = download_file(
                client,
                manifest,
                entry,
                _destination(out_dir, entry.path),
                stop,
                lambda k: progress.advance(task, k),
            )
            with lock:
                transferred += n
            ok = True
        finally:
            progress.finish_file(task, ok)

    try:
        with _Progress(ui, total, len(rest) + (marker is not None), 0) as progress:
            pool = ThreadPoolExecutor(max_workers=concurrency)
            try:
                futures = [pool.submit(one, entry, progress) for entry in rest]
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stop.set()
                raise
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            if marker is not None:
                one(marker, progress)
    finally:
        httpx_logger.setLevel(previous_level)
        manifest.stop = None
        if owns_storage:
            client.close()
    return transferred


def _resolve_checkpoint(
    rl: RLClient, run_id: str, step: Optional[int], ui: Console
) -> RLCheckpoint:
    try:
        checkpoints = rl.list_checkpoints(run_id)
    except APIError as e:
        raise DownloadError(_redact(str(e))) from None
    if step is not None:
        match = next((cp for cp in checkpoints if cp.step == step), None)
        if match is None:
            steps = sorted({cp.step for cp in checkpoints})
            hint = (
                f" Available steps: {', '.join(map(str, steps[-10:]))}"
                + (" (latest 10)" if len(steps) > 10 else "")
                if steps
                else " The run has no checkpoints yet."
            )
            raise DownloadError(f"Run {run_id} has no checkpoint at step {step}.{hint}")
        if match.status != "READY":
            raise DownloadError(
                f"The checkpoint at step {step} is {match.status}, not READY; try again once it is."
            )
        return match
    ready = [cp for cp in checkpoints if cp.status == "READY"]
    if not ready:
        raise DownloadError(f"Run {run_id} has no READY checkpoint to download.")
    latest = max(ready, key=lambda cp: cp.step)
    ui.print(f"No --step given; downloading the latest ready checkpoint, step {latest.step}.")
    return latest


def _count(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def _step_from_id(checkpoint_id: str) -> Optional[int]:
    match = re.search(r"-step_(\d+)$", checkpoint_id)
    return int(match.group(1)) if match else None


def download_checkpoint_command(
    run_id: str = typer.Argument(..., help="Run ID the checkpoint belongs to"),
    step: Optional[int] = typer.Option(
        None, "--step", "-s", min=0, help="Checkpoint step (defaults to the latest READY step)"
    ),
    checkpoint_id: Optional[str] = typer.Option(
        None,
        "--checkpoint-id",
        help="Checkpoint ID from `prime train checkpoints <run_id>`, instead of --step",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Destination directory (default: ./<run_id>/step_<N>)",
        file_okay=False,
    ),
    concurrency: int = typer.Option(
        DEFAULT_CONCURRENCY,
        "--concurrency",
        "-c",
        min=1,
        max=MAX_CONCURRENCY,
        help="Files downloaded in parallel",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help=f"Skip the confirmation above {decimal(CONFIRM_THRESHOLD_BYTES)}"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Download a checkpoint's files to a local directory.

    Full-finetune checkpoints are raw torch DCP shards, loadable with prime-rl;
    converting them to Hugging Face format is not included. Files land at
    their paths inside the step directory; `trainer/.metadata` is written last,
    so a partial copy never looks complete. Interrupted downloads resume:
    rerun the same command.

    Example:

        prime train checkpoints download <run_id> --step 100

        prime train checkpoints download <run_id> --out ./ckpt -y -o json
    """
    validate_output_format(output, console)
    json_mode = output == "json"
    ui = get_console(stderr=True) if json_mode else console

    if step is not None and checkpoint_id:
        ui.print("[red]Error:[/red] Pass --step or --checkpoint-id, not both.")
        raise typer.Exit(1)

    started = False
    try:
        rl = RLClient(APIClient())
        if checkpoint_id is None:
            resolved = _resolve_checkpoint(rl, run_id, step, ui)
            checkpoint_id, step = resolved.id, resolved.step

        manifest = Manifest(rl, checkpoint_id)
        first = manifest.load()
        if first.run_id is not None and first.run_id != run_id:
            raise DownloadError(f"Checkpoint {checkpoint_id} does not belong to run {run_id}.")
        if step is None:
            step = first.step if first.step is not None else _step_from_id(checkpoint_id)
        if step is not None and first.step is not None and first.step != step:
            raise DownloadError(f"Checkpoint {checkpoint_id} is step {first.step}, not {step}.")

        out_dir = out or Path(run_id) / (f"step_{step}" if step is not None else checkpoint_id)
        plan = plan_download(manifest, out_dir)

        label = escape(str(out_dir))
        ui.print(
            f"Checkpoint {escape(checkpoint_id)}: {_count(first.file_count)}, "
            f"{decimal(first.total_size)} -> {label}"
        )
        if plan.skipped:
            ui.print(
                f"{_count(len(plan.skipped))} already present; "
                f"{decimal(plan.remaining_bytes)} left to download."
            )

        if plan.remaining_bytes > 0:
            free = _free_bytes(out_dir)
            if plan.remaining_bytes > free:
                raise DownloadError(
                    f"Not enough disk space: {decimal(plan.remaining_bytes)} needed, "
                    f"{decimal(free)} free at {out_dir}."
                )
            if plan.remaining_bytes > CONFIRM_THRESHOLD_BYTES and not yes:
                if not sys.stdin.isatty():
                    raise DownloadError(
                        f"This downloads {decimal(plan.remaining_bytes)}; pass --yes to confirm "
                        "when not running interactively."
                    )
                if not confirm_or_skip(
                    f"Download {_count(len(plan.to_fetch))} ({decimal(plan.remaining_bytes)})?",
                    yes,
                    default=True,
                    err=json_mode,
                ):
                    ui.print("Cancelled.")
                    raise typer.Exit(1)

        write_state(manifest, out_dir)
        transferred = 0
        if plan.to_fetch:
            started = True
            transferred = run_transfers(manifest, plan, out_dir, concurrency, ui)
    except KeyboardInterrupt:
        ui.print(
            "\n[yellow]Interrupted.[/yellow] Partial files are kept; rerun the same command "
            "to resume."
        )
        raise typer.Exit(130)
    except DownloadError as e:
        ui.print(f"[red]Error:[/red] {escape(str(e))}")
        if started:
            ui.print("[dim]Partial files are kept; rerun the same command to resume.[/dim]")
        raise typer.Exit(1)
    except APIError as e:
        ui.print(f"[red]Error:[/red] {escape(_redact(str(e)))}")
        raise typer.Exit(1)
    except OSError as e:
        ui.print(f"[red]Error:[/red] {escape(_redact(str(e)))}")
        raise typer.Exit(1)

    result = {
        "checkpoint_id": checkpoint_id,
        "run_id": run_id,
        "step": step,
        "out_dir": str(out_dir),
        "file_count": first.file_count,
        "total_size": first.total_size,
        "downloaded_files": len(plan.to_fetch),
        "skipped_files": len(plan.skipped),
        "downloaded_bytes": transferred,
    }
    if json_mode:
        output_data_as_json(result, console)
        return
    console.print(
        f"[green]✓[/green] Downloaded {_count(len(plan.to_fetch))} "
        f"({decimal(transferred)}) to {label}"
        + (f"; {_count(len(plan.skipped))} already present." if plan.skipped else ".")
    )

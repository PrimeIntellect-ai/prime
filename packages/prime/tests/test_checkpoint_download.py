"""`prime train checkpoints download` against a mocked API and object store."""

import json
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from prime_cli.commands import checkpoint_download as cd
from prime_cli.core.client import APIClient
from prime_cli.main import app
from typer.testing import CliRunner

API = "https://api.test"
STORAGE = "https://storage.test"
RUN_ID = "cmrun123"
API_KEY = "sk-secret-api-key"
NOW = datetime(2026, 12, 10, tzinfo=timezone.utc).isoformat()

runner = CliRunner()
REAL_WAIT = cd._wait


def _files(n_shards: int = 3) -> Dict[str, bytes]:
    files = {f"trainer/__{i}_0.distcp": bytes([65 + i]) * (1000 + i) for i in range(n_shards)}
    files["trainer/.metadata"] = b"M" * 50
    files["trainer/empty"] = b""
    return files


class FakePlatform:
    """The checkpoints listing, the download route and the object store."""

    def __init__(self, files: Dict[str, bytes], step: int = 150) -> None:
        self.files = files
        self.step = step
        self.checkpoints = [
            {"step": 100, "status": "READY"},
            {"step": step, "status": "READY"},
            {"step": 200, "status": "UPLOADING"},
        ]
        self.page_size = 2
        self.generation = 0
        self.expired_generations: set[int] = set()
        self.download_errors: List[int] = []
        self.storage_errors: Dict[str, List[int]] = {}
        self.ignore_range = False
        self.shared = False
        self.paths: Optional[List[str]] = None
        self.expires_at: Optional[str] = None
        self.page_calls: List[int] = []
        self.storage_calls: List[httpx.Request] = []
        self.interrupt_on: Optional[str] = None
        # Page requests after this many are served URLs of the next generation.
        self.reissue_after: Optional[int] = None
        self.lock = threading.Lock()

    @property
    def checkpoint_id(self) -> str:
        return f"{RUN_ID}-step_{self.step}"

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "storage.test":
            return self._storage(request)
        path = request.url.path
        if path == f"/api/v1/rft/runs/{RUN_ID}/checkpoints":
            return httpx.Response(
                200,
                json={
                    "checkpoints": [
                        {
                            "id": f"{RUN_ID}-step_{cp['step']}",
                            "rftRunId": RUN_ID,
                            "step": cp["step"],
                            "storageUrl": "s3://bucket/x",
                            "status": cp["status"],
                            "createdAt": NOW,
                        }
                        for cp in self.checkpoints
                    ]
                },
            )
        match = re.fullmatch(r"/api/v1/rft/checkpoints/([^/]+)/download", path)
        if match:
            return self._download_page(match.group(1), request)
        return httpx.Response(404, json={"detail": "Not Found"})

    def _download_page(self, checkpoint_id: str, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {API_KEY}"
        if self.download_errors:
            code = self.download_errors.pop(0)
            return httpx.Response(code, json={"detail": f"error {code}"})
        offset = int(request.url.params["offset"])
        assert request.url.params["limit"] == "1000"
        with self.lock:
            self.page_calls.append(offset)
            if self.reissue_after is not None and len(self.page_calls) > self.reissue_after:
                self.generation = 1
        paths = self.paths if self.paths is not None else sorted(self.files)
        size = len(paths) if self.shared else self.page_size
        chunk = paths[offset : offset + size]
        next_offset = offset + size if offset + size < len(paths) else None
        return httpx.Response(
            200,
            json={
                "checkpoint_id": checkpoint_id,
                "run_id": None if self.shared else RUN_ID,
                "step": None if self.shared else self.step,
                "files": [
                    {
                        "filename": p.rsplit("/", 1)[-1],
                        "path": p,
                        "url": f"{STORAGE}/{p}?X-Amz-Signature=sig{self.generation}",
                        "size": len(self.files.get(p, b"")),
                    }
                    for p in chunk
                ],
                "total_size": sum(len(self.files.get(p, b"")) for p in paths),
                "file_count": len(paths),
                "offset": offset,
                "next_offset": next_offset,
                "expires_at": None if self.shared else self.expires_at,
            },
        )

    def _storage(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            self.storage_calls.append(request)
        assert "authorization" not in request.headers
        path = request.url.path.lstrip("/")
        generation = int(parse_qs(urlparse(str(request.url)).query)["X-Amz-Signature"][0][3:])
        if generation in self.expired_generations:
            return httpx.Response(403, text="<Error>Request has expired</Error>")
        errors = self.storage_errors.get(path)
        if errors:
            return httpx.Response(errors.pop(0))
        body = self.files[path]
        if path == self.interrupt_on:

            def stream():
                yield body[: len(body) // 2]
                raise KeyboardInterrupt

            return httpx.Response(200, content=stream())
        range_header = request.headers.get("range")
        if range_header and not self.ignore_range:
            start = int(re.fullmatch(r"bytes=(\d+)-", range_header).group(1))
            if start >= len(body):
                return httpx.Response(416)
            return httpx.Response(
                206,
                content=body[start:],
                headers={"Content-Range": f"bytes {start}-{len(body) - 1}/{len(body)}"},
            )
        return httpx.Response(200, content=body)

    def storage_paths(self) -> List[str]:
        return [r.url.path.lstrip("/") for r in self.storage_calls]


@pytest.fixture
def platform(monkeypatch, tmp_path):
    fake = FakePlatform(_files())
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRIME_API_KEY", API_KEY)
    monkeypatch.setenv("PRIME_API_BASE_URL", API)
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.delenv("PRIME_TEAM_ID", raising=False)
    monkeypatch.setattr(cd.time, "sleep", lambda _: None)
    waits = []

    def no_wait(stop, seconds):
        waits.append(seconds)
        if stop is not None and stop.is_set():
            raise cd._Interrupted

    monkeypatch.setattr(cd, "_wait", no_wait)

    original_init = APIClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(lambda r: fake.handle(r)), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)
    real_storage_client = cd._storage_client

    def storage_client():
        client = real_storage_client()
        client._transport = httpx.MockTransport(lambda r: fake.handle(r))
        return client

    monkeypatch.setattr(cd, "_storage_client", storage_client)
    return fake


def _run(*args: str):
    return runner.invoke(app, ["train", "checkpoints", *args], catch_exceptions=False)


def _assert_no_secrets(text: str) -> None:
    assert "X-Amz-Signature" not in text
    assert STORAGE not in text
    assert API_KEY not in text


def _tree(root: Path) -> Dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and p.name != cd.STATE_FILE
    }


def _seed(platform: FakePlatform, checkpoint_id: Optional[str] = None) -> Path:
    """A destination this command already started downloading into."""
    out = Path(RUN_ID) / "step_150"
    (out / "trainer").mkdir(parents=True)
    state = {"checkpoint_id": checkpoint_id or platform.checkpoint_id}
    (out / cd.STATE_FILE).write_text(json.dumps(state))
    return out


def test_downloads_every_page_with_marker_last(platform):
    result = _run("download", RUN_ID, "--step", "150", "-o", "json")

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data == {
        "checkpoint_id": f"{RUN_ID}-step_150",
        "run_id": RUN_ID,
        "step": 150,
        "out_dir": str(Path(RUN_ID) / "step_150"),
        "file_count": 5,
        "total_size": sum(len(b) for b in platform.files.values()),
        "downloaded_files": 5,
        "skipped_files": 0,
        "downloaded_bytes": sum(len(b) for b in platform.files.values()),
    }
    assert platform.page_calls == [0, 2, 4]
    assert _tree(Path(RUN_ID) / "step_150") == platform.files
    assert platform.storage_paths()[-1] == "trainer/.metadata"
    assert "trainer/empty" not in platform.storage_paths()
    assert not list(Path(RUN_ID).rglob("*.part"))
    _assert_no_secrets(result.output)


def test_defaults_to_latest_ready_step_and_says_so(platform):
    result = _run("download", RUN_ID, "--out", "ckpt")

    assert result.exit_code == 0, result.output
    assert "latest ready checkpoint, step 150" in result.output
    assert _tree(Path("ckpt")) == platform.files
    assert "Downloaded 5 files" in result.output


def test_bare_run_id_still_lists(platform):
    result = _run(RUN_ID, "-o", "json")

    assert result.exit_code == 0, result.output
    steps = [cp["step"] for cp in json.loads(result.stdout)["checkpoints"]]
    assert steps == [100, 150, 200]


def test_missing_step_lists_available_steps(platform):
    result = _run("download", RUN_ID, "--step", "7")

    assert result.exit_code == 1
    assert "no checkpoint at step 7" in result.output
    assert "100, 150, 200" in result.output
    assert platform.page_calls == []


def test_step_not_ready_is_refused(platform):
    result = _run("download", RUN_ID, "--step", "200")

    assert result.exit_code == 1
    assert "UPLOADING, not READY" in result.output
    assert platform.page_calls == []


def test_step_and_checkpoint_id_are_exclusive(platform):
    result = _run("download", RUN_ID, "--step", "1", "--checkpoint-id", "x")

    assert result.exit_code == 1
    assert "not both" in result.output


@pytest.mark.parametrize("code", [404, 409])
def test_download_route_errors(platform, code):
    platform.download_errors = [code]

    result = _run("download", RUN_ID, "--checkpoint-id", platform.checkpoint_id)

    assert result.exit_code == 1
    if code == 404:
        assert cd.NOT_FOUND_MESSAGE in result.output
        assert "error 404" not in result.output
    else:
        assert "not complete yet" in result.output
    assert not Path(RUN_ID).exists()


def test_503_is_retried(platform):
    platform.download_errors = [503, 503]

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 0, result.output
    assert _tree(Path(RUN_ID) / "step_150") == platform.files


@pytest.mark.parametrize(
    "bad",
    ["../escape", "/etc/passwd", "trainer/../../x", "trainer//x", "trainer/./x", "C:/x", "a\\b"],
)
def test_path_traversal_is_refused(platform, bad):
    platform.files = {"trainer/ok": b"ok", bad: b"evil"}
    platform.paths = sorted(platform.files)

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 1
    assert "unsafe file path" in result.output
    assert platform.storage_calls == []
    assert not Path(RUN_ID).exists()


def test_resume_skips_complete_files_and_ranges_partial_ones(platform):
    out = _seed(platform)
    (out / "trainer/__0_0.distcp").write_bytes(platform.files["trainer/__0_0.distcp"])
    shard = platform.files["trainer/__1_0.distcp"]
    (out / "trainer/__1_0.distcp.part").write_bytes(shard[:400])

    result = _run("download", RUN_ID, "--step", "150", "-o", "json")

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["skipped_files"] == 1
    assert data["downloaded_files"] == 4
    assert _tree(out) == platform.files
    by_path = {r.url.path.lstrip("/"): r for r in platform.storage_calls}
    assert "trainer/__0_0.distcp" not in by_path
    assert by_path["trainer/__1_0.distcp"].headers["range"] == "bytes=400-"
    assert "range" not in by_path["trainer/__2_0.distcp"].headers


def test_resume_restarts_when_range_is_ignored(platform):
    platform.ignore_range = True
    out = _seed(platform)
    (out / "trainer/__1_0.distcp.part").write_bytes(b"x" * 400)

    result = _run("download", RUN_ID, "--step", "150", "-o", "json")

    assert result.exit_code == 0, result.output
    assert _tree(out) == platform.files


def test_wrong_size_file_is_replaced(platform):
    out = _seed(platform)
    (out / "trainer/__0_0.distcp").write_bytes(b"stale")

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 0, result.output
    assert _tree(out) == platform.files


def test_expired_urls_are_refreshed_once_per_page(platform):
    platform.expired_generations = {0}
    platform.reissue_after = 3

    result = _run("download", RUN_ID, "--step", "150", "-c", "4")

    assert result.exit_code == 0, result.output
    assert _tree(Path(RUN_ID) / "step_150") == platform.files
    # The page holding only the zero-byte file needs no URL, so no refresh.
    assert sorted(platform.page_calls) == [0, 0, 2, 2, 4]
    _assert_no_secrets(result.output)


def test_urls_near_expiry_are_refreshed_before_starting(platform):
    soon = datetime.now(timezone.utc) + timedelta(seconds=5)
    platform.expires_at = soon.isoformat()

    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 0, result.output
    assert sorted(platform.page_calls) == [0, 0, 2, 2, 4]


def test_persistent_storage_refusal_fails_without_leaking_urls(platform):
    platform.expired_generations = {0, 1, 2, 3, 4, 5}

    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 1
    assert "refused" in result.output
    _assert_no_secrets(result.output)
    assert not (Path(RUN_ID) / "step_150/trainer/.metadata").exists()


def test_storage_errors_are_retried(platform):
    platform.storage_errors = {"trainer/__2_0.distcp": [500, 503]}

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 0, result.output
    assert _tree(Path(RUN_ID) / "step_150") == platform.files


def test_storage_404_fails_and_keeps_marker_absent(platform):
    platform.storage_errors = {"trainer/__1_0.distcp": [404]}

    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 1
    assert "trainer/__1_0.distcp: not found in storage" in result.output
    assert "rerun the same command" in result.output
    assert not (Path(RUN_ID) / "step_150/trainer/.metadata").exists()
    _assert_no_secrets(result.output)


def test_interrupt_leaves_resumable_state(platform):
    platform.interrupt_on = "trainer/__1_0.distcp"

    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 130
    assert "rerun the same command" in result.output
    out = Path(RUN_ID) / "step_150"
    assert (out / "trainer/__1_0.distcp.part").stat().st_size == 500
    assert not (out / "trainer/.metadata").exists()

    platform.interrupt_on = None
    platform.storage_calls.clear()
    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 0, result.output
    assert _tree(out) == platform.files
    resumed = next(r for r in platform.storage_calls if r.url.path.endswith("__1_0.distcp"))
    assert resumed.headers["range"] == "bytes=500-"


def test_existing_marker_is_written_last_again(platform):
    out = _seed(platform)
    for path, body in platform.files.items():
        if path != "trainer/__2_0.distcp":
            (out / path).write_bytes(body)
    seen_marker_during_shard = []
    original = platform._storage

    def storage(request):
        if request.url.path.endswith("__2_0.distcp"):
            seen_marker_during_shard.append((out / "trainer/.metadata").exists())
        return original(request)

    platform._storage = storage

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 0, result.output
    assert seen_marker_during_shard == [False]
    assert platform.storage_paths() == ["trainer/__2_0.distcp"]
    assert _tree(out) == platform.files


def test_already_complete_downloads_nothing(platform):
    out = _seed(platform)
    for path, body in platform.files.items():
        (out / path).write_bytes(body)

    result = _run("download", RUN_ID, "--step", "150", "-o", "json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["downloaded_files"] == 0
    assert platform.storage_calls == []


def test_shared_run_by_checkpoint_id(platform):
    platform.shared = True
    platform.files = {"adapter_model.safetensors": b"w" * 300, "adapter_config.json": b"{}"}

    result = _run("download", RUN_ID, "--checkpoint-id", "ckpt_row_1", "-o", "json")

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["step"] is None
    assert _tree(Path(RUN_ID) / "ckpt_row_1") == platform.files
    assert platform.page_calls == [0]


def test_checkpoint_of_another_run_is_refused(platform):
    result = _run("download", "otherrun", "--checkpoint-id", platform.checkpoint_id)

    assert result.exit_code == 1
    assert "does not belong to run otherrun" in result.output


def test_large_download_needs_yes_when_not_interactive(platform, monkeypatch):
    monkeypatch.setattr(cd, "CONFIRM_THRESHOLD_BYTES", 100)

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 1
    assert "pass --yes" in result.output
    assert platform.storage_calls == []

    result = _run("download", RUN_ID, "--step", "150", "--yes")
    assert result.exit_code == 0, result.output


def test_not_enough_disk_space(platform, monkeypatch):
    monkeypatch.setattr(cd, "_free_bytes", lambda path: 10)

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 1
    assert "Not enough disk space" in result.output
    assert platform.storage_calls == []


def test_symlink_inside_destination_is_refused(platform, tmp_path):
    out = Path(RUN_ID) / "step_150"
    out.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (out / "trainer").symlink_to(elsewhere)

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 1
    assert "symlink" in result.output
    assert list(elsewhere.iterdir()) == []


def test_safe_relative_path():
    assert cd.safe_relative_path("trainer/__0_0.distcp") == "trainer/__0_0.distcp"
    for bad in ["", "..", "a/..", "/a", "a//b", "./a", "a\x00b", "D:\\x"]:
        with pytest.raises(cd.DownloadError):
            cd.safe_relative_path(bad)


def test_destination_of_another_checkpoint_is_refused(platform):
    out = _seed(platform, checkpoint_id=f"{RUN_ID}-step_100")
    (out / "trainer/__0_0.distcp").write_bytes(platform.files["trainer/__0_0.distcp"])

    result = _run("download", RUN_ID, "--step", "150", "--out", str(out))

    assert result.exit_code == 1
    text = " ".join(result.output.split())
    assert f"checkpoint {RUN_ID}-step_100, not {RUN_ID}-step_150" in text
    assert platform.storage_calls == []


def test_unrecorded_existing_files_are_refused(platform):
    out = Path("ckpt")
    (out / "trainer").mkdir(parents=True)
    (out / "trainer/__1_0.distcp.part").write_bytes(b"x" * 10)

    result = _run("download", RUN_ID, "--step", "150", "--out", "ckpt")

    assert result.exit_code == 1
    assert "did not record" in result.output
    assert platform.storage_calls == []


def test_first_download_records_the_checkpoint(platform):
    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 0, result.output
    state = json.loads((Path(RUN_ID) / "step_150" / cd.STATE_FILE).read_text())
    assert state == {"checkpoint_id": platform.checkpoint_id}


def test_wrong_size_marker_is_hidden_during_shard_transfers(platform):
    out = _seed(platform)
    (out / "trainer/.metadata").write_bytes(b"old")
    seen_marker = []
    original = platform._storage

    def storage(request):
        if "distcp" in request.url.path:
            seen_marker.append((out / "trainer/.metadata").exists())
        return original(request)

    platform._storage = storage

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 0, result.output
    assert seen_marker == [False, False, False]
    assert platform.storage_paths()[-1] == "trainer/.metadata"
    assert _tree(out) == platform.files


def test_oversized_storage_body_is_never_written_past_the_listing(platform, monkeypatch):
    shard = "trainer/__0_0.distcp"
    listed = len(platform.files[shard])
    original = platform._storage
    written = [0]
    real_open = open

    class Tracked:
        def __init__(self, fh):
            self.fh = fh

        def write(self, data):
            written[0] += len(data)
            return self.fh.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

    def storage(request):
        if request.url.path.endswith(shard):
            return httpx.Response(200, content=iter([b"x" * listed, b"y" * 10_000_000]))
        return original(request)

    def tracking_open(path, mode="r", *args, **kwargs):
        fh = real_open(path, mode, *args, **kwargs)
        return Tracked(fh) if str(path).endswith("__0_0.distcp.part") else fh

    platform._storage = storage
    monkeypatch.setattr("builtins.open", tracking_open)

    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 1
    assert "more bytes than the listed" in result.output
    assert written[0] == listed
    assert not (Path(RUN_ID) / "step_150" / f"{shard}.part").exists()
    assert not (Path(RUN_ID) / "step_150/trainer/.metadata").exists()


def test_refresh_that_drops_a_file_fails(platform):
    platform.expired_generations = {0}
    platform.reissue_after = 3
    original = platform._download_page

    def drop_on_refresh(checkpoint_id, request):
        if len(platform.page_calls) >= 3:
            platform.paths = [p for p in sorted(platform.files) if p != "trainer/__0_0.distcp"]
        return original(checkpoint_id, request)

    platform._download_page = drop_on_refresh

    result = _run("download", RUN_ID, "--step", "150", "-c", "1")

    assert result.exit_code == 1
    assert "changed on the server" in result.output


def test_listing_that_never_ends_is_refused(platform):
    original = platform._download_page

    def endless(checkpoint_id, request):
        response = original(checkpoint_id, request)
        body = response.json()
        body["next_offset"] = body["offset"] + 2
        if body["offset"] >= 4:
            body["files"] = [
                {**f, "path": f"trainer/extra_{body['offset']}_{i}", "filename": "x"}
                for i, f in enumerate(body["files"] or [{"url": "u", "size": 0}])
            ]
        return httpx.Response(200, json=body)

    platform._download_page = endless

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 1
    assert "changed while it was read" in result.output
    assert len(platform.page_calls) < 10


def test_page_without_files_but_a_next_offset_is_refused(platform):
    original = platform._download_page

    def empty_pages(checkpoint_id, request):
        body = original(checkpoint_id, request).json()
        if body["offset"] > 0:
            body["files"] = []
            body["next_offset"] = body["offset"] + 2
        return httpx.Response(200, json=body)

    platform._download_page = empty_pages

    result = _run("download", RUN_ID, "--step", "150")

    assert result.exit_code == 1
    assert "did not advance" in result.output


def test_retry_wait_ends_as_soon_as_stop_is_set():
    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()
    started = time.monotonic()

    with pytest.raises(cd._Interrupted):
        REAL_WAIT(stop, 30)

    assert time.monotonic() - started < 5


def test_page_retries_stop_once_transfers_are_stopping():
    calls = []

    class RL:
        def get_checkpoint_download_page(self, *args, **kwargs):
            calls.append(args)
            raise AssertionError("no API call once stopping")

    manifest = cd.Manifest(RL(), "ckpt")
    manifest.stop = threading.Event()
    manifest.stop.set()

    with pytest.raises(cd._Interrupted):
        manifest.fetch_page(0)
    assert calls == []

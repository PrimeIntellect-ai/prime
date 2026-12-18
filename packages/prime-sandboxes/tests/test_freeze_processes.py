"""Unit tests for in-guest process freezing (`freeze_processes` / `unfreeze_processes`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from prime_sandboxes import (
    AsyncSandboxClient,
    CommandResponse,
    SandboxClient,
    SandboxError,
    SandboxFreezeResponse,
)
from prime_sandboxes._freeze import (
    _GUEST_FREEZE_SCRIPT,
    build_freeze_command,
    normalize_exclude_comms,
    normalize_exclude_pids,
    validate_cgroup_name,
)


def _write_fake_proc(
    proc_root: Path,
    pid: int,
    *,
    comm: str,
    ppid: int,
    cmdline: str,
    state: str = "S",
    start_time: str = "1000",
    socket_inodes: list[str] | None = None,
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    # Linux /proc/<pid>/stat: pid (comm) state ppid pgrp ... starttime (index 19 after state)
    fields = [state, str(ppid)] + ["0"] * 17 + [start_time, "0", "0"]
    (pdir / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n", encoding="utf-8")
    (pdir / "cmdline").write_bytes(cmdline.replace(" ", "\x00").encode("utf-8"))
    fd_dir = pdir / "fd"
    fd_dir.mkdir(exist_ok=True)
    for idx, inode in enumerate(socket_inodes or ()):
        os.symlink(f"socket:[{inode}]", fd_dir / str(idx + 3))


def _run_guest_script(payload: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _GUEST_FREEZE_SCRIPT, json.dumps(payload)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


class TestValidation:
    @pytest.mark.parametrize("bad", ["", "../escape", "a/b", "bad name", "-leading", "a" * 65])
    def test_validate_cgroup_name_rejects_unsafe(self, bad: str) -> None:
        with pytest.raises(ValueError):
            validate_cgroup_name(bad)

    @pytest.mark.parametrize("good", ["prime_freeze", "vf-jobs.1", "A0"])
    def test_validate_cgroup_name_accepts_safe(self, good: str) -> None:
        assert validate_cgroup_name(good) == good

    def test_normalize_exclude_pids(self) -> None:
        assert normalize_exclude_pids([10, 20, 10]) == [10, 20]
        with pytest.raises(ValueError):
            normalize_exclude_pids([0])
        with pytest.raises(ValueError):
            normalize_exclude_pids([True])  # type: ignore[list-item]

    def test_normalize_exclude_comms_merges_defaults(self) -> None:
        comms = normalize_exclude_comms(["postgres", "sandboxd"])
        assert "init" in comms
        assert "sandboxd" in comms
        assert "postgres" in comms
        assert comms.count("sandboxd") == 1

    def test_build_freeze_command_rejects_unknown_action(self) -> None:
        with pytest.raises(ValueError):
            build_freeze_command("kill")


class TestGuestScriptCgroupV2:
    def _setup_synthetic_vm(self, tmp_path: Path) -> tuple[Path, Path]:
        proc_root = tmp_path / "proc"
        cgroup_root = tmp_path / "cgroup"
        (proc_root / "net").mkdir(parents=True)
        cgroup_root.mkdir(parents=True)
        (cgroup_root / "cgroup.controllers").write_text("cpu memory pids\n", encoding="utf-8")
        (cgroup_root / "cgroup.procs").write_text("", encoding="utf-8")
        cg_dir = cgroup_root / "prime_freeze"
        cg_dir.mkdir()
        (cg_dir / "cgroup.freeze").write_text("0\n", encoding="utf-8")
        (cg_dir / "cgroup.procs").write_text("", encoding="utf-8")
        (cg_dir / "cgroup.events").write_text("populated 1\nfrozen 1\n", encoding="utf-8")

        # Infra + relay + harness (connected to relay) + baseline daemon + background job
        _write_fake_proc(proc_root, 1, comm="init", ppid=0, cmdline="/init")
        _write_fake_proc(proc_root, 2, comm="kthreadd", ppid=0, cmdline="")
        _write_fake_proc(proc_root, 100, comm="sandboxd", ppid=1, cmdline="/mnt/sandboxd/sandboxd")
        _write_fake_proc(proc_root, 150, comm="postgres", ppid=1, cmdline="/usr/bin/postgres")
        # In-box interception relay listening on 127.0.0.1:41234 (0xA112)
        _write_fake_proc(
            proc_root,
            200,
            comm="python3",
            ppid=100,
            cmdline="python3 /tmp/vf-relay/r1/server.py",
            socket_inodes=["50001"],
        )
        # Harness launcher (`uv`) -> `claude` holding established socket to relay port 0xA112
        _write_fake_proc(proc_root, 300, comm="uv", ppid=100, cmdline="uv run harness.py")
        _write_fake_proc(
            proc_root,
            301,
            comm="claude",
            ppid=300,
            cmdline="claude --headless",
            socket_inodes=["50002"],
        )
        # Agent-spawned background training job + worker
        _write_fake_proc(proc_root, 400, comm="python3", ppid=1, cmdline="python3 train.py")
        _write_fake_proc(
            proc_root, 401, comm="python3", ppid=400, cmdline="python3 train.py --worker"
        )
        # Helper's own simulated PID + bash wrapper
        _write_fake_proc(proc_root, 900, comm="bash", ppid=100, cmdline="/bin/bash -c python3")
        _write_fake_proc(proc_root, 901, comm="python3", ppid=900, cmdline="python3 -c freeze")

        # /proc/net/tcp: relay LISTEN on 127.0.0.1:A112 (inode 50001),
        # claude ESTAB to 127.0.0.1:A112 (inode 50002).
        tcp_table = (
            "  sl  local_address rem_address st tx_queue rx_queue tr tm retrnsmt uid to inode\n"
            "   0: 0100007F:A112 00000000:0000 0A 00:00 00:00 00 0 0 50001 1 0\n"
            "   1: 0100007F:C350 0100007F:A112 01 00:00 00:00 00 0 0 50002 1 0\n"
        )
        (proc_root / "net" / "tcp").write_text(tcp_table, encoding="utf-8")
        return proc_root, cgroup_root

    def test_freeze_protects_infra_relay_harness_and_baseline_freezes_bg_jobs(
        self, tmp_path: Path
    ) -> None:
        proc_root, cgroup_root = self._setup_synthetic_vm(tmp_path)
        base = {
            "cgroup": "prime_freeze",
            "proc_root": str(proc_root),
            "cgroup_root": str(cgroup_root),
            "exclude_pids": [150],  # baseline postgres
            "exclude_comms": ["init", "sandboxd", "sshd", "frpc"],
            "exclude_substrings": [],
            "protect_relay": True,
            "self_pid": 901,
        }

        status_before = _run_guest_script({**base, "action": "status"})
        assert status_before == {"frozen": False, "method": "cgroup_v2", "process_count": 2}

        frozen = _run_guest_script({**base, "action": "freeze"})
        assert frozen == {"frozen": True, "method": "cgroup_v2", "process_count": 2}

        cg_dir = cgroup_root / "prime_freeze"
        assert (cg_dir / "cgroup.freeze").read_text(encoding="utf-8").strip() == "1"
        migrated = [
            int(line)
            for line in (cg_dir / "cgroup.procs").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Only the two background job PIDs (400, 401) were frozen; harness (300, 301),
        # relay (200), baseline postgres (150), sandboxd (100), and self (900, 901) were spared.
        assert migrated == [400, 401]

        unfrozen = _run_guest_script({**base, "action": "unfreeze"})
        assert unfrozen == {"frozen": False, "method": "cgroup_v2", "process_count": 2}
        assert (cg_dir / "cgroup.freeze").read_text(encoding="utf-8").strip() == "0"
        restored = [
            int(line)
            for line in (cgroup_root / "cgroup.procs").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert restored == [400, 401]

    def test_freeze_noop_when_no_background_jobs(self, tmp_path: Path) -> None:
        proc_root, cgroup_root = self._setup_synthetic_vm(tmp_path)
        # Exclude the two job PIDs too -> zero candidates
        res = _run_guest_script(
            {
                "action": "freeze",
                "cgroup": "prime_freeze",
                "proc_root": str(proc_root),
                "cgroup_root": str(cgroup_root),
                "exclude_pids": [150, 400, 401],
                "exclude_comms": ["init", "sandboxd", "sshd", "frpc"],
                "protect_relay": True,
                "self_pid": 901,
            }
        )
        assert res == {"frozen": False, "method": "cgroup_v2", "process_count": 0}
        assert (cgroup_root / "prime_freeze" / "cgroup.freeze").read_text(
            encoding="utf-8"
        ).strip() == "0"

    def test_snapshot_pids(self, tmp_path: Path) -> None:
        proc_root, cgroup_root = self._setup_synthetic_vm(tmp_path)
        res = _run_guest_script(
            {
                "action": "snapshot_pids",
                "cgroup": "prime_freeze",
                "proc_root": str(proc_root),
                "cgroup_root": str(cgroup_root),
                "self_pid": 901,
            }
        )
        assert 150 in res["pids"]
        assert 200 in res["pids"]
        assert 901 not in res["pids"]
        assert 2 not in res["pids"]  # kernel thread excluded


class TestGuestScriptSigstopFallback:
    def test_sigstop_and_sigcont_real_child_process(self, tmp_path: Path) -> None:
        # Spawn a real harmless subprocess and populate an isolated fake proc_root
        # containing ONLY that child so we never touch any unrelated host process.
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            proc_root = tmp_path / "proc"
            pdir = proc_root / str(proc.pid)
            pdir.mkdir(parents=True)
            real_stat = Path(f"/proc/{proc.pid}/stat").read_text(encoding="utf-8")
            (pdir / "stat").write_text(real_stat, encoding="utf-8")
            (pdir / "cmdline").write_bytes(b"python3\x00-c\x00sleep")

            base = {
                "cgroup": "test_fb",
                "proc_root": str(proc_root),
                "cgroup_root": str(tmp_path / "no_cgroup"),
                "state_dir": str(tmp_path),
                "exclude_pids": [],
                "exclude_comms": ["init", "sandboxd"],
                "protect_relay": False,
            }
            frozen = _run_guest_script({**base, "action": "freeze"})
            assert frozen == {"frozen": True, "method": "sigstop", "process_count": 1}
            state_txt = Path(f"/proc/{proc.pid}/stat").read_text(encoding="utf-8")
            assert ") T " in state_txt or ") t " in state_txt

            unfrozen = _run_guest_script({**base, "action": "unfreeze"})
            assert unfrozen == {"frozen": False, "method": "sigstop", "process_count": 1}
            assert not (tmp_path / ".prime-freeze-test_fb.json").exists()
        finally:
            proc.kill()
            proc.wait(timeout=5)


class TestClientMethods:
    def test_sync_client_freeze_unfreeze_status_snapshot(self) -> None:
        client = SandboxClient.__new__(SandboxClient)
        client.execute_command = MagicMock(
            side_effect=[
                CommandResponse(
                    stdout='{"frozen": true, "method": "cgroup_v2", "process_count": 3}\n',
                    stderr="",
                    exit_code=0,
                ),
                CommandResponse(
                    stdout='{"frozen": true, "method": "cgroup_v2", "process_count": 3}\n',
                    stderr="",
                    exit_code=0,
                ),
                CommandResponse(
                    stdout='{"frozen": false, "method": "cgroup_v2", "process_count": 3}\n',
                    stderr="",
                    exit_code=0,
                ),
                CommandResponse(
                    stdout='{"pids": [1, 100, 200], "process_count": 3}\n',
                    stderr="",
                    exit_code=0,
                ),
            ]
        )

        f = client.freeze_processes("sbx-1", exclude_pids=[150])
        assert f == SandboxFreezeResponse(
            sandbox_id="sbx-1",
            frozen=True,
            cgroup="prime_freeze",
            method="cgroup_v2",
            process_count=3,
        )
        s = client.get_freeze_status("sbx-1")
        assert s.frozen is True and s.process_count == 3
        u = client.unfreeze_processes("sbx-1")
        assert u.frozen is False and u.process_count == 3
        pids = client.snapshot_process_ids("sbx-1")
        assert pids == [1, 100, 200]
        assert all(call.kwargs["user"] == "root" for call in client.execute_command.call_args_list)

    @pytest.mark.asyncio
    async def test_async_client_freeze_unfreeze_and_error(self) -> None:
        client = AsyncSandboxClient.__new__(AsyncSandboxClient)
        client.execute_command = AsyncMock(
            side_effect=[
                CommandResponse(
                    stdout='{"frozen": true, "method": "cgroup_v2", "process_count": 1}\n',
                    stderr="",
                    exit_code=0,
                ),
                CommandResponse(
                    stdout='{"frozen": false, "method": "cgroup_v2", "process_count": 1}\n',
                    stderr="",
                    exit_code=0,
                ),
                CommandResponse(stdout="", stderr="permission denied", exit_code=1),
            ]
        )

        f = await client.freeze_processes("sbx-2", cgroup="vf_jobs")
        assert f.frozen is True and f.cgroup == "vf_jobs" and f.process_count == 1
        u = await client.unfreeze_processes("sbx-2", cgroup="vf_jobs")
        assert u.frozen is False
        with pytest.raises(SandboxError, match="permission denied"):
            await client.get_freeze_status("sbx-2")

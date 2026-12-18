"""In-guest process freezing helpers for Prime microVM sandboxes.

Uses Linux cgroup v2 (`cgroup.freeze`) when available — giving atomic, race-free
freezing of background workload processes (including their forked children and
threads) without disturbing `SIGSTOP`/`SIGCONT` job control or snapshotting VM
memory. Falls back to PID-start-time-verified `SIGSTOP`/`SIGCONT` on runtimes
without writable cgroup v2 controllers.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Iterable, Optional, Sequence

from .exceptions import SandboxError
from .models import CommandResponse, SandboxFreezeResponse

DEFAULT_FREEZE_CGROUP = "prime_freeze"
DEFAULT_EXCLUDE_COMMS = ("init", "sandboxd", "sshd", "frpc")
_RELAY_CMDLINE_MARKER = "/tmp/vf-relay"
_CGROUP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# Self-contained stdlib-only guest script executed via `python3 -c <script> <json>`.
_GUEST_FREEZE_SCRIPT = r"""
import json, os, signal, sys, time

cfg = json.loads(sys.argv[1])
action = cfg["action"]
cgroup = cfg["cgroup"]
proc_root = cfg.get("proc_root", "/proc")
cgroup_root = cfg.get("cgroup_root", "/sys/fs/cgroup")
state_dir = cfg.get("state_dir", "/tmp")
exclude_pids = set(int(p) for p in cfg.get("exclude_pids", ()))
exclude_comms = set(cfg.get("exclude_comms", ()))
exclude_substrings = list(cfg.get("exclude_substrings", ()))
protect_relay = bool(cfg.get("protect_relay", True))
self_pid = int(cfg.get("self_pid", os.getpid()))


def scan_procs():
    procs = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return procs
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        pdir = os.path.join(proc_root, name)
        try:
            with open(os.path.join(pdir, "stat"), "r", encoding="utf-8", errors="replace") as f:
                stat_txt = f.read()
            lparen = stat_txt.find("(")
            rparen = stat_txt.rfind(")")
            if lparen < 0 or rparen < 0:
                continue
            comm = stat_txt[lparen + 1 : rparen]
            rest = stat_txt[rparen + 2 :].split()
            if len(rest) < 20:
                continue
            state = rest[0]
            ppid = int(rest[1])
            start_time = rest[19]
            with open(os.path.join(pdir, "cmdline"), "rb") as f:
                raw_cmd = f.read()
            cmdline = raw_cmd.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if pid == 2 or ppid == 2 or not cmdline or state == "Z":
            continue
        procs[pid] = {
            "comm": comm,
            "ppid": ppid,
            "state": state,
            "start_time": start_time,
            "cmdline": cmdline,
        }
    return procs


def pid_socket_inodes(pid):
    inodes = set()
    fd_dir = os.path.join(proc_root, str(pid), "fd")
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        return inodes
    for fd in fds:
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if target.startswith("socket:[") and target.endswith("]"):
            inodes.add(target[8:-1])
    return inodes


def relay_client_pids(procs, relay_pids):
    if not relay_pids:
        return set()
    relay_inodes = set()
    for rpid in relay_pids:
        relay_inodes.update(pid_socket_inodes(rpid))
    if not relay_inodes:
        return set()
    listen_ports = set()
    established_inodes = set()
    loopback_addrs = {
        "0100007F",
        "00000000000000000000000001000000",
        "0000000000000000FFFF00000100007F",
    }
    tcp_rows = []
    for fname in ("net/tcp", "net/tcp6"):
        fpath = os.path.join(proc_root, fname)
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10:
                continue
            local_addr, local_port = parts[1].split(":", 1)
            rem_addr, rem_port = parts[2].split(":", 1)
            st = parts[3]
            inode = parts[9]
            tcp_rows.append((
                local_addr.upper(),
                local_port.upper(),
                rem_addr.upper(),
                rem_port.upper(),
                st.upper(),
                inode,
            ))
            if st.upper() == "0A" and inode in relay_inodes:
                listen_ports.add(local_port.upper())
    if not listen_ports:
        return set()
    for _la, _lp, ra, rp, st, inode in tcp_rows:
        if st == "01" and rp in listen_ports and ra in loopback_addrs:
            established_inodes.add(inode)
    if not established_inodes:
        return set()
    clients = set()
    for pid in procs:
        if pid in relay_pids:
            continue
        if pid_socket_inodes(pid) & established_inodes:
            clients.add(pid)
    return clients


def compute_protected(procs):
    protected = {1, self_pid}
    protected.update(exclude_pids)
    relay_pids = set()
    for pid, info in procs.items():
        if info["comm"] in exclude_comms:
            protected.add(pid)
        cmd = info["cmdline"]
        if any(sub in cmd for sub in exclude_substrings):
            protected.add(pid)
        if protect_relay and "/tmp/vf-relay" in cmd:
            protected.add(pid)
            relay_pids.add(pid)
    if protect_relay and relay_pids:
        protected.update(relay_client_pids(procs, relay_pids))
    # Close over ancestors so wrappers (`uv`, `sh`, `sandboxd`) are never frozen.
    closed = set(protected)
    for pid in list(protected):
        cur = pid
        seen = set()
        while cur in procs and cur not in seen:
            seen.add(cur)
            ppid = procs[cur]["ppid"]
            if ppid <= 1:
                break
            closed.add(ppid)
            cur = ppid
    return closed


def cgroup_dir():
    return os.path.join(cgroup_root, cgroup)


def has_cgroup_v2():
    if not os.path.isfile(os.path.join(cgroup_root, "cgroup.controllers")):
        return False
    cg = cgroup_dir()
    try:
        os.makedirs(cg, exist_ok=True)
    except OSError:
        return False
    return os.path.exists(os.path.join(cg, "cgroup.freeze"))


def read_cgroup_procs(cg):
    out = []
    try:
        with open(os.path.join(cg, "cgroup.procs"), "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.isdigit():
                    out.append(int(s))
    except OSError:
        pass
    return out


def state_path():
    return os.path.join(state_dir, f".prime-freeze-{cgroup}.json")


procs = scan_procs()
protected = compute_protected(procs)
candidates = sorted(p for p in procs if p not in protected)

if action == "snapshot_pids":
    # Exclude self + its shell wrapper ancestors so callers get durable baseline PIDs.
    self_chain = {self_pid}
    cur = self_pid
    while cur in procs:
        ppid = procs[cur]["ppid"]
        if ppid <= 1 or ppid in self_chain:
            break
        self_chain.add(ppid)
        cur = ppid
    # Keep sandboxd / init in baseline; drop only self + immediate command shells.
    baseline = sorted(p for p in procs if p != self_pid)
    print(json.dumps({"pids": baseline, "process_count": len(baseline)}))
    sys.exit(0)

if has_cgroup_v2():
    cg = cgroup_dir()
    freeze_file = os.path.join(cg, "cgroup.freeze")
    procs_file = os.path.join(cg, "cgroup.procs")
    events_file = os.path.join(cg, "cgroup.events")
    root_procs = os.path.join(cgroup_root, "cgroup.procs")
    if action == "freeze":
        if not candidates:
            try:
                with open(freeze_file, "w", encoding="utf-8") as f:
                    f.write("0\n")
            except OSError:
                pass
            print(json.dumps({"frozen": False, "method": "cgroup_v2", "process_count": 0}))
            sys.exit(0)
        for pid in candidates:
            try:
                with open(procs_file, "a", encoding="utf-8") as f:
                    f.write(f"{pid}\n")
            except OSError:
                pass
        with open(freeze_file, "w", encoding="utf-8") as f:
            f.write("1\n")
        if os.path.exists(events_file):
            deadline = time.monotonic() + 0.05
            while time.monotonic() < deadline:
                try:
                    with open(events_file, "r", encoding="utf-8") as f:
                        if "frozen 1" in f.read():
                            break
                except OSError:
                    break
                time.sleep(0.005)
        live = [p for p in read_cgroup_procs(cg) if p not in protected]
        count = len(live) if live else len(candidates)
        print(json.dumps({"frozen": True, "method": "cgroup_v2", "process_count": count}))
    elif action == "unfreeze":
        live = read_cgroup_procs(cg)
        try:
            with open(freeze_file, "w", encoding="utf-8") as f:
                f.write("0\n")
        except OSError:
            pass
        for pid in live:
            try:
                with open(root_procs, "a", encoding="utf-8") as f:
                    f.write(f"{pid}\n")
            except OSError:
                pass
        print(json.dumps({"frozen": False, "method": "cgroup_v2", "process_count": len(live)}))
    elif action == "status":
        is_frozen = False
        try:
            with open(freeze_file, "r", encoding="utf-8") as f:
                is_frozen = f.read().strip() == "1"
        except OSError:
            pass
        print(
            json.dumps(
                {"frozen": is_frozen, "method": "cgroup_v2", "process_count": len(candidates)}
            )
        )
    else:
        raise SystemExit(f"unknown action: {action}")
else:
    sp = state_path()
    if action == "freeze":
        stopped = []
        for pid in candidates:
            try:
                os.kill(pid, signal.SIGSTOP)
                stopped.append([pid, procs[pid]["start_time"]])
            except OSError:
                pass
        if stopped:
            with open(sp, "w", encoding="utf-8") as f:
                json.dump(stopped, f)
        print(
            json.dumps(
                {"frozen": bool(stopped), "method": "sigstop", "process_count": len(stopped)}
            )
        )
    elif action == "unfreeze":
        resumed = 0
        if os.path.exists(sp):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    saved = json.load(f)
            except (OSError, ValueError):
                saved = []
            for pid, st in saved:
                info = procs.get(int(pid))
                if info is not None and info["start_time"] == st:
                    try:
                        os.kill(int(pid), signal.SIGCONT)
                        resumed += 1
                    except OSError:
                        pass
            try:
                os.remove(sp)
            except OSError:
                pass
        print(json.dumps({"frozen": False, "method": "sigstop", "process_count": resumed}))
    elif action == "status":
        print(
            json.dumps(
                {
                    "frozen": os.path.exists(sp),
                    "method": "sigstop",
                    "process_count": len(candidates),
                }
            )
        )
    else:
        raise SystemExit(f"unknown action: {action}")
""".strip()


def validate_cgroup_name(cgroup: str) -> str:
    """Ensure `cgroup` is a safe single-segment cgroup name."""
    if not isinstance(cgroup, str) or not _CGROUP_NAME_RE.match(cgroup):
        raise ValueError(f"cgroup must match {_CGROUP_NAME_RE.pattern!r}, got {cgroup!r}")
    return cgroup


def normalize_exclude_pids(exclude_pids: Optional[Sequence[int]]) -> list[int]:
    """Validate and deduplicate caller-provided excluded PIDs."""
    if not exclude_pids:
        return []
    out: list[int] = []
    seen: set[int] = set()
    for pid in exclude_pids:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError(f"exclude_pids entries must be positive ints, got {pid!r}")
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def normalize_exclude_comms(exclude_comms: Optional[Iterable[str]]) -> list[str]:
    """Merge default protected process names with caller-supplied exclusions."""
    merged = list(DEFAULT_EXCLUDE_COMMS)
    if exclude_comms:
        for name in exclude_comms:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"exclude_comms entries must be non-empty strings, got {name!r}")
            if name not in merged:
                merged.append(name)
    return merged


def build_freeze_command(
    action: str,
    *,
    cgroup: str = DEFAULT_FREEZE_CGROUP,
    exclude_pids: Optional[Sequence[int]] = None,
    exclude_comms: Optional[Iterable[str]] = None,
    exclude_substrings: Optional[Iterable[str]] = None,
    protect_relay: bool = True,
) -> str:
    """Build the guest `python3 -c` command for freeze/unfreeze/status/snapshot_pids."""
    if action not in ("freeze", "unfreeze", "status", "snapshot_pids"):
        raise ValueError(f"Unsupported freeze action: {action!r}")
    safe_cgroup = validate_cgroup_name(cgroup)
    payload = {
        "action": action,
        "cgroup": safe_cgroup,
        "exclude_pids": normalize_exclude_pids(exclude_pids),
        "exclude_comms": normalize_exclude_comms(exclude_comms),
        "exclude_substrings": list(exclude_substrings or ()),
        "protect_relay": bool(protect_relay),
    }
    return f"python3 -c {shlex.quote(_GUEST_FREEZE_SCRIPT)} {shlex.quote(json.dumps(payload))}"


def parse_freeze_response(
    sandbox_id: str,
    cgroup: str,
    action: str,
    result: CommandResponse,
) -> SandboxFreezeResponse:
    """Parse the guest JSON output into a `SandboxFreezeResponse`."""
    if result.exit_code != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise SandboxError(
            f"Failed to {action} processes on sandbox {sandbox_id} "
            f"(exit {result.exit_code}): {detail}"
        )
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if not lines:
        raise SandboxError(
            f"Empty response when attempting to {action} processes on sandbox {sandbox_id}"
        )
    try:
        data = json.loads(lines[-1])
    except ValueError as exc:
        raise SandboxError(
            f"Malformed response when attempting to {action} processes on sandbox "
            f"{sandbox_id}: {lines[-1]!r}"
        ) from exc
    return SandboxFreezeResponse(
        sandbox_id=sandbox_id,
        frozen=bool(data.get("frozen", False)),
        cgroup=cgroup,
        method=str(data.get("method", "cgroup_v2")),
        process_count=int(data.get("process_count", 0)),
    )

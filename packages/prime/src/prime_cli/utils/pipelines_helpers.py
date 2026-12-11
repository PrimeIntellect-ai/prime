"""Helpers for `prime pipelines`: version bumping, safe snapshot extraction,
code diff/sync, settings/pool parsing, and local checkout detection."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

# Matches `controls.py` SETTING on the platform.
RELAUNCH_SETTING = re.compile(r"^flow(\.[A-Za-z_][A-Za-z0-9_]*)+$")
MAX_RELAUNCH_SETTINGS = 32
MAX_SETTING_CHARS = 128
MAX_SETTING_VALUE_CHARS = 10_000

_DEV_SUFFIX = re.compile(r"^(?P<base>.+?)(?:\.dev|dev)(?P<num>\d+)$")
_RC_SUFFIX = re.compile(r"^(?P<base>.+?)(?:\.rc|rc)(?P<num>\d+)$")
_POST_SUFFIX = re.compile(r"^(?P<base>.+?)(?:\.post|post)(?P<num>\d+)$")
_VERSION_LINE = re.compile(r'^(\s*version\s*=\s*)(["\'])([^"\']*)(\2)(.*)$')
_SECTION_HEADER = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
    }
)


def is_local_path_target(target: str) -> bool:
    """Whether `target` refers to a local directory path rather than a Hub package or ID."""
    if not target:
        return False
    if target in (".", ".."):
        return True
    p = Path(target)
    if p.is_file():
        return False
    if p.is_dir():
        return True
    return target.startswith(("./", "../", "~", ".\\", "..\\"))


def bump_patch_version(version: str) -> str:
    """Bump patch version (e.g. 0.1.0 -> 0.1.1, 0.1.2.dev123 -> 0.1.3)."""
    base = re.sub(r"(\.dev\d+|dev\d+|\.rc\d+|rc\d+|\.post\d+|post\d+|[+-].*)$", "", version)
    parts = base.split(".")
    if len(parts) >= 3:
        try:
            parts[2] = str(int(parts[2]) + 1)
            return ".".join(parts[:3])
        except ValueError:
            return f"{base}.1"
    if len(parts) == 2:
        return f"{base}.1"
    return f"{base}.0.1"


def dev_version(version: str, *, timestamp: Optional[int] = None) -> str:
    """Build a PEP 440 ephemeral dev version (e.g. 0.1.0 -> 0.1.0.dev1733640000)."""
    ts = int(time.time()) if timestamp is None else timestamp
    match = _DEV_SUFFIX.match(version)
    if match:
        base = match.group("base")
        prev = int(match.group("num"))
        return f"{base}.dev{max(ts, prev + 1)}"
    base = re.sub(r"([+-].*)$", "", version)
    return f"{base}.dev{ts}"


def bump_rc_version(version: str) -> str:
    """Bump or create a .rc pre-release version (e.g. 0.1.0 -> 0.1.0.rc0)."""
    match = _RC_SUFFIX.match(version)
    if match:
        return f"{match.group('base')}.rc{int(match.group('num')) + 1}"
    base = re.sub(r"([+-].*)$", "", version)
    return f"{base}.rc0"


def bump_post_version(version: str) -> str:
    """Bump or create a .post release version (e.g. 0.1.0 -> 0.1.0.post0)."""
    match = _POST_SUFFIX.match(version)
    if match:
        return f"{match.group('base')}.post{int(match.group('num')) + 1}"
    base = re.sub(r"([+-].*)$", "", version)
    return f"{base}.post0"


def update_pyproject_version(pyproject_path: Path, new_version: str) -> None:
    """Update [project].version in pyproject.toml without touching other sections."""
    text = pyproject_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    in_project = False
    replaced = False
    out_lines: List[str] = []
    for line in lines:
        header = _SECTION_HEADER.match(line)
        if header:
            in_project = header.group(1).strip() == "project"
            out_lines.append(line)
            continue
        if in_project and not replaced:
            m = _VERSION_LINE.match(line.rstrip("\r\n"))
            if m:
                eol = line[len(line.rstrip("\r\n")) :]
                out_lines.append(
                    f"{m.group(1)}{m.group(2)}{new_version}{m.group(4)}{m.group(5)}{eol}"
                )
                replaced = True
                continue
        out_lines.append(line)
    if not replaced:
        raise ValueError(f"Could not find [project] version in {pyproject_path}")
    updated = "".join(out_lines)
    # Verify the result parses cleanly as TOML.
    tomllib.loads(updated)
    pyproject_path.write_text(updated, encoding="utf-8")


def _ignore_copy(_src: str, names: List[str]) -> List[str]:
    return [
        name
        for name in names
        if name in _IGNORED_DIRS or name.endswith(".egg-info") or name == ".DS_Store"
    ]


def stage_with_version(package_dir: Path, staging_root: Path, new_version: str) -> Path:
    """Copy a local package directory into `staging_root` with an updated pyproject version."""
    dest = staging_root / (package_dir.name or "package")
    shutil.copytree(package_dir, dest, ignore=_ignore_copy, symlinks=False)
    update_pyproject_version(dest / "pyproject.toml", new_version)
    return dest


def parse_relaunch_settings(items: List[str]) -> Dict[str, str]:
    """Parse KEY=VALUE overrides into validated `flow.<name>` relaunch settings."""
    if not items:
        return {}
    if len(items) > MAX_RELAUNCH_SETTINGS:
        raise ValueError(f"At most {MAX_RELAUNCH_SETTINGS} settings may be set in one relaunch")
    parsed: Dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected KEY=VALUE, got {raw!r}")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty setting name in {raw!r}")
        if not key.startswith("flow."):
            key = f"flow.{key}"
        if not RELAUNCH_SETTING.fullmatch(key) or len(key) > MAX_SETTING_CHARS:
            raise ValueError(
                f"Invalid setting name {key!r}: expected flow.<name> with letters, digits, "
                "underscores, and dots"
            )
        if len(value) > MAX_SETTING_VALUE_CHARS:
            raise ValueError(f"Value for {key!r} exceeds {MAX_SETTING_VALUE_CHARS} characters")
        parsed[key] = value
    return parsed


def parse_pool_overrides(items: List[str]) -> Dict[str, int]:
    """Parse POOL=N overrides into a mapping of pool name -> non-negative integer capacity."""
    overrides: Dict[str, int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected POOL=N (e.g. eval=4), got {raw!r}")
        name, count_str = raw.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty pool name in {raw!r}")
        try:
            count = int(count_str.strip())
        except ValueError:
            raise ValueError(
                f"Pool capacity for {name!r} must be a non-negative integer, got {count_str!r}"
            ) from None
        if count < 0:
            raise ValueError(f"Pool capacity for {name!r} must be >= 0, got {count}")
        overrides[name] = count
    return overrides


def parse_board_args(args: List[str], args_json: Optional[str]) -> List[Any]:
    """Parse board call arguments from repeatable `--arg` values or `--args-json`."""
    if args and args_json is not None:
        raise ValueError("Pass either --arg or --args-json, not both")
    if args_json is not None:
        try:
            loaded = json.loads(args_json)
        except ValueError as error:
            raise ValueError(f"--args-json is not valid JSON: {error}") from None
        if not isinstance(loaded, list):
            raise ValueError("--args-json must be a JSON array")
        try:
            json.dumps(loaded, allow_nan=False)
        except ValueError:
            raise ValueError("--args-json contains NaN or Infinity") from None
        return loaded
    parsed: List[Any] = []
    for item in args:
        try:
            val = json.loads(item)
            json.dumps(val, allow_nan=False)
            parsed.append(val)
        except ValueError:
            parsed.append(item)
    return parsed


def _safe_rel_parts(member_name: str, subfolder: str) -> Optional[Tuple[str, ...]]:
    """Return normalized relative path parts inside `subfolder/` from a tar member name, or None."""
    cleaned = member_name.replace("\\", "/")
    if "\\" in member_name or cleaned.startswith("/"):
        return None
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    # Support both `code/...` and `<root>/code/...`
    if parts[0] == subfolder:
        rel = parts[1:]
    elif len(parts) >= 2 and parts[1] == subfolder:
        rel = parts[2:]
    else:
        return None
    if not rel or any(p in ("", ".", "..") for p in rel):
        return None
    return tuple(rel)


def extract_subfolder_from_tar(
    archive_path: Path, dest_dir: Path, subfolder: str, *, include_git: bool = False
) -> List[str]:
    """Safely extract regular files under `subfolder/` from a snapshot .tar.gz into `dest_dir`."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: List[str] = []
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel_parts = _safe_rel_parts(member.name, subfolder)
            if rel_parts is None:
                continue
            if not include_git and ".git" in rel_parts:
                continue
            target = (dest_root.joinpath(*rel_parts)).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Refusing archive entry outside target directory: {member.name}")
            src = tar.extractfile(member)
            if src is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(src.read())
            extracted.append("/".join(rel_parts))
    return sorted(extracted)


def _walk_files(root: Path) -> Dict[str, Path]:
    """Collect relative POSIX paths of regular non-ignored files under `root`."""
    files: Dict[str, Path] = {}
    if not root.exists():
        return files
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _IGNORED_DIRS and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            if filename == ".DS_Store":
                continue
            full = Path(dirpath) / filename
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(root).as_posix()
            files[rel] = full
    return files


def diff_directories(
    base_dir: Path, updated_dir: Path, *, from_label: str = "local", to_label: str = "run"
) -> Dict[str, Any]:
    """Compute a unified diff and file-level change summary between two directories."""
    base_files = _walk_files(base_dir)
    updated_files = _walk_files(updated_dir)
    all_paths = sorted(set(base_files) | set(updated_files))

    added: List[str] = []
    modified: List[str] = []
    removed: List[str] = []
    diff_chunks: List[str] = []

    for rel in all_paths:
        in_base = rel in base_files
        in_updated = rel in updated_files
        if in_updated and not in_base:
            added.append(rel)
            raw = updated_files[rel].read_bytes()
            if b"\x00" in raw:
                diff_chunks.append(f"Binary files /dev/null and {to_label}/{rel} differ\n")
            else:
                lines = raw.decode("utf-8", errors="replace").splitlines(keepends=True)
                diff_chunks.extend(
                    difflib.unified_diff(
                        [], lines, fromfile="/dev/null", tofile=f"{to_label}/{rel}"
                    )
                )
        elif in_base and not in_updated:
            removed.append(rel)
            raw = base_files[rel].read_bytes()
            if b"\x00" in raw:
                diff_chunks.append(f"Binary files {from_label}/{rel} and /dev/null differ\n")
            else:
                lines = raw.decode("utf-8", errors="replace").splitlines(keepends=True)
                diff_chunks.extend(
                    difflib.unified_diff(
                        lines, [], fromfile=f"{from_label}/{rel}", tofile="/dev/null"
                    )
                )
        else:
            b_bytes = base_files[rel].read_bytes()
            u_bytes = updated_files[rel].read_bytes()
            if b_bytes == u_bytes:
                continue
            modified.append(rel)
            if b"\x00" in b_bytes or b"\x00" in u_bytes:
                diff_chunks.append(f"Binary files {from_label}/{rel} and {to_label}/{rel} differ\n")
            else:
                b_lines = b_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
                u_lines = u_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
                diff_chunks.extend(
                    difflib.unified_diff(
                        b_lines,
                        u_lines,
                        fromfile=f"{from_label}/{rel}",
                        tofile=f"{to_label}/{rel}",
                    )
                )

    return {
        "added": added,
        "modified": modified,
        "removed": removed,
        "diff": "".join(diff_chunks),
    }


def git_diff_from_checkout(code_dir: Path) -> Dict[str, Any]:
    """Inspect git history/diff inside an extracted run `code/` directory, if it has `.git`."""
    if not (code_dir / ".git").exists():
        return {"commits": [], "diff": "", "changed_files": []}
    try:
        log_proc = subprocess.run(
            ["git", "-C", str(code_dir), "log", "--format=%H %s", "--reverse"],
            capture_output=True,
            text=True,
            check=True,
        )
        commits = [line.strip() for line in log_proc.stdout.splitlines() if line.strip()]
        base_sha = commits[0].split(" ", 1)[0] if commits else None
        if base_sha:
            diff_proc = subprocess.run(
                ["git", "-C", str(code_dir), "diff", base_sha],
                capture_output=True,
                text=True,
                check=True,
            )
            names_proc = subprocess.run(
                ["git", "-C", str(code_dir), "diff", "--name-only", base_sha],
                capture_output=True,
                text=True,
                check=True,
            )
            changed = [n.strip() for n in names_proc.stdout.splitlines() if n.strip()]
            return {
                "commits": commits[1:] if len(commits) > 1 else commits,
                "diff": diff_proc.stdout,
                "changed_files": changed,
            }
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return {"commits": [], "diff": "", "changed_files": []}


def is_git_dirty(repo_dir: Path) -> bool:
    """Return True if `repo_dir` is a git worktree with uncommitted changes."""
    if not (repo_dir / ".git").exists():
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(proc.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def checkout_git_branch(repo_dir: Path, branch: str) -> None:
    """Create or switch to `branch` inside `repo_dir`."""
    if not (repo_dir / ".git").exists():
        raise ValueError(f"{repo_dir} is not a git repository; cannot create branch {branch!r}")
    try:
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "-B", branch],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"git checkout -B {branch} failed: {error.stderr.strip() or error.stdout.strip()}"
        ) from None


def sync_code_directory(src_dir: Path, dest_dir: Path) -> Dict[str, List[str]]:
    """Sync regular files from extracted `src_dir` into `dest_dir` while preserving `.git/`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_files = _walk_files(src_dir)
    dest_files = _walk_files(dest_dir)

    added: List[str] = []
    modified: List[str] = []
    removed: List[str] = []

    for rel, src_path in sorted(src_files.items()):
        target = dest_dir / rel
        data = src_path.read_bytes()
        if rel not in dest_files:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            added.append(rel)
        elif dest_files[rel].read_bytes() != data:
            target.write_bytes(data)
            modified.append(rel)

    for rel in sorted(set(dest_files) - set(src_files)):
        dest_files[rel].unlink(missing_ok=True)
        removed.append(rel)

    return {"added": added, "modified": modified, "removed": removed}

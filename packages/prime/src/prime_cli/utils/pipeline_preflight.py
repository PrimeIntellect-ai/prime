"""Pre-publish hosted-Platform parity checks for `prime pipelines push`.

Catches two classes of issues before uploading a release to the Hub:
1. Wheel-vs-source archive divergence (mirrors Platform's `code_root` / `beside` check),
   which otherwise causes the hosted runner to silently drop the editable checkout (`code: null`).
2. Static hosted-UI sandbox/CSP hazards (`<form>`, `window.open`, direct `fetch()`, unguarded
   Web Storage) inside `ui/` assets.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

CODE_ROOTS: Tuple[str, ...] = ("", "src")

_UI_CHECKS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "html-form",
        re.compile(r'<form\b|type=["\']submit["\']|\.requestSubmit\s*\('),
        "HTML <form> / submit is blocked by hosted CSP (form-action 'none', no allow-forms); "
        'use <button type="button"> + Enter keydown instead',
    ),
    (
        "window-open",
        re.compile(r"\bwindow\.open\s*\("),
        "window.open() is blocked in hosted iframes (no allow-popups)",
    ),
    (
        "direct-fetch",
        re.compile(r"(?<![.\w])fetch\s*\("),
        "direct fetch() is blocked by hosted CSP (connect-src 'none'); use flow.* / flow.file() "
        "or guard behind !flow.hosted",
    ),
)

_STORAGE_RE = re.compile(r"\b(?:localStorage|sessionStorage)\b")


def _wheel_modules(wheel_path: Path) -> Dict[str, str]:
    """Non-metadata files in a wheel, mapped as posix path -> sha256."""
    modules: Dict[str, str] = {}
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if not parts:
                continue
            top = parts[0]
            if top.endswith(".dist-info") or top.endswith(".data") or "__pycache__" in parts:
                continue
            modules["/".join(parts)] = hashlib.sha256(zf.read(info)).hexdigest()
    return modules


def _source_files(archive_path: Path) -> Dict[str, str]:
    """Regular files in a `.tar.gz` source archive, mapped as posix path -> sha256."""
    files: Dict[str, str] = {}
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            if not parts:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            files["/".join(parts)] = hashlib.sha256(extracted.read()).hexdigest()
    tops = {p.partition("/")[0] for p in files}
    if len(tops) == 1 and all("/" in p for p in files):
        (top,) = tops
        if f"{top}/pyproject.toml" in files:
            prefix = f"{top}/"
            files = {p.removeprefix(prefix): d for p, d in files.items()}
    return files


def _code_root(modules: Dict[str, str], files: Dict[str, str]) -> Optional[str]:
    for root in CODE_ROOTS:
        prefix = f"{root}/" if root else ""
        if all(files.get(prefix + path) == digest for path, digest in modules.items()):
            return root
    return None


def _beside(modules: Dict[str, str], files: Dict[str, str], root: str) -> List[str]:
    prefix = f"{root}/" if root else ""
    ours = {path.partition("/")[0].partition(".")[0] for path in modules}
    return sorted(
        path
        for path in (p.removeprefix(prefix) for p in files if p.startswith(prefix))
        if path not in modules and path.partition("/")[0].partition(".")[0] in ours
    )


def check_wheel_source_parity(wheel_path: Path, source_path: Path) -> List[str]:
    """Verify the wheel matches the packed source archive the same way Platform's runner checks it.

    Returns a list of human-readable failure messages (empty if clean).
    """
    modules = _wheel_modules(wheel_path)
    if not modules:
        return []
    files = _source_files(source_path)
    root = _code_root(modules, files)
    if root is None:
        # Pick the candidate root with the fewest missing/mismatched files for a helpful report.
        best_root = min(
            CODE_ROOTS,
            key=lambda r: sum(
                1 for p, d in modules.items() if files.get((f"{r}/" if r else "") + p) != d
            ),
        )
        prefix = f"{best_root}/" if best_root else ""
        missing = sorted(p for p in modules if (prefix + p) not in files)
        changed = sorted(
            p for p, d in modules.items() if (prefix + p) in files and files[prefix + p] != d
        )
        errors: List[str] = []
        if missing:
            extra_count = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            sample = ", ".join(missing[:5]) + extra_count
            hint = ""
            if any(any(part.startswith(".") for part in PurePosixPath(p).parts) for p in missing):
                hint = (
                    " (dotfiles are skipped from source archives; add "
                    '`exclude = ["**/.*"]` under `[tool.hatch.build.targets.wheel]`)'
                )
            errors.append(
                f"Wheel contains files missing from the source archive: {sample}{hint}. "
                "Hosted runs would disable editable code (`code: null`)."
            )
        if changed:
            extra_count = f" (+{len(changed) - 5} more)" if len(changed) > 5 else ""
            sample = ", ".join(changed[:5]) + extra_count
            errors.append(
                f"Wheel file contents differ from the source archive: {sample}. "
                "Hosted runs would disable editable code (`code: null`)."
            )
        return errors or [
            "Wheel modules do not match the source archive; "
            "hosted runs would disable editable code (`code: null`)."
        ]

    extra = _beside(modules, files, root)
    if extra:
        extra_count = f" (+{len(extra) - 5} more)" if len(extra) > 5 else ""
        sample = ", ".join(extra[:5]) + extra_count
        return [
            f"Source archive contains extra files inside the package tree not in the wheel: "
            f"{sample}. Hosted runs would disable editable code (`code: null`)."
        ]
    return []


_SKIP_UI_DIRS = frozenset({"dist", "build", "tests", "__pycache__", "node_modules"})


def check_hosted_ui_preflight(package_dir: Path) -> List[str]:
    """Scan `ui/` HTML/JS files for patterns that break inside Platform's sandboxed iframe."""
    warnings: List[str] = []
    seen: set[Tuple[str, str]] = set()
    for ui_dir in sorted(package_dir.rglob("ui")):
        if not ui_dir.is_dir():
            continue
        rel_dir = ui_dir.relative_to(package_dir)
        if any(part.startswith(".") or part in _SKIP_UI_DIRS for part in rel_dir.parts):
            continue
        for file_path in sorted(ui_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix not in (".html", ".js"):
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel = file_path.relative_to(package_dir).as_posix()
            for check_id, pattern, message in _UI_CHECKS:
                if pattern.search(text) and (rel, check_id) not in seen:
                    seen.add((rel, check_id))
                    warnings.append(f"{rel}: {message}")
            # Flag storage access on lines not guarded by `try` on the same line.
            for line in text.splitlines():
                stripped = line.lstrip()
                if _STORAGE_RE.search(line) and "try" not in line and not stripped.startswith("//"):
                    if (rel, "storage") not in seen:
                        seen.add((rel, "storage"))
                        warnings.append(
                            f"{rel}: localStorage/sessionStorage throws SecurityError on opaque "
                            "hosted origins unless wrapped in try/catch"
                        )
                    break
    return warnings

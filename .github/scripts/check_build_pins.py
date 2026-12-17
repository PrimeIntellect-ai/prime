"""Fail unless every [build-system].requires entry is pinned with `==`.

Build backends run inside release jobs that hold PyPI trusted-publishing
credentials, so an unpinned requirement lets the job execute whatever the
index serves at build time. Every build requirement must carry an exact
version pin; regenerate build-constraints.txt when a pin changes.
"""

import sys
import tomllib
from pathlib import Path

SKIP_DIRS = {".git", ".venv", ".claude", ".worktrees", "node_modules", "__pycache__"}


def pyprojects(root: Path):
    for path in root.rglob("pyproject.toml"):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        yield path


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    checked = 0
    for path in pyprojects(root):
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as exc:
            failures.append(f"{path}: unparseable pyproject.toml: {exc}")
            continue
        build_system = data.get("build-system")
        if not build_system:
            continue
        requires = build_system.get("requires") or []
        checked += 1
        for requirement in requires:
            if "==" not in requirement:
                failures.append(
                    f"{path}: build requirement {requirement!r} is not pinned with `==`"
                )
    if failures:
        print("BUILD PINS: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"BUILD PINS: OK ({checked} build-system sections checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

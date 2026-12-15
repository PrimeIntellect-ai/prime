"""Fail if a Dockerfile pipes a remote installer script into a shell.

`curl ... | sh` executes whatever the index serves at build time with no
version pin or checksum. Release images are published with packages: write,
so a compromised installer script would land in every published image
(red-team issue 92).
"""

import re
import sys
from pathlib import Path

PIPE_TO_SHELL = re.compile(r"(curl|wget)\b[^\n|]*\|\s*(ba|z|da|a)?sh\b")
SKIP_DIRS = {".git", ".venv", ".claude", ".worktrees", "node_modules", "__pycache__"}


def dockerfiles(root: Path):
    for pattern in ("Dockerfile*", "dockerfile*"):
        for path in root.rglob(pattern):
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
                continue
            yield path


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    checked = 0
    for path in dockerfiles(root):
        checked += 1
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if PIPE_TO_SHELL.search(line):
                failures.append(
                    f"{path}:{number}: pipes a remote script into a shell: {line.strip()}"
                )
    if failures:
        print("DOCKERFILE PIPE-SH: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"DOCKERFILE PIPE-SH: OK ({checked} Dockerfiles checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

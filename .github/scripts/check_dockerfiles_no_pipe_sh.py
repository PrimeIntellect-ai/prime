"""Fail if any Dockerfile pipes a network-fetched script straight into a shell.

`curl ... | sh` executes whatever the remote endpoint serves at build time, with
no version pin or checksum, so a compromised installer host puts arbitrary code
into every published image. Dockerfiles must fetch pinned artifacts and verify
them (digest-pinned COPY --from, checksum-verified downloads) instead.
"""

import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".venv", ".claude", ".worktrees", "node_modules", "__pycache__"}

PIPE_TO_SHELL = re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:sh|bash)\b")


def dockerfiles(root: Path):
    for path in root.rglob("Dockerfile*"):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        yield path


def logical_lines(text: str):
    """Yield (first_line_number, joined_text) over backslash-continued lines."""
    buffer = ""
    start = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        buffer += line
        if line.rstrip().endswith("\\"):
            buffer = buffer[:-1] + " "
            continue
        yield start, buffer
        buffer = ""
    if buffer:
        yield start, buffer


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    checked = 0
    for path in dockerfiles(root):
        text = path.read_text()
        checked += 1
        for number, instruction in logical_lines(text):
            match = PIPE_TO_SHELL.search(instruction)
            if match:
                failures.append(
                    f"{path}:{number}: pipes network fetch into shell: {match.group(0)!r}"
                )
    if failures:
        print("DOCKERFILES: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"DOCKERFILES: OK ({checked} Dockerfiles checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

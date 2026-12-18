"""Fail unless every astral-sh/setup-uv step pins an exact uv version and checksum.

setup-uv defaults to `version: latest`, so an unpinned step installs whatever
uv release is newest at run time, inside jobs that hold Prime API secrets or
build release artifacts (red-team issue 457). Bump the version and checksum
together; the checksum is the sha256 of uv-x86_64-unknown-linux-gnu.tar.gz.
"""

import re
import sys
from pathlib import Path

SETUP_UV = re.compile(r"^(\s*)(?:-\s+)?uses:\s*astral-sh/setup-uv@")
EXACT_VERSION = re.compile(r"""^\s*version:\s*["']?\d+\.\d+\.\d+["']?\s*(#.*)?$""")
CHECKSUM = re.compile(r"""^\s*checksum:\s*["']?[0-9a-f]{64}["']?\s*(#.*)?$""")


def step_lines(lines: list[str], start: int, indent: int):
    """Yield the lines of the step containing `start`, after the `uses:` line."""
    for line in lines[start + 1 :]:
        if not line.strip():
            continue
        current = len(line) - len(line.lstrip())
        if current < indent or (current == indent and line.lstrip().startswith("-")):
            return
        yield line


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    checked = 0
    for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            match = SETUP_UV.match(line)
            if not match:
                continue
            checked += 1
            indent = len(match.group(1)) + (2 if line.lstrip().startswith("-") else 0)
            body = list(step_lines(lines, index, indent))
            if not any(EXACT_VERSION.match(item) for item in body):
                failures.append(
                    f"{path}:{index + 1}: setup-uv step lacks an exact `version: X.Y.Z`"
                )
            if not any(CHECKSUM.match(item) for item in body):
                failures.append(
                    f"{path}:{index + 1}: setup-uv step lacks a sha256 `checksum:`"
                )
    if failures:
        print("SETUP-UV PINS: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"SETUP-UV PINS: OK ({checked} setup-uv steps checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

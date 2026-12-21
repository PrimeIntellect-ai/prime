"""Fail if a Dockerfile pulls unpinned code into a published image.

- `curl ... | sh` executes whatever the server returns at build time with no
  version pin or checksum (red-team issue 92).
- `pip install` without `--require-hashes` or `--no-deps` resolves
  dependencies from the live index (red-team issue 746).
- An external `FROM` image without an `@sha256:` digest can change under a
  re-pushed tag (red-team issue 746).

Release images are published with packages: write, so anything fetched this
way lands in every published image.
"""

import re
import sys
from pathlib import Path

PIPE_TO_SHELL = re.compile(r"(curl|wget)\b[^\n|]*\|\s*(ba|z|da|a)?sh\b")
PIP_INSTALL = re.compile(r"\bpip3?\s+install\b")
COMMAND_SEPARATOR = re.compile(r"&&|\|\||;")
FROM_LINE = re.compile(
    r"^FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+(\S+))?", re.IGNORECASE
)
SKIP_DIRS = {".git", ".venv", ".claude", ".worktrees", "node_modules", "__pycache__"}


def dockerfiles(root: Path):
    for pattern in ("Dockerfile*", "dockerfile*"):
        for path in root.rglob(pattern):
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
                continue
            yield path


def instructions(text: str):
    """Yield (line number, instruction) with backslash continuations joined."""
    start, parts = None, []
    for number, line in enumerate(text.splitlines(), 1):
        if start is None:
            start = number
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            parts.append(stripped[:-1])
            continue
        parts.append(stripped)
        yield start, " ".join(parts)
        start, parts = None, []
    if parts:
        yield start, " ".join(parts)


def is_stage(image: str, stages: set[str]) -> bool:
    """True if image names an earlier stage, treating ${ARG} as a wildcard."""
    pattern = re.compile(
        ".+".join(map(re.escape, re.split(r"\$\{[^}]*\}|\$\w+", image)))
    )
    return any(pattern.fullmatch(stage) for stage in stages)


def check(text: str) -> list[tuple[int, str]]:
    problems = []
    stages = set()
    for number, instruction in instructions(text):
        if PIPE_TO_SHELL.search(instruction):
            problems.append((number, "pipes a remote script into a shell"))
        for command in COMMAND_SEPARATOR.split(instruction):
            if PIP_INSTALL.search(command) and not (
                "--require-hashes" in command or "--no-deps" in command
            ):
                problems.append(
                    (number, "pip install without --require-hashes or --no-deps")
                )
        match = FROM_LINE.match(instruction.strip())
        if match:
            image, stage = match.groups()
            if (
                not is_stage(image, stages)
                and image != "scratch"
                and "@sha256:" not in image
            ):
                problems.append((number, f"FROM {image} is not pinned by digest"))
            if stage:
                stages.add(stage)
    return problems


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    checked = 0
    for path in dockerfiles(root):
        checked += 1
        for number, problem in check(path.read_text(encoding="utf-8")):
            failures.append(f"{path}:{number}: {problem}")
    if failures:
        print("DOCKERFILE PINS: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"DOCKERFILE PINS: OK ({checked} Dockerfiles checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

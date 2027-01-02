"""Fail if a Dockerfile pulls unpinned code into a published image.

- `curl ... | sh` executes whatever the server returns at build time with no
  version pin or checksum (red-team issue 92).
- A `pip install` must either verify hashes (`--require-hashes`, plus
  `--only-binary :all:` or `--no-build-isolation`, because pip fetches an
  sdist's build backend without hash checks) or install
  wheels only, without dependency resolution (`--no-deps --only-binary :all:`).
  The second form is for the CLI wheel and the first-party SDKs published from
  this repository (red-team issue 746).
- An external `FROM` image must be pinned by `@sha256:` digest. A `FROM` that
  uses a build argument must resolve to an earlier stage for the argument's
  default and for every value the release workflow passes (red-team issue 746).

Release images are published with packages: write, so anything fetched this
way lands in every published image.
"""

import re
import shlex
import sys
from pathlib import Path

PIPE_TO_SHELL = re.compile(r"(curl|wget)\b[^\n|]*\|\s*(ba|z|da|a)?sh\b")
PIP_BINARY = re.compile(r"pip[\d.]*")
VARIABLE = re.compile(r"\$\{(\w+)\}|\$(\w+)")
SKIP_DIRS = {".git", ".venv", ".claude", ".worktrees", "node_modules", "__pycache__"}
UNPINNED_PIP = "pip install without --require-hashes or --no-deps --only-binary :all:"
RELEASE_WORKFLOW = Path(".github/workflows/release-prime.yml")


def dockerfiles(root: Path):
    for pattern in ("Dockerfile*", "dockerfile*"):
        for path in root.rglob(pattern):
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
                continue
            yield path


def release_build_args(root: Path) -> dict[str, set[str]]:
    """Values the release workflow passes as build arguments (the Python matrix)."""
    text = (root / RELEASE_WORKFLOW).read_text(encoding="utf-8")
    match = re.search(r"python-version:\s*\[([^\]]*)\]", text)
    versions = set(re.findall(r"[\d.]+", match.group(1))) if match else set()
    return {"PYTHON_VERSION": versions}


def instructions(text: str):
    """Yield (line number, instruction) with comments dropped and continuations joined."""
    start, parts = None, []
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if start is None:
            if not stripped:
                continue
            start = number
        if stripped.endswith("\\"):
            parts.append(stripped[:-1])
            continue
        parts.append(stripped)
        yield start, " ".join(parts)
        start, parts = None, []
    if parts:
        yield start, " ".join(parts)


def shell_commands(run: str) -> list[list[str]]:
    """Split a RUN command into token lists, dropping shell comments."""
    lexer = shlex.shlex(run, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return [run.split()]
    commands, current = [], []
    for token in tokens:
        if token and set(token) <= set(";&|()"):
            commands.append(current)
            current = []
        else:
            current.append(token)
    commands.append(current)
    return commands


def is_pip_install(tokens: list[str]) -> bool:
    for i, token in enumerate(tokens[:-1]):
        name = token.rsplit("/", 1)[-1]
        if tokens[i + 1] == "install" and (
            PIP_BINARY.fullmatch(name)
            or (name == "pip" and i >= 1 and tokens[i - 1] == "-m")
        ):
            return True
    return False


def pip_install_is_pinned(tokens: list[str]) -> bool:
    # Treat --opt=value like --opt value.
    tokens = [part for token in tokens for part in token.split("=", 1)]
    only_binary_all = any(
        token == "--only-binary" and tokens[i + 1 : i + 2] == [":all:"]
        for i, token in enumerate(tokens)
    )
    if "--require-hashes" in tokens:
        # pip builds sdists in an isolated env whose backend is not hash-checked,
        # so a hashed install must refuse sdists or disable build isolation.
        if "--no-build-isolation" in tokens:
            return True
        return only_binary_all and "--no-binary" not in tokens
    return "--no-deps" in tokens and only_binary_all and "--no-binary" not in tokens


def expansions(image: str, args: dict[str, str], extra: dict[str, set[str]]):
    names = {a or b for a, b in VARIABLE.findall(image)}
    if not names:
        return [image]
    if len(names) > 1 or None in names:
        return None
    (name,) = names
    if name not in args:
        return None
    values = ({args[name]} if args[name] else set()) | extra.get(name, set())
    if not values:
        return None
    return [VARIABLE.sub(value, image) for value in sorted(values)]


def check(text: str, extra_args: dict[str, set[str]]) -> list[tuple[int, str]]:
    problems = []
    stages = set()
    args = {}
    for number, instruction in instructions(text):
        keyword, _, rest = instruction.partition(" ")
        keyword = keyword.upper()
        if PIPE_TO_SHELL.search(instruction):
            problems.append((number, "pipes a remote script into a shell"))
        if keyword == "ARG":
            name, _, default = rest.strip().partition("=")
            args[name] = default.strip("\"'")
        elif keyword == "RUN":
            for tokens in shell_commands(rest):
                if is_pip_install(tokens) and not pip_install_is_pinned(tokens):
                    problems.append((number, UNPINNED_PIP))
        elif keyword == "FROM":
            tokens = [t for t in rest.split() if not t.startswith("--platform")]
            image = tokens[0]
            if len(tokens) >= 3 and tokens[1].upper() == "AS":
                stage = tokens[2]
            else:
                stage = None
            resolved = expansions(image, args, extra_args)
            if resolved is None:
                problems.append((number, f"FROM {image} cannot be resolved"))
            else:
                for candidate in resolved:
                    if (
                        candidate not in stages
                        and candidate != "scratch"
                        and "@sha256:" not in candidate
                    ):
                        problems.append(
                            (number, f"FROM {candidate} is not pinned by digest")
                        )
            if stage:
                stages.add(stage)
    return problems


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    extra_args = release_build_args(root)
    failures = []
    checked = 0
    for path in dockerfiles(root):
        checked += 1
        for number, problem in check(path.read_text(encoding="utf-8"), extra_args):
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

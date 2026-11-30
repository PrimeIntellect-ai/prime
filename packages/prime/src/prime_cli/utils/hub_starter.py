"""The task folder `prime hub init` writes: a Harbor task that works as it is."""

from pathlib import Path

_FILES = {
    "task.toml": """\
version = "1.0"

# The name the task has on the Hub. Without it, the folder's name is used.
# [task]
# name = "example/{name}"

[metadata]
difficulty = "easy"
category = "example"
tags = ["example"]

[agent]
timeout_sec = 300.0

[verifier]
timeout_sec = 120.0

[environment]
build_timeout_sec = 300.0
cpus = 1
memory_mb = 1024
""",
    "instruction.md": """\
Create a file at `/app/hello.txt` that contains exactly this line:

Hello, world!
""",
    "environment/Dockerfile": """\
FROM python:3.12-slim
WORKDIR /app
""",
    "solution/solve.sh": """\
#!/bin/sh
set -e
echo "Hello, world!" > /app/hello.txt
""",
    "tests/test.sh": """\
#!/bin/sh
# Harbor reads the reward from this file: 1 for solved, 0 for not.
mkdir -p /logs/verifier
if [ "$(cat /app/hello.txt 2>/dev/null)" = "Hello, world!" ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
""",
}


def write_starter(folder: Path) -> None:
    folder.mkdir(parents=True)
    for name, content in _FILES.items():
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content.replace("{name}", folder.resolve().name), encoding="utf-8")
        if path.suffix == ".sh":
            path.chmod(0o755)

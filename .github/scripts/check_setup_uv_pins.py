"""Fail unless every uv install in CI and release tooling is pinned and verified.

setup-uv defaults to `version: latest`, so an unpinned step installs whatever
uv release is newest at run time, inside jobs that hold Prime API secrets or
build release artifacts (red-team issue 457). Every astral-sh/setup-uv step
must set an exact `with.version` and a sha256 `with.checksum` (of
uv-x86_64-unknown-linux-gnu.tar.gz). The release e2e sandbox must install uv
with wheel hashes, and every pinned uv version must match. Bump all sites
together: setup-uv version + checksum, UV_REQUIREMENT in
packages/prime/scripts/release_e2e.py, and the uv image in
packages/prime/Dockerfile.
"""

import re
import sys
from pathlib import Path

import yaml

EXACT_VERSION = re.compile(r"\d+\.\d+\.\d+")
CHECKSUM = re.compile(r"[0-9a-f]{64}")
E2E_SCRIPT = Path("packages/prime/scripts/release_e2e.py")
E2E_UV_PIN = re.compile(r'"uv==(\d+\.\d+\.\d+)"')
E2E_UV_HASH = re.compile(r'" --hash=sha256:[0-9a-f]{64}"')
DOCKERFILE = Path("packages/prime/Dockerfile")
DOCKER_UV_PIN = re.compile(r"ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)@sha256:[0-9a-f]{64}")


def setup_uv_steps(workflow: dict):
    for job_name, job in (workflow.get("jobs") or {}).items():
        for index, step in enumerate(job.get("steps") or []):
            uses = str(step.get("uses", ""))
            if uses.lower().startswith("astral-sh/setup-uv@"):
                yield f"jobs.{job_name}.steps[{index}]", step


def check_workflow(name: str, workflow: dict) -> tuple[list[str], set[str]]:
    failures = []
    versions = set()
    for where, step in setup_uv_steps(workflow):
        inputs = step.get("with") or {}
        version = str(inputs.get("version", ""))
        checksum = str(inputs.get("checksum", ""))
        if not EXACT_VERSION.fullmatch(version):
            failures.append(
                f"{name}: {where}: setup-uv lacks an exact with.version X.Y.Z"
            )
        else:
            versions.add(version)
        if not CHECKSUM.fullmatch(checksum):
            failures.append(f"{name}: {where}: setup-uv lacks a sha256 with.checksum")
    return failures, versions


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    versions: dict[str, set[str]] = {}
    workflows = sorted((root / ".github" / "workflows").glob("*.y*ml"))
    for path in workflows:
        name = str(path.relative_to(root))
        workflow_failures, workflow_versions = check_workflow(
            name, yaml.safe_load(path.read_text(encoding="utf-8"))
        )
        failures += workflow_failures
        for version in workflow_versions:
            versions.setdefault(version, set()).add(name)

    e2e = (root / E2E_SCRIPT).read_text(encoding="utf-8")
    e2e_pins = E2E_UV_PIN.findall(e2e)
    if len(e2e_pins) != 1 or not E2E_UV_HASH.search(e2e):
        failures.append(
            f"{E2E_SCRIPT}: UV_REQUIREMENT must pin one uv==X.Y.Z with sha256 hashes"
        )
    for version in e2e_pins:
        versions.setdefault(version, set()).add(str(E2E_SCRIPT))

    docker_pins = DOCKER_UV_PIN.findall((root / DOCKERFILE).read_text(encoding="utf-8"))
    if not docker_pins:
        failures.append(f"{DOCKERFILE}: uv image must be pinned by version and digest")
    for version in docker_pins:
        versions.setdefault(version, set()).add(str(DOCKERFILE))

    if len(versions) > 1:
        detail = "; ".join(
            f"{v}: {', '.join(sorted(s))}" for v, s in sorted(versions.items())
        )
        failures.append(f"pinned uv versions differ: {detail}")

    if failures:
        print("UV PINS: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"UV PINS: OK (uv {', '.join(versions)}; {len(workflows)} workflows checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

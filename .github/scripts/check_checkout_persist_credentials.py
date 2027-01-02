"""Fail unless every actions/checkout step sets persist-credentials: false.

By default actions/checkout writes the job's GITHUB_TOKEN into .git/config,
where every later step and build tool can read it (red-team issue 1335).
Steps that need git credentials, such as tag pushes, must pass the token to
that step only.
"""

import sys
from pathlib import Path

import yaml


def check_workflow(name: str, workflow: dict) -> list[str]:
    failures = []
    for job_name, job in (workflow.get("jobs") or {}).items():
        for index, step in enumerate(job.get("steps") or []):
            uses = str(step.get("uses", ""))
            if not uses.lower().startswith("actions/checkout@"):
                continue
            if (step.get("with") or {}).get("persist-credentials") is not False:
                failures.append(
                    f"{name}: jobs.{job_name}.steps[{index}]: actions/checkout "
                    "lacks persist-credentials: false"
                )
    return failures


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    failures = []
    workflows = sorted((root / ".github" / "workflows").glob("*.y*ml"))
    for path in workflows:
        failures += check_workflow(
            str(path.relative_to(root)),
            yaml.safe_load(path.read_text(encoding="utf-8")),
        )
    if failures:
        print("CHECKOUT CREDENTIALS: FAIL")
        for failure in failures:
            print(failure)
        return 1
    print(f"CHECKOUT CREDENTIALS: OK ({len(workflows)} workflows checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

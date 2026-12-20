"""Guard-rail checks for the PyPI release workflows.

Every release workflow that publishes to PyPI must refuse a workflow_dispatch
started from a ref other than main (release-runs refuses every off-main
dispatch; the others still allow recovering an existing tag),
and no release workflow may interpolate untrusted contexts (workflow inputs,
github.ref, github.head_ref, github.event) into shell run blocks.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

GUARD_STEP_NAMES = (
    "Refuse untagged releases outside main",
    "Refuse manual releases outside main",
)
CHECKOUT_STEP_NAME = "Check out existing tag"
PUBLISH_ACTION = "pypa/gh-action-pypi-publish"


def _release_workflows():
    return sorted(WORKFLOWS_DIR.glob("release-*.yml"))


def _jobs(path):
    doc = yaml.safe_load(path.read_text())
    return doc["jobs"]


def _run_lines(step):
    run = step.get("run")
    if run is None:
        return []
    return run.splitlines() if isinstance(run, str) else []


def _find_step(steps, name):
    for i, step in enumerate(steps):
        if step.get("name") == name:
            return i, step
    return None, None


def _publishing_jobs(path):
    jobs = _jobs(path)
    published = {}
    for job_name, job in jobs.items():
        steps = job.get("steps") or []
        if any(str(step.get("uses", "")).startswith(PUBLISH_ACTION) for step in steps):
            published[job_name] = steps
    return published


def test_every_pypi_release_workflow_refuses_dispatch_outside_main():
    workflows = [path for path in _release_workflows() if PUBLISH_ACTION in path.read_text()]
    assert workflows, "expected at least one releasing workflow"

    for path in workflows:
        for job_name, steps in _publishing_jobs(path).items():
            publish_indexes = [
                i
                for i, step in enumerate(steps)
                if str(step.get("uses", "")).startswith(PUBLISH_ACTION)
            ]
            guard_index, guard = next(
                (found for name in GUARD_STEP_NAMES if (found := _find_step(steps, name))[1]),
                (None, None),
            )
            assert guard is not None, f"{path.name}/{job_name}: missing one of {GUARD_STEP_NAMES!r}"
            condition = guard.get("if", "")
            assert "github.event_name == 'workflow_dispatch'" in condition
            assert "github.ref != 'refs/heads/main'" in condition
            assert guard_index < min(publish_indexes), (
                f"{path.name}/{job_name}: guard must run before the publish step"
            )
            assert any("exit 1" in line for line in _run_lines(guard)), (
                f"{path.name}/{job_name}: guard must fail the job"
            )


def test_force_release_workflows_build_the_existing_tag():
    for path in _release_workflows():
        if "force_release" not in path.read_text() or PUBLISH_ACTION not in path.read_text():
            continue
        for job_name, steps in _publishing_jobs(path).items():
            checkout_index, checkout = _find_step(steps, CHECKOUT_STEP_NAME)
            assert checkout is not None, f"{path.name}/{job_name}: missing {CHECKOUT_STEP_NAME!r}"
            condition = checkout.get("if", "")
            assert "steps.check_tag.outputs.exists == 'true'" in condition
            assert "inputs.force_release == 'true'" in condition
            assert any("git checkout --detach" in line for line in _run_lines(checkout))
            build_indexes = [
                i for i, step in enumerate(steps) if step.get("name") == "Build package"
            ]
            if build_indexes:
                assert checkout_index < build_indexes[0], (
                    f"{path.name}/{job_name}: tag checkout must run before the build"
                )


def test_release_prime_tag_input_passes_through_env_with_version_validation():
    path = WORKFLOWS_DIR / "release-prime.yml"
    steps = _jobs(path)["tag-and-release"]["steps"]

    _manual_index, manual = _find_step(steps, "Get version from input")
    assert manual is not None
    env = manual.get("env") or {}
    assert env.get("INPUT_TAG") == "${{ inputs.tag }}", (
        "inputs.tag must reach the shell through env:, not raw interpolation"
    )
    run_text = "\n".join(_run_lines(manual))
    assert "${{ inputs.tag }}" not in run_text
    assert r"=~ ^v?[0-9]+\.[0-9]+\.[0-9]+$" in run_text
    assert any("exit 1" in line for line in _run_lines(manual))

    _final_index, final = _find_step(steps, "Set final version")
    assert final is not None
    final_env = final.get("env") or {}
    for key in ("AUTO_VERSION", "MANUAL_VERSION"):
        assert key in final_env, f"Set final version must receive {key} through env:"
    run_text = "\n".join(_run_lines(final))
    assert "${{ steps." not in run_text, "step outputs must not be interpolated into run:"


BANNED_RUN_INTERPOLATIONS = (
    "${{ inputs.",
    "${{ github.ref",
    "${{ github.head_ref",
    "${{ github.event.",
)


def test_release_workflows_never_interpolate_untrusted_context_into_run_bodies():
    for path in _release_workflows():
        jobs = _jobs(path)
        for job_name, job in jobs.items():
            for step in job.get("steps") or []:
                run = step.get("run")
                if not isinstance(run, str):
                    continue
                step_label = step.get("name") or "<unnamed>"
                for banned in BANNED_RUN_INTERPOLATIONS:
                    assert banned not in run, (
                        f"{path.name}/{job_name}/{step_label}: run: body interpolates {banned!r}"
                    )

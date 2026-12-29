"""The release-runs workflow must never build a tag that was never on main.

Red-team finding PrimeIntellect-ai/prime-red-teaming#141: a writer with push
access could push or re-point a `prime-runs-v<version>` tag at any commit and
dispatch the workflow with force_release=true. Because the tag existed, the
main-only refusal was skipped, the workflow checked out the tag and published
it to PyPI. These tests pin the guards that close that path.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release-runs.yml"

FORCED_IF = "steps.check_tag.outputs.exists == 'true' && inputs.force_release == 'true'"


def _steps(text):
    """Split the release job into its steps, in order."""
    job = text.split("jobs:\n  release:\n", 1)[1]
    steps = {}
    order = []
    for chunk in job.split("\n      - name: ")[1:]:
        name, _, body = chunk.partition("\n")
        name = name.strip()
        steps[name] = body
        order.append(name)
    return order, steps


def test_forced_release_tag_must_be_main_ancestor_before_the_build():
    text = WORKFLOW_PATH.read_text()
    order, steps = _steps(text)

    assert "Verify forced release tag is on main" in order
    assert order.index("Verify forced release tag is on main") < order.index(
        "Check out existing tag"
    )
    assert order.index("Check out existing tag") < order.index("Build package")

    guard = steps["Verify forced release tag is on main"]
    assert FORCED_IF in guard.split("if:", 1)[1].split("\n")[0]
    assert "git merge-base --is-ancestor" in guard
    assert "refs/remotes/origin/main" in guard
    assert "$TAG^{commit}" in guard
    assert "exit 1" in guard


def test_tag_checkout_stays_on_the_forced_path():
    text = WORKFLOW_PATH.read_text()
    _, steps = _steps(text)
    checkout = steps["Check out existing tag"]
    if_line = checkout.split("if:", 1)[1].split("\n")[0]
    assert FORCED_IF in if_line


def test_manual_releases_off_main_are_refused_with_or_without_a_tag():
    text = WORKFLOW_PATH.read_text()
    order, steps = _steps(text)
    assert "Refuse manual releases outside main" in order
    refuse = steps["Refuse manual releases outside main"]
    head = refuse.split("run:")[0]
    condition = head.split("if:", 1)[1].split("\n")[0].strip()
    assert "github.event_name == 'workflow_dispatch'" in condition
    assert "github.ref != 'refs/heads/main'" in condition
    # The refusal must not depend on whether the tag exists: the forced path
    # used to skip it exactly because its tag existed.
    assert "steps.check_tag" not in head
    assert order.index("Refuse manual releases outside main") < order.index(
        "Check out existing tag"
    )

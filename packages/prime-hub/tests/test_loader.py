"""The Verifiers taskset that runs a stored taskset release (`prime-hub-taskset`)."""

import asyncio
import functools
from pathlib import Path

import pytest
from fake_hub import API

pytest.importorskip("verifiers.v1", reason="needs prime-hub[verifiers]")
pytest.importorskip("harbor", reason="Harbor's task parser needs Python 3.12 or later")

from verifiers.v1.envs.single_agent import SingleAgentEnvConfig  # noqa: E402
from verifiers.v1.utils.loaders import (  # noqa: E402
    environment_class,
    load_environment,
    taskset_class,
)

import prime_hub  # noqa: E402
from prime_hub import IntegrityError, loader  # noqa: E402
from prime_hub.loader import (  # noqa: E402
    HubTaskset,
    HubTasksetConfig,
    HubTasksetEnv,
    TaskUnavailable,
)

IMAGE = "python:3.12-slim"


def write_task(root: Path, name: str, toml: str = f'[environment]\ndocker_image = "{IMAGE}"\n'):
    (root / "environment").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "task.toml").write_text(f'version = "1.0"\n[task]\nname = "{name}"\n{toml}')
    (root / "instruction.md").write_text(f"Do {name}.\n")
    (root / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    (root / "tests" / "test.sh").chmod(0o755)
    return root


@pytest.fixture
def released(client, hub, tmp_path, monkeypatch):
    """A release of four tasks: two that run, one with only a Dockerfile, one on GPUs."""
    options = {"api_key": "test-key", "base_url": API, "transport": hub.transport}
    monkeypatch.setattr(loader, "HubClient", functools.partial(prime_hub.HubClient, **options))
    monkeypatch.setattr(
        loader, "AsyncHubClient", functools.partial(prime_hub.AsyncHubClient, **options)
    )
    folders = [
        write_task(tmp_path / "src/a", "org/a"),
        write_task(tmp_path / "src/b", "org/b"),
        write_task(tmp_path / "src/built", "org/built", toml=""),
        write_task(
            tmp_path / "src/gpu",
            "org/gpu",
            toml=f'[environment]\ndocker_image = "{IMAGE}"\ngpus = 1\n',
        ),
    ]
    (folders[2] / "environment" / "Dockerfile").write_text(f"FROM {IMAGE}\n")
    client.tasks.upload(folders, owner="research").raise_for_failures()
    client.tasksets.get_or_create("research", "set")
    names = ["a", "b", "built", "gpu"]
    client.tasksets.add("research", "set", [f"research/org/{name}" for name in names])
    client.tasksets.release("research", "set")
    hub.requests.clear()
    return hub


def config(tmp_path, **more) -> HubTasksetConfig:
    return HubTasksetConfig(
        id="prime-hub-taskset",
        release="research/set@1",
        download_root=tmp_path / "runs",
        **more,
    )


def downloads(hub) -> int:
    return sum(1 for method, path in hub.requests if path.startswith("/api/v1/hub/task-versions/"))


def test_verifiers_finds_it_by_its_id():
    assert taskset_class("prime-hub-taskset") is HubTaskset
    assert environment_class("prime-hub-taskset") is HubTasksetEnv


@pytest.mark.parametrize("release", ["research/set", "research/set@latest", "set@1", "a b/c@1"])
def test_a_release_has_to_be_pinned(tmp_path, release):
    with pytest.raises(ValueError):
        HubTasksetConfig(id="prime-hub-taskset", release=release)


def test_harbors_own_selectors_are_refused():
    with pytest.raises(ValueError, match="named by `release`"):
        HubTasksetConfig(id="prime-hub-taskset", release="research/set@1", repo="org/repo")


def test_loading_reads_the_manifest_and_no_task(released, tmp_path):
    tasks = list(HubTaskset(config(tmp_path)))
    assert [task.data.name for task in tasks] == ["org/a", "org/b", "org/built", "org/gpu"]
    assert downloads(released) == 0
    first = tasks[0].data
    assert (first.hub_taskset, first.hub_release, first.hub_task, first.hub_task_version) == (
        "research/set",
        1,
        "research/org/a",
        1,
    )
    assert not first.hub_loaded
    assert tasks[0].key == first.hub_task_version_id
    assert not list((tmp_path / "runs").glob("*/tasks/*"))


def test_a_task_is_fetched_once_when_it_first_runs(released, tmp_path):
    taskset = HubTaskset(config(tmp_path))
    tasks = list(taskset)

    async def run():
        both = await asyncio.gather(taskset.materialize(tasks[1]), taskset.materialize(tasks[1]))
        again = await taskset.materialize(tasks[1])
        await taskset.close()
        return both, again

    (one, two), again = asyncio.run(run())
    assert one is two is again
    assert downloads(released) == 1
    data = one.data
    assert data.hub_loaded and data.image == IMAGE
    assert data.hub_task_version_id == tasks[1].data.hub_task_version_id
    assert one.key == tasks[1].key
    assert (Path(data.task_dir) / "instruction.md").read_text() == "Do org/b.\n"
    fetched = sorted(path.name for path in Path(data.task_dir).parent.iterdir())
    assert fetched == ["org--b"]


def test_tasks_are_chosen_by_name(released, tmp_path):
    chosen = list(HubTaskset(config(tmp_path, tasks=["org/b", "research/org/gpu"])))
    assert [task.data.name for task in chosen] == ["org/b", "org/gpu"]
    with pytest.raises(ValueError, match="no such tasks"):
        list(HubTaskset(config(tmp_path, tasks=["org/none"])))


def test_a_task_that_cant_run_says_why(released, tmp_path):
    taskset = HubTaskset(config(tmp_path))
    tasks = list(taskset)

    async def run(task):
        with pytest.raises(TaskUnavailable) as caught:
            await taskset.materialize(task)
        return str(caught.value)

    assert "Dockerfile" in asyncio.run(run(tasks[2]))
    assert "GPUs" in asyncio.run(run(tasks[3]))
    assert set(taskset.skipped) == {"org/built", "org/gpu"}
    # Known not to run: it isn't fetched again.
    before = downloads(released)
    asyncio.run(run(tasks[2]))
    assert downloads(released) == before


def test_its_episode_fails_with_the_reason(released, tmp_path):
    env = load_environment(
        SingleAgentEnvConfig(
            taskset={
                "id": "prime-hub-taskset",
                "release": "research/set@1",
                "download_root": str(tmp_path / "runs"),
            }
        )
    )
    assert isinstance(env, HubTasksetEnv)
    task = list(env.taskset)[2]
    episode = asyncio.run(env.run_episode(task, None))
    assert [error.type for error in episode.errors] == ["TaskUnavailable"]
    assert "Dockerfile" in episode.errors[0].message
    assert episode.task.key == task.data.hub_task_version_id
    assert episode.task.data.hub_release == 1


def test_a_kept_download_is_used_again(released, tmp_path):
    def fetch():
        taskset = HubTaskset(config(tmp_path, reuse_download=True))
        task = list(taskset)[0]

        async def run():
            loaded = await taskset.materialize(task)
            await taskset.close()
            return loaded

        return asyncio.run(run())

    first = fetch()
    released.requests.clear()
    second = fetch()
    assert second.data.task_dir == first.data.task_dir
    # The folder is checked against the manifest's hash, and nothing is downloaded.
    assert not [path for _, path in released.requests if "storage" in path or "/archive" in path]


def test_a_task_that_isnt_the_one_pinned_is_refused(client, released, tmp_path):
    manifest = client.tasksets.manifest("research", "set", 1)
    pinned = manifest.manifest.tasks[0]
    other = manifest.manifest.tasks[1].model_copy(update={"version_id": pinned.version_id})
    with pytest.raises(IntegrityError):
        client.tasksets.download_task(manifest, other, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    item = client.tasksets.download_task(manifest, pinned, tmp_path / "out")
    assert (item.status, item.version_id) == ("downloaded", pinned.version_id)
    assert client.tasksets.download_task(manifest, pinned, tmp_path / "out").status == "skipped"

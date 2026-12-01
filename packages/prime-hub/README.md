# Prime Hub SDK

Store, version and download tasks and tasksets on the Prime Intellect Hub.

A **task** is a folder: a `task.toml`, an instruction, an environment and a test, in
Harbor's format. Each upload with new content becomes the task's next version, and a
version never changes. A **taskset** is a list of tasks. Sealing a **release** pins the
version of each one, so an eval or a training run can name exactly what it ran.

Tasks and tasksets are private to the user or team that owns them.

## Install

```bash
uv add prime-hub   # or: pip install prime-hub
```

The API key is `PRIME_API_KEY`, or the one `prime login` saved.

## Upload

```python
from prime_hub import HubClient, discover

with HubClient() as hub:
    report = hub.tasks.upload(discover("./tasks"), owner="my-team", labels=["swe"])
    report.raise_for_failures()

    hub.tasksets.get_or_create("my-team", "my-set")
    hub.tasksets.add("my-team", "my-set", [f"my-team/{item.name}" for item in report.items])
    release = hub.tasksets.release("my-team", "my-set").release
    print(release.release)  # 1
```

The same content again finds the version it already has, so an interrupted upload can be
run again. A task larger than 8 MiB goes in parts and resumes where it stopped.

Uploads follow `.gitignore` and leave out `.env` files, `.git` and caches. A `.hubignore`
at a task's root has the last word.

## Download

```python
hub.tasks.download("my-team/group/hello", "./hello")      # the latest version
hub.tasks.download("my-team/group/hello@2", "./hello-2")

hub.tasksets.download("my-team", "my-set", "./my-set", release=1)
```

A release is written as `manifest.json`, `paths.json` (each version's folder) and a folder
per task under `tasks/`. Every download is checked against its hashes before its folder
appears. Run again, it checks what is there and downloads the rest. A folder that was
edited is never written over.

To fetch a release's tasks one at a time, each checked against the hashes the release's
manifest pins:

```python
release = hub.tasksets.manifest("my-team", "my-set", 1)
for task in release.manifest.tasks:
    hub.tasksets.download_task(release, task, f"./cache/{task.version_id}")
```

## Run a release as an eval

A taskset release of Harbor tasks runs as a [Verifiers](https://github.com/PrimeIntellect-ai/verifiers)
eval, with nothing to install but this package. It needs Python 3.12 or later, which Harbor's
task parser asks for:

```sh
uv add "prime-hub[verifiers]"
uv run vf-run prime-hub-taskset \
  --env.taskset.release my-team/my-set@1 \
  --env.agent.harness.id bash --env.agent.runtime.type prime \
  -m deepseek/deepseek-v4-flash -n 20 -r 1
```

Or in a config file:

```toml
[env.taskset]
id = "prime-hub-taskset"
release = "my-team/my-set@1"   # always a pinned release
```

- **A release is always pinned.** `my-team/my-set` and `my-team/my-set@latest` are refused,
  since a run of the latest release can't be repeated.
- **Tasks are fetched as they run.** Starting a run reads the release's manifest and nothing
  else. A task's archive is downloaded, checked against the manifest's hashes and parsed
  when its first episode starts, so `-n 20` of a release of 40,000 tasks fetches 20.
- **Every episode names what it ran.** A task's data carries `hub_taskset`, `hub_release`,
  `hub_task` and `hub_task_version`, and its key is the id of the pinned version, so
  results stay comparable when a task is renamed.
- **A task Verifiers can't run fails with the reason:** one that asks for GPUs, one with a
  Dockerfile and no pullable image, one with several steps.
- `--env.taskset.tasks '["group/hello"]'` runs only the tasks named.
- Files go to a new folder under `~/.cache/prime-hub/runs` for each run.
  `--env.taskset.reuse-download true` keeps one copy for each release instead.

## Names

A task is `owner/name`, where `name` can hold `/`: `my-team/group/hello` is the task
`group/hello` of `my-team`. `@2` after it is a version of a task, or a release of a taskset.

## Async

`AsyncHubClient` has the same methods:

```python
from prime_hub import AsyncHubClient

async with AsyncHubClient() as hub:
    await hub.tasks.download("my-team/group/hello", "./hello")
```

## Errors

Every error is a `PrimeHubError`. `HubError` is one the Hub answered: branch on its `code`.
`upload`, `download_many` and a taskset's `download` don't raise for one task's failure:
see the report's `failures`, or call `raise_for_failures()`.

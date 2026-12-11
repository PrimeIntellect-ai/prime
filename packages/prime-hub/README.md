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

To fetch a release's tasks one at a time:

```python
manifest = hub.tasksets.manifest("my-team", "my-set", 1).manifest
for task in manifest.tasks:
    hub.tasks.download_version(task.version_id, f"./cache/{task.version_id}")
```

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

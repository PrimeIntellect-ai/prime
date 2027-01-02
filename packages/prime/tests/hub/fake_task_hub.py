"""A Hub in memory, behind an `httpx.MockTransport`. Uploads are read with the rules
the real one reads them by, and downloads come from links on another host."""

import io
import json
import re
import struct
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from prime_cli.hub import archive

API = "https://api.test"
STORAGE = "https://storage.test"
NOW = "2026-11-30T20:00:00Z"
PART = 5 * 1024 * 1024


def error(status: int, code: str, message: str = "no") -> httpx.Response:
    body = {"error": {"code": code, "message": message, "details": {}}}
    return httpx.Response(status, json=body)


class FakeHub:
    def __init__(self) -> None:
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.tasksets: Dict[str, Dict[str, Any]] = {}
        # Each with the `task_id` and the `retry_key` it was recorded with.
        self.results: List[Dict[str, Any]] = []
        self.objects: Dict[str, bytes] = {}
        self.uploads: Dict[str, Dict[str, Any]] = {}
        self.requests: List[Tuple[str, str]] = []
        self.bodies: List[Any] = []
        # What a test wants answered instead: called with each request.
        self.intercept: Optional[Callable[[httpx.Request], Optional[httpx.Response]]] = None
        self.writable = {"research", "alice"}
        self.username: Optional[str] = "alice"
        self.team_slug: Optional[str] = "research"
        self._lock = threading.RLock()

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def calls(self, method: str, path: str) -> int:
        return sum(1 for m, p in self.requests if m == method and path in p)

    def handle(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            request.read()
            self.requests.append((request.method, request.url.path))
            if self.intercept is not None:
                answer = self.intercept(request)
                if answer is not None:
                    return answer
            if request.url.host == "storage.test":
                return self._storage(request)
            path = request.url.path
            if path == "/api/v1/user/whoami":
                return httpx.Response(200, json={"data": {"slug": self.username}})
            if path == "/api/v1/user/teams":
                teams = [{"teamId": "team-1", "name": "Research", "slug": self.team_slug}]
                return httpx.Response(200, json={"data": teams, "total_count": 1})
            assert request.headers["Authorization"] == "Bearer test-key"
            assert path.startswith("/api/v1/hub/"), path
            return self._hub(request, path[len("/api/v1/hub/") :].split("/"))

    def _storage(self, request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        key = request.url.path[1:]
        if request.method == "GET":
            if key not in self.objects:
                return httpx.Response(403)
            # A stream: a response given its content counts as read already.
            return httpx.Response(200, stream=httpx.ByteStream(self.objects[key]))
        upload_id, number = key.split("/")
        upload = self.uploads[upload_id]
        size = upload["sizes"][int(number) - 1]
        if len(request.content) != size or request.headers["Content-Length"] != str(size):
            return httpx.Response(403)
        upload["parts"][int(number)] = request.content
        return httpx.Response(200)

    # --- the Hub --------------------------------------------------------------

    def _hub(self, request: httpx.Request, parts: List[str]) -> httpx.Response:
        method, head, rest = request.method, parts[0], parts[1:]
        body = None
        if request.headers.get("Content-Type") == "application/json" and request.content:
            body = json.loads(request.content)
            self.bodies.append(body)
        params = request.url.params
        if head == "tasks" and method == "POST":
            return self._batch(rest[0], request.content)
        if head == "task-uploads":
            return self._start(body) if not rest else self._complete(rest[0])
        if head == "tasks" and method == "GET" and not rest:
            return self._list(self.tasks, params)
        if head == "tasks" and method == "PATCH" and len(rest) == 1:
            return self._labels(rest[0], body)
        if head == "tasks":
            return self._task(method, "/".join(rest), params, body)
        if head == "task-results" and method == "POST":
            return self._add_results(rest[0], body)
        if head == "task-results":
            return self._results("/".join(rest), params)
        if head == "task-archives" and method == "POST":
            return self._archives(rest[0], body)
        if head == "task-archives":
            return self._archive_by_name("/".join(rest), params)
        if head == "task-versions":
            return self._archive_by_id(rest)
        assert head == "tasksets", parts
        return self._tasksets(method, rest, params, body)

    def _list(self, rows: Dict[str, Any], params: httpx.QueryParams) -> httpx.Response:
        archived = params.get("archived") == "true"
        found = [
            row
            for row in rows.values()
            if (row["archived_at"] is not None) == archived
            and params.get("owner") in (None, row["owner"])
            and set(params.get_list("label")) <= set(row.get("labels", []))
            and self._has_results(row, params)
        ]
        found.sort(key=lambda row: row["name"])
        start, limit = int(params.get("cursor", 0)), int(params["limit"])
        more = str(start + limit) if start + limit < len(found) else None
        page = [self._public(row) for row in found[start : start + limit]]
        return httpx.Response(200, json={"items": page, "next_cursor": more})

    @staticmethod
    def _public(row: Dict[str, Any]) -> Dict[str, Any]:
        shown = {k: v for k, v in row.items() if k not in ("versions", "members", "releases")}
        if "versions" in row:
            shown["latest_version"] = len(row["versions"])
        else:
            shown["member_count"] = len(row["members"])
            shown["latest_release"] = len(row["releases"]) or None
        return shown

    def _record(self, owner: str, declared: Dict[str, Any], data: bytes) -> Dict[str, Any]:
        try:
            scanned = archive.scan(io.BytesIO(data), max_unpacked=archive.unpacked_limit(len(data)))
        except archive.ArchiveError as exc:
            return {"status": "failed", "error": {"code": "invalid_task", "message": str(exc)}}
        if scanned.sha256 != declared["archive_sha256"]:
            return {"status": "failed", "error": {"code": "archive_mismatch", "message": "no"}}
        if scanned.content_hash != declared["content_hash"]:
            code = "content_hash_mismatch"
            return {"status": "failed", "error": {"code": code, "message": "no"}}
        name = declared["name"]
        key = f"{owner}/{name}"
        task = self.tasks.setdefault(
            key,
            {
                "id": f"task-{len(self.tasks)}",
                "owner": owner,
                "name": name,
                "description": declared.get("description"),
                "labels": sorted(declared.get("labels", [])),
                "task_type": "harbor",
                "archived_at": None,
                "created_at": NOW,
                "updated_at": NOW,
                "versions": [],
            },
        )
        for version in task["versions"]:
            if version["content_hash"] == scanned.content_hash:
                return {"status": "exists", "version": version}
        number = len(task["versions"]) + 1
        version = {
            "id": f"{task['id']}-v{number}",
            "owner": owner,
            "name": name,
            "version": number,
            "task_type": "harbor",
            "content_hash": scanned.content_hash,
            "archive_sha256": scanned.sha256,
            "archive_size": len(data),
            "created_at": NOW,
        }
        task["versions"].append(version)
        self.objects[version["id"]] = data
        return {"status": "created", "version": version}

    def _batch(self, owner: str, body: bytes) -> httpx.Response:
        if owner not in self.writable:
            return error(403, "forbidden")
        (size,) = struct.unpack("!I", body[:4])
        entries = json.loads(body[4 : 4 + size])
        self.bodies.append(entries)
        assert 1 <= len(entries) <= 16
        assert sum(entry["size"] for entry in entries) <= 8 * 1024 * 1024
        offset, results = 4 + size, []
        for entry in entries:
            results.append(self._record(owner, entry, body[offset : offset + entry["size"]]))
            offset += entry["size"]
        assert offset == len(body)
        return httpx.Response(200, json={"results": results})

    def _start(self, body: Dict[str, Any]) -> httpx.Response:
        if body["owner"] not in self.writable:
            return error(403, "forbidden")
        task = self.tasks.get(f"{body['owner']}/{body['name']}")
        for version in task["versions"] if task else []:
            if version["content_hash"] == body["content_hash"]:
                return httpx.Response(200, json={"status": "exists", "version": version})
        upload_id = f"upload-{body['archive_sha256'][:8]}"
        sizes = [PART] * (body["size"] // PART)
        if body["size"] % PART:
            sizes.append(body["size"] % PART)
        upload = self.uploads.setdefault(upload_id, {"body": body, "sizes": sizes, "parts": {}})
        return httpx.Response(
            200,
            json={
                "status": "upload",
                "upload_id": upload_id,
                "part_size": PART,
                "parts": [
                    {
                        "number": number,
                        "size": size,
                        "url": f"{STORAGE}/{upload_id}/{number}",
                        "uploaded": number in upload["parts"],
                    }
                    for number, size in enumerate(sizes, start=1)
                ],
            },
        )

    def _complete(self, upload_id: str) -> httpx.Response:
        upload = self.uploads.get(upload_id)
        if upload is None:
            return error(404, "upload_not_found")
        if len(upload["parts"]) != len(upload["sizes"]):
            return error(409, "upload_incomplete")
        del self.uploads[upload_id]
        data = b"".join(upload["parts"][number] for number in sorted(upload["parts"]))
        result = self._record(upload["body"]["owner"], upload["body"], data)
        return httpx.Response(200, json=result)

    def _labels(self, owner: str, body: Dict[str, Any]) -> httpx.Response:
        rows = [self.tasks.get(f"{owner}/{name}") for name in body["names"]]
        if None in rows:
            return error(404, "tasks_not_found")
        changes = []
        for row in rows:
            assert row is not None
            after = sorted((set(row["labels"]) | set(body["add"])) - set(body["remove"]))
            if after != row["labels"]:
                changes.append({"name": row["name"], "before": row["labels"], "after": after})
                if not body["dry_run"]:
                    row["labels"] = after
        return httpx.Response(
            200,
            json={
                "total": len(rows),
                "updated": len(changes),
                "unchanged": len(rows) - len(changes),
                "dry_run": body["dry_run"],
                "changes": changes,
            },
        )

    def _task(self, method: str, key: str, params: Any, body: Any) -> httpx.Response:
        task = self.tasks.get(key)
        if task is None:
            return error(404, "task_not_found")
        if method == "PATCH":
            if "new_name" in body:
                del self.tasks[key]
                task["name"] = body["new_name"]
                self.tasks[f"{task['owner']}/{task['name']}"] = task
            if "description" in body:
                task["description"] = body["description"]
            if "archived" in body:
                task["archived_at"] = NOW if body["archived"] else None
        number = int(params.get("version", len(task["versions"])))
        if number > len(task["versions"]):
            return error(404, "task_version_not_found")
        version = {**task["versions"][number - 1], "data": {}, "files": {"files": []}}
        return httpx.Response(
            200,
            json={
                **self._public(task),
                "version": version,
                "versions": task["versions"][::-1],
                "version_count": len(task["versions"]),
            },
        )

    def _counting(self, task: Dict[str, Any], number: int) -> List[Dict[str, Any]]:
        """The newest result for each thing measured on a version, newest first."""
        newest: Dict[Any, Dict[str, Any]] = {}
        for row in self.results:
            if (row["task_id"], row["version"]) == (task["id"], number):
                what = (row["author"], row.get("model"), row.get("harness"), row.get("check"))
                newest.pop(what, None)
                newest[what] = row
        return list(newest.values())[::-1]

    def _has_results(self, row: Dict[str, Any], params: httpx.QueryParams) -> bool:
        names = {"model", "harness", "min_passes", "max_passes", "attempts", "check"}
        if not (names | {"check_result", "author"}) & set(params):
            return True
        assert "check_result" not in params or "check" in params
        rows = [
            result
            for result in self._counting(row, len(row["versions"]))
            if params.get("author", result["author"]) == result["author"]
        ]

        def eval_matches(result: Dict[str, Any]) -> bool:
            return (
                result["kind"] == "eval"
                and params.get("model", result["model"]) == result["model"]
                and params.get("harness", result["harness"]) == result["harness"]
                and int(params.get("attempts", result["attempts"])) == result["attempts"]
                and int(params.get("min_passes", 0)) <= result["passes"]
                and result["passes"] <= int(params.get("max_passes", 10**6))
            )

        def check_matches(result: Dict[str, Any]) -> bool:
            came_out = "passed" if result.get("passed") else "failed"
            return (
                result["kind"] == "qc"
                and params["check"] == result["check"]
                and params.get("check_result", came_out) == came_out
            )

        if (names - {"check"}) & set(params) and not any(map(eval_matches, rows)):
            return False
        if "check" in params and not any(map(check_matches, rows)):
            return False
        return bool(rows)

    @staticmethod
    def _public_result(row: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in row.items() if key not in ("task_id", "retry_key")}

    def _add_results(self, owner: str, body: Dict[str, Any]) -> httpx.Response:
        outcomes = []
        for entry in body["results"]:
            if not entry["retry_key"]:
                return error(422, "invalid_request")
            task = self.tasks.get(f"{owner}/{entry['name']}")
            if task is None or entry["version"] > len(task["versions"]):
                return error(404, "task_versions_not_found")
            held = [row for row in self.results if row["retry_key"] == entry["retry_key"]]
            if held and any(held[0][key] != value for key, value in entry.items()):
                return error(409, "retry_key_reused", "Used for another result")
            if not held:
                made = {"id": f"r{len(self.results)}", "author": self.username, "created_at": NOW}
                self.results.append({**entry, **made, "task_id": task["id"]})
            row = held[0] if held else self.results[-1]
            status = "exists" if held else "created"
            outcomes.append({"status": status, "result": self._public_result(row)})
        return httpx.Response(200, json={"results": outcomes})

    def _results(self, key: str, params: httpx.QueryParams) -> httpx.Response:
        task = self.tasks.get(key)
        if task is None:
            return error(404, "task_not_found")
        number = int(params.get("version", len(task["versions"])))
        rows = self._counting(task, number)
        if params.get("history") == "true":
            measured = (task["id"], number)
            rows = [r for r in self.results if (r["task_id"], r["version"]) == measured][::-1]
        start, limit = int(params.get("cursor", 0)), int(params["limit"])
        assert limit <= 100
        more = str(start + limit) if start + limit < len(rows) else None
        page = [self._public_result(row) for row in rows[start : start + limit]]
        return httpx.Response(200, json={"items": page, "next_cursor": more})

    def _link(self, version: Dict[str, Any]) -> httpx.Response:
        url = f"{STORAGE}/{version['id']}"
        return httpx.Response(200, json={"version": version, "url": url, "expires_at": NOW})

    def _archive_by_name(self, key: str, params: Any) -> httpx.Response:
        task = self.tasks.get(key)
        if task is None:
            return error(404, "task_not_found")
        number = int(params.get("version", len(task["versions"])))
        if number > len(task["versions"]):
            return error(404, "task_version_not_found")
        return self._link(task["versions"][number - 1])

    def _archives(self, owner: str, body: Dict[str, Any]) -> httpx.Response:
        assert 1 <= len(body["tasks"]) <= 1000
        results = []
        for asked in body["tasks"]:
            params = {"version": asked["version"]} if "version" in asked else {}
            answer = self._archive_by_name(f"{owner}/{asked['name']}", params).json()
            answer.pop("expires_at", None)
            results.append({"version": None, "url": None, "error": None, **answer})
        return httpx.Response(200, json={"results": results, "expires_at": NOW})

    def _archive_by_id(self, rest: List[str]) -> httpx.Response:
        for task in self.tasks.values():
            for version in task["versions"]:
                if version["id"] == rest[0]:
                    return self._link(version)
        return error(404, "task_version_not_found")

    def _tasksets(self, method: str, rest: List[str], params: Any, body: Any) -> httpx.Response:
        if not rest:
            if method == "GET":
                return self._list(self.tasksets, params)
            key = f"{body['owner']}/{body['name']}"
            if key in self.tasksets:
                return error(409, "taskset_exists")
            named = {
                re.sub(r"[-_.]+", "-", task["name"]).lower()
                for task in self.tasks.values()
                if task["owner"] == body["owner"]
            }
            if body["name"] in named:
                return error(409, "name_taken")
            self.tasksets[key] = {
                "id": f"set-{len(self.tasksets)}",
                "owner": body["owner"],
                "name": body["name"],
                "description": body.get("description"),
                "task_type": "harbor",
                "archived_at": None,
                "created_at": NOW,
                "updated_at": NOW,
                "members": [],
                "releases": [],
            }
            return httpx.Response(201, json=self._public(self.tasksets[key]))
        taskset = self.tasksets.get("/".join(rest[:2]))
        if taskset is None:
            return error(404, "taskset_not_found")
        rest = rest[2:]
        if not rest:
            if method == "PATCH":
                if "description" in body:
                    taskset["description"] = body["description"]
                if "archived" in body:
                    taskset["archived_at"] = NOW if body["archived"] else None
            return httpx.Response(200, json=self._public(taskset))
        if taskset["archived_at"] and method != "GET":
            return error(409, "taskset_archived")
        if rest == ["members"]:
            return self._members(method, taskset, params, body)
        if rest == ["releases"] and method == "POST":
            return self._seal(taskset)
        if rest == ["releases"]:
            page = [release["public"] for release in taskset["releases"][::-1]]
            return httpx.Response(200, json={"items": page, "next_cursor": None})
        return self._release(taskset, rest[1], rest[2:], params)

    def _members(self, method: str, taskset: Any, params: Any, body: Any) -> httpx.Response:
        members = taskset["members"]
        if method == "GET":
            start, limit = int(params.get("cursor", 0)), int(params["limit"])
            items = [
                {
                    "position": position,
                    "task": {
                        "owner": self.tasks[key]["owner"],
                        "name": self.tasks[key]["name"],
                        "latest_version": len(self.tasks[key]["versions"]),
                    },
                }
                for position, key in members[start : start + limit]
            ]
            more = str(start + limit) if start + limit < len(members) else None
            return httpx.Response(200, json={"items": items, "next_cursor": more})
        owner = body.get("task_owner", taskset["owner"])
        adds = [f"{owner}/{name}" for name in body.get("add", [])]
        if any(key not in self.tasks for key in adds):
            return error(404, "tasks_not_found")
        gone = {f"{owner}/{name}" for name in body.get("remove", [])}
        places = set(body.get("remove_positions", []))
        kept = [(p, key) for p, key in members if key not in gone and p not in places]
        removed, added = len(members) - len(kept), 0
        last = max([position for position, _ in members], default=0)
        for key in adds:
            if all(key != held for _, held in kept):
                added += 1
                kept.append((last + added, key))
        taskset["members"] = kept
        return httpx.Response(
            200, json={"added": added, "removed": removed, "member_count": len(kept)}
        )

    def _seal(self, taskset: Any) -> httpx.Response:
        pinned = [
            (position, self.tasks[key]["versions"][-1]) for position, key in taskset["members"]
        ]
        if not pinned:
            return error(409, "taskset_empty")
        releases = taskset["releases"]
        if releases and releases[-1]["pinned"] == pinned:
            return httpx.Response(
                200, json={"status": "unchanged", "release": releases[-1]["public"]}
            )
        number = len(releases) + 1
        manifest = archive.canonical(
            {
                "schema": "prime-hub-taskset-release-v1",
                "taskset": {"owner": taskset["owner"], "name": taskset["name"]},
                "release": number,
                "task_type": "harbor",
                "tasks": [
                    {
                        "position": position,
                        "owner": version["owner"],
                        "name": version["name"],
                        "version": version["version"],
                        "version_id": version["id"],
                        "content_hash": version["content_hash"],
                        "archive_sha256": version["archive_sha256"],
                        "archive_size": version["archive_size"],
                    }
                    for position, version in pinned
                ],
            }
        )
        key = f"{taskset['id']}-{number}.json"
        self.objects[key] = manifest
        public = {
            "id": f"{taskset['id']}-r{number}",
            "owner": taskset["owner"],
            "name": taskset["name"],
            "release": number,
            "description": None,
            "member_count": len(pinned),
            "manifest_sha256": archive.digest(manifest),
            "created_at": NOW,
        }
        releases.append({"public": public, "pinned": pinned, "key": key})
        return httpx.Response(200, json={"status": "created", "release": public})

    def _release(
        self, taskset: Any, ref: str, rest: List[str], params: httpx.QueryParams
    ) -> httpx.Response:
        releases = taskset["releases"]
        number = len(releases) if ref == "latest" else int(ref)
        if not 1 <= number <= len(releases):
            return error(404, "taskset_release_not_found")
        release = releases[number - 1]
        if not rest:
            return httpx.Response(200, json=release["public"])
        if rest == ["manifest"]:
            url = f"{STORAGE}/{release['key']}"
            return httpx.Response(
                200, json={"release": release["public"], "url": url, "expires_at": NOW}
            )
        start, limit = int(params.get("cursor", 0)), int(params.get("limit", 1000))
        page = release["pinned"][start : start + limit]
        more = str(start + limit) if start + limit < len(release["pinned"]) else None
        items = [
            {
                "position": position,
                "version_id": version["id"],
                "archive_sha256": version["archive_sha256"],
                "archive_size": version["archive_size"],
                "url": f"{STORAGE}/{version['id']}",
            }
            for position, version in page
        ]
        return httpx.Response(
            200, json={"release": number, "items": items, "next_cursor": more, "expires_at": NOW}
        )

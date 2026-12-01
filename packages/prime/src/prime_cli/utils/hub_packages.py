"""The Hub's packages, for `prime hub`."""

import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional

from prime_hub.http import HubHTTP, segment

_PAGE = 100


def is_package(folder: Path) -> bool:
    """A `pyproject.toml` that only configures tools doesn't make a package."""
    try:
        data = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return True
    return "project" in data or "build-system" in data


class Packages:
    def __init__(self, http: HubHTTP):
        self._http = http

    def list(self, *, owner: Optional[str], limit: Optional[int]) -> List[Dict[str, Any]]:
        params = {"sort": "updated", **({"owner": owner} if owner else {})}
        return [_summary(item) for item in self._pages("/packages", params, limit)]

    def get(self, owner: str, name: str) -> Dict[str, Any]:
        found = self._http.request("GET", f"/packages/{segment(owner)}/{segment(name)}")
        return {
            **_summary(found),
            "license": found.get("license"),
            "framework": found.get("framework"),
            "stars": found.get("bookmark_count"),
            "installs": found.get("install_count"),
            "release_count": found.get("release_count"),
        }

    def releases(self, owner: str, name: str, *, limit: Optional[int]) -> List[Dict[str, Any]]:
        path = f"/packages/{segment(owner)}/{segment(name)}/releases"
        return [_release(item) for item in self._pages(path, {}, limit)]

    def release(self, owner: str, name: str, version: str) -> Dict[str, Any]:
        path = f"/packages/{segment(owner)}/{segment(name)}/releases/{segment(version)}"
        return _release(self._http.request("GET", path))

    def _pages(
        self, path: str, params: Dict[str, Any], limit: Optional[int]
    ) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        while limit is None or len(items) < limit:
            size = _PAGE if limit is None else min(_PAGE, limit - len(items))
            query = {**params, "limit": size, **({"cursor": cursor} if cursor else {})}
            page = self._http.request("GET", path, params=query)
            items.extend(page["items"])
            cursor = page.get("next_cursor")
            if not cursor:
                break
        return items


def _summary(package: Dict[str, Any]) -> Dict[str, Any]:
    owner, latest = package["owner"], package.get("latest") or {}
    return {
        "id": package["id"],
        "owner": owner.get("slug") or owner.get("name"),
        "name": package["name"],
        "description": package.get("description"),
        "kinds": package.get("kinds") or [],
        "visibility": package.get("visibility"),
        "tags": package.get("tags") or [],
        "latest_version": latest.get("display_version"),
        "created_at": package["created_at"],
        "updated_at": package["updated_at"],
    }


def _release(release: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": release["id"],
        "version": release.get("display_version"),
        "content_hash": release["content_hash"],
        "kinds": list(dict.fromkeys(item["kind"] for item in release.get("components") or [])),
        "framework": release.get("framework"),
        "yanked": bool(release.get("yanked")),
        "created_at": release["created_at"],
    }

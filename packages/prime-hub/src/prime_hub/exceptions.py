"""Exceptions for the Prime Hub SDK.

The Hub answers every error as `{"error": {"code", "message", "details"}}`, so
branch on `HubError.code` rather than on the message.
"""

from typing import Any, Dict, Optional

import httpx


class PrimeHubError(Exception):
    """Base exception for the Prime Hub SDK."""


class TaskFolderError(PrimeHubError, ValueError):
    """A local folder or a name can't be used as it is."""


class TransportError(PrimeHubError):
    """No answer arrived from the Hub, or from the storage its links point at."""


class StorageError(PrimeHubError):
    """The storage refused a link the Hub signed."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class IntegrityError(PrimeHubError):
    """Downloaded bytes aren't the ones the Hub described."""


class HubError(PrimeHubError):
    """An error the Hub answered."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


class UnauthorizedError(HubError):
    """401: no API key, or one that isn't accepted."""


class ForbiddenError(HubError):
    """403: the key is valid, but this isn't allowed."""


class NotFoundError(HubError):
    """404: nothing by that name that you can read."""


class ConflictError(HubError):
    """409: the request doesn't fit what is stored, such as an archived task."""


class RateLimitedError(HubError):
    """429: still refused after waiting."""


_BY_STATUS = {
    401: UnauthorizedError,
    403: ForbiddenError,
    404: NotFoundError,
    409: ConflictError,
    429: RateLimitedError,
}


def error_from(response: httpx.Response) -> HubError:
    status = response.status_code
    try:
        error = response.json()["error"]
        code, message = str(error["code"]), str(error["message"])
        details = error.get("details") or {}
    except (ValueError, KeyError, TypeError, AttributeError):
        # A proxy in front of the Hub, or an older deployment without the route.
        code, details = "http_error", {}
        message = response.text.strip()[:300] or response.reason_phrase or f"HTTP {status}"
    if code == "invalid_request" and isinstance(details.get("errors"), list):
        problems = [
            f"{'.'.join(str(part) for part in item.get('loc', []))}: {item.get('msg')}"
            for item in details["errors"][:5]
            if isinstance(item, dict)
        ]
        if problems:
            message = f"{message}: {'; '.join(problems)}"
    return _BY_STATUS.get(status, HubError)(status, code, message, details)

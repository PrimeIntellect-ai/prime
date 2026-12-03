"""Graceful reboot requests for the nodes of a dedicated Model Factory cluster.

Contract: ``POST /api/v1/model-factory/clusters/{cluster_id}/nodes/{node_name}/reboot``
with body ``{"confirmNodeName": <node_name>}``; a 200 carries
``{"nodeName", "requestedAt"}``. github.com/PrimeIntellect-ai/platform PR #8988.
Auth: an owner-issued API key with the ``factory:write`` scope, whose user is an
ADMIN of the cluster's team; rate limited to 10 requests per minute.

The server only marks the node; the cluster's own maintenance flow drains it
from Slurm and Kubernetes, reboots it and re-validates it. Status codes:

- 401: no or invalid key, a system-issued key, or no ``factory:write`` scope
- 400: the confirmation is missing or differs from the node name, or the node
  cannot be rebooted (a control-plane node)
- 403: the caller is a member of the cluster's team but not a team admin, or banned
- 404: unknown cluster or node, or not a member of the cluster's team
- 409: a reboot is already pending for this node
- 422: node reboot is not available on this cluster (``reboot_supported`` is
  false on its ``GET /api/v1/factory/status`` entry)
- 429: rate limited
- 503: the cluster could not be reached
"""

import re
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote

import httpx

from prime_cli.core import APIClient, APIError
from prime_cli.core.client import UnauthorizedError

# A Kubernetes node name (DNS-1123 subdomain), the rule the server applies to
# the path segment.
NODE_NAME = re.compile(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*")
MAX_NODE_NAME = 253

_HTTP_PREFIX = re.compile(r"HTTP (\d{3})\b")
# The server's own `detail` is a short sentence written for customers; anything
# longer or multi-line is not passed through.
_MAX_DETAIL = 300


def is_node_name(value: str) -> bool:
    return len(value) <= MAX_NODE_NAME and NODE_NAME.fullmatch(value) is not None


class NodeRebootRequestError(APIError):
    """A refused reboot request.

    ``status_code`` is the HTTP status (``None`` when no response arrived);
    ``api_message`` is the server's ``detail`` string when it sent one,
    never a raw body.
    """

    def __init__(
        self, message: str, status_code: Optional[int], api_message: Optional[str]
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.api_message = api_message


def _http_failure(error: APIError) -> Tuple[Optional[int], Optional[str]]:
    """The status and the server's ``detail`` sentence behind a failed request."""
    cause = error.__cause__ or error.__context__
    if isinstance(cause, httpx.HTTPStatusError):
        detail: Optional[str] = None
        try:
            body = cause.response.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and isinstance(body.get("detail"), str):
            text = body["detail"].strip()
            if text and len(text) <= _MAX_DETAIL and "\n" not in text:
                detail = text
        return cause.response.status_code, detail
    match = _HTTP_PREFIX.match(str(error))
    return (int(match.group(1)) if match else None), None


class FactoryNodeRebootClient:
    """Client for Model Factory node reboot requests."""

    def __init__(self, client: APIClient) -> None:
        self.client = client

    def request_reboot(
        self, cluster_id: str, node_name: str, confirm_node_name: str
    ) -> Dict[str, Any]:
        """Ask for a graceful reboot of one node; returns the raw response.

        The server re-checks that ``confirm_node_name`` equals ``node_name``
        exactly and that the caller is an admin of the cluster's team.
        """
        endpoint = (
            f"/model-factory/clusters/{quote(cluster_id, safe='')}"
            f"/nodes/{quote(node_name, safe='')}/reboot"
        )
        try:
            return self.client.post(endpoint, json={"confirmNodeName": confirm_node_name})
        except ValueError as exc:
            raise APIError("Node reboot API returned a malformed response body.") from exc
        except UnauthorizedError:
            raise
        except APIError as exc:
            status, detail = _http_failure(exc)
            raise NodeRebootRequestError(str(exc), status, detail) from exc


__all__ = [
    "FactoryNodeRebootClient",
    "NodeRebootRequestError",
    "is_node_name",
]

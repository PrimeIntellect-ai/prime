"""Reservation log API client (`prime factory k8s logs`).

Container logs of the namespaces behind a caller's Kubernetes reservation
grants, under `/factory/k8s/logs`. The platform decides which namespaces the
caller may read and clamps each one to the lifetime of its grant; the client
only passes filters through.
"""

from typing import Any, Dict, Iterator, Optional

import httpx

from prime_cli.core import APIClient, APIError
from prime_cli.core.client import APITimeoutError, _build_cli_http_error

# Log queries scan the log store, which can outlast the default 30s.
QUERY_TIMEOUT = httpx.Timeout(90.0, connect=10.0)
# The stream sends a heartbeat every 15s, so a read this long means the
# connection is gone rather than quiet.
STREAM_TIMEOUT = httpx.Timeout(10.0, read=60.0)

MALFORMED = "The log API returned a malformed response body."


class LogStreamInterrupted(APIError):
    """The stream connection failed or dropped; reconnecting may work."""


class FactoryK8sLogsClient:
    def __init__(self, client: APIClient) -> None:
        self.client = client

    def targets(self, cluster: str) -> Dict[str, Any]:
        """{cluster, scope, namespaces: [{namespace, pool_id, user_email, ...}]}."""
        return self._get("/factory/k8s/logs/targets", {"cluster": cluster})

    def query(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """One page: {lines: [...], next_cursor, truncated, namespaces}."""
        data = self._get("/factory/k8s/logs", params)
        if not isinstance(data.get("lines", []), list):
            raise APIError(MALFORMED)
        return data

    def stream(self, params: Dict[str, Any]) -> Iterator[str]:
        """The stream's NDJSON lines, raw, until the server ends it.

        An HTTP error status raises the same errors as any other request; a
        connection that fails or drops raises LogStreamInterrupted.
        """
        api = self.client
        api._check_auth_required()
        url = f"{api.base_url}/api/v1/factory/k8s/logs/stream"
        try:
            with api.client.stream("GET", url, params=params, timeout=STREAM_TIMEOUT) as response:
                if response.is_error:
                    response.read()
                    try:
                        response.raise_for_status()
                    except httpx.HTTPStatusError as e:
                        source = getattr(api.config, "api_key_source", "none")
                        raise _build_cli_http_error(e, api_key_source=source) from e
                for line in response.iter_lines():
                    if line.strip():
                        yield line
        except httpx.TransportError as e:
            raise LogStreamInterrupted(
                "Lost the connection to the log stream; check your connection and try again."
            ) from e

    def _get(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            data = self.client.get(endpoint, params=params, timeout=QUERY_TIMEOUT)
        except ValueError as e:
            raise APIError(MALFORMED) from e
        except APITimeoutError as e:
            raise APITimeoutError(
                "The log query timed out. Narrow it with --since, --namespace or --pod."
            ) from e
        return data


def build_params(
    *,
    cluster: str,
    pool_id: Optional[str] = None,
    namespace: Optional[str] = None,
    pod: Optional[str] = None,
    container: Optional[str] = None,
    all_namespaces: bool = False,
    since: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    """Query parameters shared by the query and the stream; unset ones are
    left out so the platform's defaults apply."""
    params: Dict[str, Any] = {"cluster": cluster}
    optional = {
        "pool_id": pool_id,
        "namespace": namespace,
        "pod": pod,
        "container": container,
        "since": since,
        "start": start,
        "end": end,
        "search": search,
    }
    params.update({k: v for k, v in optional.items() if v is not None and v != ""})
    if all_namespaces:
        params["all"] = "true"
    return params

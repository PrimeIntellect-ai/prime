import re
import sys
from contextlib import suppress
from typing import Any, Dict, Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from prime_tunnel.core.config import Config
from prime_tunnel.exceptions import (
    TunnelAuthError,
    TunnelError,
    TunnelLimitReachedError,
    TunnelTimeoutError,
)
from prime_tunnel.models import TunnelAccess, TunnelInfo, TunnelListPage

# Retry configuration for transient connection errors
# Note: TimeoutException is NOT included because the request may have been processed
RETRYABLE_EXCEPTIONS = (
    httpx.RemoteProtocolError,
    httpx.ConnectError,
    httpx.PoolTimeout,
)

# Idempotent requests (GET, DELETE) can also retry on timeouts since
# re-issuing the same request has no side effects
IDEMPOTENT_RETRYABLE_EXCEPTIONS = RETRYABLE_EXCEPTIONS + (httpx.TimeoutException,)


def _default_user_agent() -> str:
    """Build default User-Agent string."""
    from prime_tunnel import __version__

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return f"prime-tunnel/{__version__} python/{python_version}"


class TunnelClient:
    """Client for interacting with Prime Tunnel API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        user_agent: Optional[str] = None,
        timeout: float = 30.0,
    ):
        """
        Initialize the tunnel client.

        Args:
            api_key: Optional API key (defaults to config)
            user_agent: Optional custom User-Agent string
            timeout: Request timeout in seconds
        """
        self.config = Config()
        self.api_key = api_key or self.config.api_key
        self.base_url = self.config.base_url
        self._timeout = timeout

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["User-Agent"] = user_agent if user_agent else _default_user_agent()

        self._client: Optional[httpx.AsyncClient] = None
        self._headers = headers

    def _check_auth_required(self) -> None:
        """Check if API key is configured."""
        if not self.api_key:
            raise TunnelError("No API key configured. Set PRIME_API_KEY environment variable.")

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                headers=self._headers,
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    @retry(
        retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.1, min=0.1, max=2),
        reraise=True,
    )
    async def _request_with_retry(
        self,
        method: str,
        url: str,
        json: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        """Make async HTTP request with retry on transient connection errors.

        Used for non-idempotent requests (POST) where timeouts are NOT retried
        because the server may have already processed the request.
        """
        client = await self._get_client()
        return await client.request(method, url, json=json, params=params)

    @retry(
        retry=retry_if_exception_type(IDEMPOTENT_RETRYABLE_EXCEPTIONS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.1, min=0.1, max=2),
        reraise=True,
    )
    async def _idempotent_request_with_retry(
        self,
        method: str,
        url: str,
        json: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        """Make async HTTP request with retry on transient errors including timeouts.

        Used for idempotent requests (GET, DELETE) where retrying after a timeout
        is safe because the operation has no additional side effects.
        """
        client = await self._get_client()
        return await client.request(method, url, json=json, params=params)

    async def _handle_response(self, response: httpx.Response, operation: str) -> Dict[str, Any]:
        """Handle response and raise appropriate errors."""
        if response.status_code == 401:
            raise TunnelAuthError("API key unauthorized. Check PRIME_API_KEY.")
        elif response.status_code == 402:
            raise TunnelAuthError("Payment required. Check billing status.")
        elif response.status_code == 404:
            return {}  # Handle 404 specially in callers
        elif response.status_code == 400:
            try:
                error_detail = response.json().get("detail", response.text)
            except Exception:
                error_detail = response.text
            error_detail = str(error_detail)
            if "maximum number of" in error_detail.lower():
                raise TunnelLimitReachedError(error_detail)
            raise TunnelError(f"Failed to {operation}: {error_detail}")
        elif response.status_code >= 400:
            try:
                error_detail = response.json().get("detail", response.text)
            except Exception:
                error_detail = response.text
            raise TunnelError(f"Failed to {operation}: {error_detail}")

        if response.status_code == 204:
            return {}

        return response.json()

    async def create_tunnel(
        self,
        local_port: int,
        name: Optional[str] = None,
        team_id: Optional[str] = None,
        labels: Optional[list[str]] = None,
        http_user: Optional[str] = None,
        access: Optional[TunnelAccess] = None,
    ) -> TunnelInfo:
        """
        Register a new tunnel with the backend.

        Args:
            local_port: Local port the tunnel will forward to
            name: Optional friendly name for the tunnel
            team_id: Optional team ID for team tunnels
            labels: Optional labels for organizing tunnels
            http_user: Optional HTTP basic auth username for tunnel traffic.
                Setting this enables auth; the password is auto-generated by
                the backend and returned once in the TunnelInfo.
            access: Require Prime sign-in for the creator ("owner") or
                members of the selected team ("team"). Incompatible with http_user.

        Returns:
            TunnelInfo with connection details

        Raises:
            TunnelAuthError: If authentication fails
            TunnelError: If registration fails
        """
        self._check_auth_required()

        if team_id is None:
            team_id = self.config.team_id

        url = f"{self.base_url}/api/v1/tunnel"
        payload: Dict[str, Any] = {"local_port": local_port}
        if access is not None:
            if access not in ("owner", "team"):
                raise TunnelError("access must be 'owner' or 'team'")
            if http_user is not None:
                raise TunnelError("Cannot combine access and http_user")
            if access == "team" and not (team_id and team_id.strip()):
                raise TunnelError("Team access requires a team ID. Set team_id or PRIME_TEAM_ID.")
            payload["access"] = access
        if name:
            payload["name"] = name
        if team_id:
            payload["teamId"] = team_id
        if labels:
            payload["labels"] = labels
        if http_user is not None:
            if (
                not isinstance(http_user, str)
                or not 1 <= len(http_user) <= 64
                or ":" in http_user
                or not all("!" <= ch <= "~" for ch in http_user)
            ):
                raise TunnelError(
                    "http_user must be 1–64 printable ASCII characters without spaces or ':'"
                )
            payload["http_user"] = http_user

        try:
            response = await self._request_with_retry("POST", url, json=payload)
        except httpx.TimeoutException as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except TimeoutError as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            raise TunnelError(f"Failed to connect to API: {e}") from e

        data = await self._handle_response(response, "create tunnel")
        if not data:
            raise TunnelError("Failed to create tunnel: unexpected empty response")

        info = TunnelInfo(**data)
        prime_mismatch = access is not None and (
            info.access != access
            or info.team_id != (team_id or None)
            or not re.fullmatch(rf"p-{access}-[0-9a-f]{{32}}", info.tunnel_id)
        )
        basic_mismatch = http_user is not None and (
            info.access is not None
            or info.http_user != http_user
            or not (info.http_password or "").strip()
        )
        if prime_mismatch or basic_mismatch:
            with suppress(TunnelError):
                await self.delete_tunnel(info.tunnel_id)
            mode = "HTTP Basic auth" if basic_mismatch else "Prime tunnel access"
            raise TunnelAuthError(f"Server did not confirm the requested {mode}")
        return info

    async def get_tunnel(self, tunnel_id: str) -> Optional[TunnelInfo]:
        """
        Get tunnel status by ID.

        Args:
            tunnel_id: The tunnel identifier

        Returns:
            TunnelInfo if found, None otherwise
        """
        self._check_auth_required()

        url = f"{self.base_url}/api/v1/tunnel/{tunnel_id}"

        try:
            response = await self._idempotent_request_with_retry("GET", url)
        except httpx.TimeoutException as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except TimeoutError as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            raise TunnelError(f"Failed to connect to API: {e}") from e

        if response.status_code == 404:
            return None

        data = await self._handle_response(response, "get tunnel")
        return TunnelInfo(
            tunnel_id=data["tunnel_id"],
            hostname=data["hostname"],
            url=data["url"],
            frp_token="",  # Token not returned on status check
            server_host="",
            server_port=7000,
            name=data.get("name"),
            local_port=data.get("local_port"),
            labels=data.get("labels", []),
            http_user=data.get("http_user"),
            access=data.get("access"),
            expires_at=data["expires_at"],
            user_id=data.get("user_id"),
            team_id=data.get("team_id"),
            status=data.get("status"),
            created_at=data.get("created_at"),
            connected_at=data.get("connected_at"),
            terminated_at=data.get("terminated_at"),
        )

    async def delete_tunnel(self, tunnel_id: str) -> bool:
        """
        Delete a tunnel.

        Args:
            tunnel_id: The tunnel identifier

        Returns:
            True if deleted successfully
        """
        self._check_auth_required()

        url = f"{self.base_url}/api/v1/tunnel/{tunnel_id}"

        try:
            response = await self._idempotent_request_with_retry("DELETE", url)
        except httpx.TimeoutException as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except TimeoutError as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            raise TunnelError(f"Failed to connect to API: {e}") from e

        if response.status_code == 404:
            return False

        await self._handle_response(response, "delete tunnel")
        return True

    async def bulk_delete_tunnels(
        self,
        tunnel_ids: Optional[list[str]] = None,
        labels: Optional[list[str]] = None,
        status: Optional[str] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
        all_users: bool = False,
    ) -> dict:
        """Bulk delete multiple tunnels."""
        self._check_auth_required()

        if all_users and not team_id:
            raise TunnelError("all_users requires a team ID")
        if status and tunnel_ids:
            raise TunnelError("status cannot be combined with tunnel_ids")

        url = f"{self.base_url}/api/v1/tunnel"
        payload: Dict[str, Any] = {"all_users": all_users}
        if tunnel_ids:
            payload["tunnel_ids"] = tunnel_ids
        if labels:
            payload["labels"] = labels
        if status:
            payload["status"] = status
        if team_id:
            payload["teamId"] = team_id
        if user_id:
            payload["userId"] = user_id

        try:
            response = await self._idempotent_request_with_retry("DELETE", url, json=payload)
        except httpx.TimeoutException as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except TimeoutError as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            raise TunnelError(f"Failed to connect to API: {e}") from e

        return await self._handle_response(response, "bulk delete tunnels")

    async def list_tunnels_page(
        self,
        team_id: Optional[str] = None,
        labels: Optional[list[str]] = None,
        status: Optional[str] = None,
        page: int = 1,
        per_page: int = 50,
        sort_by: str = "createdAt",
        sort_order: str = "desc",
    ) -> TunnelListPage:
        """
        List tunnels for the current user with pagination metadata.

        Args:
            team_id: Optional team ID to include team tunnels

        Returns:
            TunnelListPage with the tunnels for this page plus total/has_next.
        """
        self._check_auth_required()

        if team_id is None:
            team_id = self.config.team_id

        url = f"{self.base_url}/api/v1/tunnel"
        params: Dict[str, Any] = {
            "page": page,
            "perPage": per_page,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        if team_id:
            params["teamId"] = team_id
        if labels:
            params["labels"] = labels
        if status:
            params["status"] = status

        try:
            response = await self._idempotent_request_with_retry("GET", url, params=params)
        except httpx.TimeoutException as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except TimeoutError as e:
            raise TunnelTimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            raise TunnelError(f"Failed to connect to API: {e}") from e

        data = await self._handle_response(response, "list tunnels")
        tunnels = []
        for t in data.get("tunnels", []):
            tunnels.append(
                TunnelInfo(
                    tunnel_id=t["tunnel_id"],
                    hostname=t["hostname"],
                    url=t["url"],
                    frp_token="",
                    server_host="",
                    server_port=7000,
                    name=t.get("name"),
                    local_port=t.get("local_port"),
                    labels=t.get("labels", []),
                    http_user=t.get("http_user"),
                    access=t.get("access"),
                    expires_at=t["expires_at"],
                    user_id=t.get("user_id"),
                    team_id=t.get("team_id"),
                    status=t.get("status"),
                    created_at=t.get("created_at"),
                    connected_at=t.get("connected_at"),
                    terminated_at=t.get("terminated_at"),
                )
            )
        return TunnelListPage(
            tunnels=tunnels,
            total=data.get("total", len(tunnels)),
            page=data.get("page", page),
            per_page=data.get("per_page", per_page),
            has_next=data.get("has_next", False),
        )

    async def list_tunnels(
        self,
        team_id: Optional[str] = None,
        labels: Optional[list[str]] = None,
        status: Optional[str] = None,
        page: int = 1,
        per_page: int = 50,
        sort_by: str = "createdAt",
        sort_order: str = "desc",
    ) -> list[TunnelInfo]:
        """List all tunnels for the current user."""
        result = await self.list_tunnels_page(
            team_id=team_id,
            labels=labels,
            status=status,
            page=page,
            per_page=per_page,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        return result.tunnels

    async def __aenter__(self) -> "TunnelClient":
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

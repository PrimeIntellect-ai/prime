import sys
from typing import Any, Dict, Optional, Union

import httpx

from .config import Config


def _record_api_failure(status_code: Optional[int] = None, category: Optional[str] = None) -> None:
    """Note the failure on the active telemetry invocation; never raises."""
    try:
        from ..utils import telemetry

        telemetry.record_api_failure(status_code, category)
    except Exception:
        pass


def _record_api_success() -> None:
    """Clear an earlier recorded failure that the command recovered from."""
    try:
        from ..utils import telemetry

        telemetry.record_api_success()
    except Exception:
        pass


def default_user_agent() -> str:
    """Build default User-Agent string for prime-cli"""
    from prime_cli import __version__

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return f"prime-cli/{__version__} python/{python_version}"


class APIError(Exception):
    """Base API exception"""

    pass


class UnauthorizedError(APIError):
    """Raised when API returns 401 unauthorized"""

    pass


class NotFoundError(APIError):
    """Raised when API returns 404 not found.

    Surfaced as a typed exception so callers can branch on
    'resource missing' without string-matching the message — used by
    e.g. `prime train delete` to distinguish 'not a hosted run, try
    LoRA' from genuine errors.
    """

    pass


class MethodNotAllowedError(APIError):
    """Raised when API returns 405 method not allowed"""

    pass


class PaymentRequiredError(APIError):
    """Raised when API returns 402 payment required"""

    pass


class ServerError(APIError):
    """Raised when API returns a 5xx status"""

    pass


_STATUS_ERRORS = {404: NotFoundError, 405: MethodNotAllowedError}


def is_http_status(error: BaseException, code: int) -> bool:
    """Status check by attribute; falls back to the message without its request_id suffix,
    which is hex and can contain the digits of any status code."""
    status = getattr(error, "status_code", None)
    if status is not None:
        return status == code
    return str(code) in str(error).split("request_id:")[0]


def _extract_cli_error_info(response: httpx.Response) -> tuple[str, Optional[str]]:
    """Extract human-readable error message and request_id from an HTTP error response."""
    request_id = response.headers.get("x-request-id") or None
    content_type = (response.headers.get("content-type") or "").lower()
    raw_text = response.text or ""
    stripped = raw_text.lstrip()
    if "text/html" in content_type or stripped[:20].lower().startswith(
        ("<!doctype html", "<html", "<head", "<body")
    ):
        if response.status_code == 403:
            return "Blocked at edge (HTTP 403)", request_id
        if response.status_code == 429:
            return "Rate limited at edge (HTTP 429)", request_id
        return f"Edge error (HTTP {response.status_code})", request_id
    try:
        parsed = response.json()
    except ValueError:
        return raw_text.strip(), request_id
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            request_id = err.get("request_id") or err.get("requestId") or request_id
            msg = err.get("message") or parsed.get("detail") or ""
            return str(msg).strip(), request_id
        if isinstance(err, str):
            request_id = parsed.get("requestId") or parsed.get("request_id") or request_id
            msg = parsed.get("message") or parsed.get("detail") or err
            return str(msg).strip(), request_id
        if "detail" in parsed and not isinstance(parsed["detail"], list):
            request_id = parsed.get("request_id") or parsed.get("requestId") or request_id
            return str(parsed["detail"]).strip(), request_id
    return raw_text.strip(), request_id


def _build_cli_http_error(
    e: httpx.HTTPStatusError,
    *,
    api_key_source: str,
    base_url: str,
) -> APIError:
    status_code = e.response.status_code
    server_msg, request_id = _extract_cli_error_info(e.response)
    # Cap like the SDK: a proxy page should not be printed in full.
    server_msg = server_msg[:500]
    req_suffix = f" (request_id: {request_id})" if request_id else ""

    if status_code == 401:
        hint = (
            "Unset or update PRIME_API_KEY, or check your token permissions."
            if api_key_source == "PRIME_API_KEY env var"
            else "Check token permissions, generate a new key at "
            "https://app.primeintellect.ai/dashboard/tokens, or run 'prime login'."
        )
        lead = server_msg or "API key unauthorized."
        req_part = f", request_id: {request_id}" if request_id else ""
        return UnauthorizedError(
            f"{lead} (key source: {api_key_source}, base_url: {base_url}{req_part}). {hint}"
        )
    if status_code == 402:
        lead = (
            server_msg
            or "Payment required. Please check your billing status at "
            "https://app.primeintellect.ai/dashboard/billing"
        )
        return PaymentRequiredError(f"{lead}{req_suffix}")
    if status_code == 422:
        try:
            error_response = e.response.json()
            if isinstance(error_response, dict):
                if "detail" in error_response and isinstance(error_response["detail"], list):
                    return ValidationError(error_response["detail"])
                err_obj = error_response.get("error")
                details = err_obj.get("details") if isinstance(err_obj, dict) else None
                if isinstance(details, dict) and isinstance(details.get("errors"), list):
                    return APIError(f"HTTP 422: {server_msg}{req_suffix}")
        except (ValueError, KeyError):
            pass

    error_cls = _STATUS_ERRORS.get(status_code, ServerError if status_code >= 500 else APIError)
    # str(httpx.HTTPStatusError) names the request URL; never print it.
    detail = server_msg or e.response.reason_phrase or "request failed"
    return error_cls(f"HTTP {status_code}: {detail}{req_suffix}")


class APITimeoutError(APIError):
    """Raised when API request times out"""

    pass


class ValidationError(APIError):
    """Raised when API returns 422 validation error"""

    def __init__(self, errors: list[dict]):
        self.errors = errors
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        lines = ["Validation failed:"]
        for err in self.errors:
            loc = err.get("loc", [])
            path = ".".join(str(x) for x in loc if x != "body")
            msg = err.get("msg", "unknown error")
            lines.append(f"  - {path}: {msg}")
        return "\n".join(lines)


class APIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        require_auth: bool = True,
        user_agent: Optional[str] = None,
    ):
        # Load config
        self.config = Config()

        # Use provided API key or fall back to config
        self.api_key = api_key or self.config.api_key

        # Store require_auth for lazy validation on request
        self.require_auth = require_auth

        # Setup client
        self.base_url = self.config.base_url
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Set User-Agent (default to prime-cli if not provided)
        headers["User-Agent"] = user_agent if user_agent else default_user_agent()

        self.client = httpx.Client(
            headers=headers,
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, connect=10.0),
        )

    def _check_auth_required(self) -> None:
        if self.require_auth and not self.api_key:
            raise APIError(
                "No API key configured. Use command 'prime login' to configure your API key.",
            )

    def request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        allow_list: bool = False,
    ) -> Any:
        """Make a request to the API. The response must be a JSON object, or
        also a JSON array with `allow_list`."""
        self._check_auth_required()

        # Ensure endpoint starts with /api/v1/
        if not endpoint.startswith("/"):
            endpoint = f"/api/v1/{endpoint}"
        else:
            endpoint = f"/api/v1{endpoint}"

        url = f"{self.base_url}{endpoint}"

        # Omit the timeout kwarg when unset: passing timeout=None to httpx
        # explicitly DISABLES the client's configured default timeout
        # (30s / 10s connect), letting requests hang indefinitely.
        request_kwargs: Dict[str, Any] = {"params": params, "json": json}
        if timeout is not None:
            request_kwargs["timeout"] = timeout

        try:
            response = self.client.request(method, url, **request_kwargs)
            response.raise_for_status()
            _record_api_success()

            if response.status_code == 204 and not response.content:
                return {}

            try:
                result = response.json()
            except ValueError as e:
                raise APIError(
                    f"Expected JSON response (HTTP {response.status_code}): "
                    f"{(response.text or '').strip()[:200]}"
                ) from e
            if not isinstance(result, dict) and not (allow_list and isinstance(result, list)):
                raise APIError("API response was not a dictionary")
            return result
        except httpx.HTTPStatusError as e:
            _record_api_failure(e.response.status_code)
            key_source = getattr(self.config, "api_key_source", "none")
            raise _build_cli_http_error(e, api_key_source=key_source, base_url=self.base_url) from e
        except httpx.TimeoutException as e:
            _record_api_failure(category="timeout")
            raise APITimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            _record_api_failure(category="connection")
            req = getattr(e, "request", None)
            method = getattr(req, "method", "?")
            u = getattr(req, "url", "?")
            raise APIError(f"Request failed: {e.__class__.__name__} at {method} {u}: {e}") from e

    def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        allow_list: bool = False,
    ) -> Any:
        """Make a GET request to the API"""
        if allow_list:
            return self.request("GET", endpoint, params=params, timeout=timeout, allow_list=True)
        return self.request("GET", endpoint, params=params, timeout=timeout)

    def post(
        self,
        endpoint: str,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
    ) -> Dict[str, Any]:
        """Make a POST request to the API (timeout: per-request override)"""
        return self.request("POST", endpoint, json=json, timeout=timeout)

    def patch(
        self,
        endpoint: str,
        json: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
    ) -> Dict[str, Any]:
        """Make a PATCH request to the API (timeout: per-request override)"""
        return self.request("PATCH", endpoint, json=json, params=params, timeout=timeout)

    def delete(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Make a DELETE request to the API"""
        return self.request("DELETE", endpoint, params=params)

    def __str__(self) -> str:
        """For debugging"""
        return f"APIClient(base_url={self.base_url})"


class AsyncAPIClient:
    """Async version of APIClient using httpx.AsyncClient"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        require_auth: bool = True,
        user_agent: Optional[str] = None,
    ):
        # Load config
        self.config = Config()

        # Use provided API key or fall back to config
        self.api_key = api_key or self.config.api_key

        # Store require_auth for lazy validation on request
        self.require_auth = require_auth

        # Setup client
        self.base_url = self.config.base_url
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Set User-Agent (default to prime-cli if not provided)
        headers["User-Agent"] = user_agent if user_agent else default_user_agent()

        self.client = httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, connect=10.0),
        )

    def _check_auth_required(self) -> None:
        if self.require_auth and not self.api_key:
            raise APIError(
                "No API key configured. Use command 'prime login' to configure your API key.",
            )

    async def request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
    ) -> Dict[str, Any]:
        """Make an async request to the API"""
        self._check_auth_required()

        # Ensure endpoint starts with /api/v1/
        if not endpoint.startswith("/"):
            endpoint = f"/api/v1/{endpoint}"
        else:
            endpoint = f"/api/v1{endpoint}"

        url = f"{self.base_url}{endpoint}"

        try:
            response = await self.client.request(
                method, url, params=params, json=json, timeout=timeout
            )

            response.raise_for_status()
            _record_api_success()

            if response.status_code == 204 and not response.content:
                return {}

            try:
                result = response.json()
            except ValueError as e:
                raise APIError(
                    f"Expected JSON response (HTTP {response.status_code}): "
                    f"{(response.text or '').strip()[:200]}"
                ) from e
            if not isinstance(result, dict):
                raise APIError("API response was not a dictionary")
            return result
        except httpx.HTTPStatusError as e:
            _record_api_failure(e.response.status_code)
            key_source = getattr(self.config, "api_key_source", "none")
            raise _build_cli_http_error(e, api_key_source=key_source, base_url=self.base_url) from e
        except httpx.TimeoutException as e:
            _record_api_failure(category="timeout")
            raise APITimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            _record_api_failure(category="connection")
            req = getattr(e, "request", None)
            method = getattr(req, "method", "?")
            u = getattr(req, "url", "?")
            raise APIError(f"Request failed: {e.__class__.__name__} at {method} {u}: {e}") from e

    async def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Make an async GET request to the API"""
        return await self.request("GET", endpoint, params=params)

    async def post(self, endpoint: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Make an async POST request to the API"""
        return await self.request("POST", endpoint, json=json)

    async def patch(
        self,
        endpoint: str,
        json: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Make an async PATCH request to the API"""
        return await self.request("PATCH", endpoint, json=json, params=params)

    async def delete(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Make an async DELETE request to the API"""
        return await self.request("DELETE", endpoint, params=params)

    async def aclose(self) -> None:
        """Close the async client"""
        await self.client.aclose()

    async def __aenter__(self) -> "AsyncAPIClient":
        """Async context manager entry"""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit"""
        await self.aclose()

    def __str__(self) -> str:
        """For debugging"""
        return f"AsyncAPIClient(base_url={self.base_url})"

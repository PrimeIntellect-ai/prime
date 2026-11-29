"""Lightweight HTTP client for SDK packages."""

import asyncio
import random
import sys
from typing import Any, Dict, Optional

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)
from tenacity.wait import wait_base

from .config import Config

# Retry configuration for transient connection errors. POST only retries errors
# that happen before the server can process the request; retrying ReadError on a
# non-idempotent POST can duplicate side effects after a committed response-path
# failure.
POST_RETRYABLE_EXCEPTIONS = (
    httpx.RemoteProtocolError,  # Server disconnected unexpectedly
    httpx.ConnectError,  # Connection refused/failed
    httpx.PoolTimeout,  # No connection available in pool
)

IDEMPOTENT_RETRYABLE_EXCEPTIONS = POST_RETRYABLE_EXCEPTIONS + (
    httpx.ReadError,  # Connection broken while reading response (e.g., TCP reset)
)

# httpcore's pool rescans every queued request against every connection on the event loop
# each time a request starts or finishes, so ~1000 concurrent calls on one client stall the
# loop for seconds. AsyncAPIClient waits on a semaphore of the pool's size instead, which keeps
# that queue empty without lowering throughput: the pool never ran more than this anyway.
MAX_CONCURRENT_API_REQUESTS = 100

IDEMPOTENT_RETRYABLE_STATUSES = frozenset({502, 503, 504})
IDEMPOTENT_HTTP_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE", "OPTIONS"})
_PLATFORM_RATE_LIMIT_DELAYS = (10.0, 30.0)


class _RateLimitAwareWait(wait_base):
    def __init__(self, default_wait: wait_base, rate_limit_delays: tuple[float, ...]):
        self._default_wait = default_wait
        self._rate_limit_delays = rate_limit_delays

    def __call__(self, retry_state: RetryCallState) -> float:
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exception, httpx.HTTPStatusError) and exception.response.status_code == 429:
            delay = self._rate_limit_delays[
                min(retry_state.attempt_number - 1, len(self._rate_limit_delays) - 1)
            ]
            # Spread retries: clients rejected by one burst must not return together.
            return delay * random.uniform(0.5, 1.5)
        return self._default_wait(retry_state)


# Three attempts permit only two sleeps, so 429s wait ~10s then ~30s (+/-50%).
# Connection and 5xx errors keep the existing tight random-exponential budget.
_PLATFORM_RETRY_WAIT = _RateLimitAwareWait(
    wait_random_exponential(multiplier=0.1, max=2),
    _PLATFORM_RATE_LIMIT_DELAYS,
)


def _is_rate_limit_error(exc: BaseException) -> bool:
    # A 429 rejects the request before processing, so retrying is safe for every method.
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429


def _is_non_idempotent_request_retryable_error(exc: BaseException) -> bool:
    return isinstance(exc, POST_RETRYABLE_EXCEPTIONS) or _is_rate_limit_error(exc)


def _is_idempotent_request_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, IDEMPOTENT_RETRYABLE_EXCEPTIONS) or _is_rate_limit_error(exc):
        return True
    return (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code in IDEMPOTENT_RETRYABLE_STATUSES
    )


def _default_user_agent() -> str:
    """Build default User-Agent string"""
    from prime_sandboxes import __version__

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return f"prime-sandboxes/{__version__} python/{python_version}"


class APIError(Exception):
    """Base API exception"""

    pass


class UnauthorizedError(APIError):
    """Raised when API returns 401 unauthorized"""

    pass


class PaymentRequiredError(APIError):
    """Raised when API returns 402 payment required"""

    pass


class APITimeoutError(APIError):
    """Raised when API request times out"""

    pass


class APIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        require_auth: bool = True,
        user_agent: Optional[str] = None,
    ):
        self.config = Config()
        self.api_key = api_key or self.config.api_key
        self.require_auth = require_auth
        self.base_url = self.config.base_url

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["User-Agent"] = user_agent if user_agent else _default_user_agent()

        self.client = httpx.Client(
            headers=headers,
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, connect=10.0),
        )

    def _check_auth_required(self) -> None:
        if self.require_auth and not self.api_key:
            raise APIError(
                "No API key configured. Set PRIME_API_KEY environment variable.",
            )

    @retry(
        retry=retry_if_exception(_is_idempotent_request_retryable_error),
        stop=stop_after_attempt(3),
        wait=_PLATFORM_RETRY_WAIT,
        reraise=True,
    )
    def _idempotent_request_with_retry(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Make idempotent HTTP request with retry on transient failures."""
        response = self.client.request(method, url, params=params, json=json, timeout=timeout)
        response.raise_for_status()
        return response

    @retry(
        retry=retry_if_exception(_is_non_idempotent_request_retryable_error),
        stop=stop_after_attempt(3),
        wait=_PLATFORM_RETRY_WAIT,
        reraise=True,
    )
    def _non_idempotent_request_with_retry(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Make non-idempotent request with only pre-processing safe retries."""
        response = self.client.request(method, url, params=params, json=json, timeout=timeout)
        if response.status_code == 429:
            response.raise_for_status()
        return response

    @retry(
        retry=retry_if_exception(_is_idempotent_request_retryable_error),
        stop=stop_after_attempt(3),
        wait=_PLATFORM_RETRY_WAIT,
        reraise=True,
    )
    def _idempotent_post_request_with_retry(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Make idempotent POST with retries for ambiguous transient failures."""
        response = self.client.request(method, url, params=params, json=json, timeout=timeout)
        response.raise_for_status()
        return response

    def request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        idempotent_post: bool = False,
    ) -> Dict[str, Any]:
        """Make a request to the API"""
        self._check_auth_required()

        if not endpoint.startswith("/"):
            endpoint = f"/api/v1/{endpoint}"
        else:
            endpoint = f"/api/v1{endpoint}"

        url = f"{self.base_url}{endpoint}"

        try:
            method_upper = method.upper()
            is_idempotent_post = method_upper == "POST" and idempotent_post
            if method_upper == "POST":
                request_fn = (
                    self._idempotent_post_request_with_retry
                    if is_idempotent_post
                    else self._non_idempotent_request_with_retry
                )
            elif method_upper in IDEMPOTENT_HTTP_METHODS:
                request_fn = self._idempotent_request_with_retry
            else:
                request_fn = self._non_idempotent_request_with_retry
            response = request_fn(method, url, params=params, json=json, timeout=timeout)
            if not is_idempotent_post:
                response.raise_for_status()
            if response.status_code == 204:
                return {}

            result = response.json()
            if not isinstance(result, dict):
                raise APIError("API response was not a dictionary")
            return result
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError("API key unauthorized. Check PRIME_API_KEY.") from e
            if e.response.status_code == 402:
                raise PaymentRequiredError("Payment required. Check billing status.") from e

            try:
                error_response = e.response.json()
                if isinstance(error_response, dict) and "detail" in error_response:
                    raise APIError(f"HTTP {e.response.status_code}: {error_response['detail']}")
            except (ValueError, KeyError):
                pass

            raise APIError(f"HTTP {e.response.status_code}: {e.response.text or str(e)}") from e
        except httpx.TimeoutException as e:
            raise APITimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            req = getattr(e, "request", None)
            method = getattr(req, "method", "?")
            u = getattr(req, "url", "?")
            raise APIError(f"Request failed: {e.__class__.__name__} at {method} {u}: {e}") from e

    def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.request("GET", endpoint, params=params)

    def post(self, endpoint: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.request("POST", endpoint, json=json)

    def patch(self, endpoint: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.request("PATCH", endpoint, json=json)

    def delete(self, endpoint: str) -> Dict[str, Any]:
        return self.request("DELETE", endpoint)


class AsyncAPIClient:
    """Async version of APIClient"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        require_auth: bool = True,
        user_agent: Optional[str] = None,
    ):
        self.config = Config()
        self.api_key = api_key or self.config.api_key
        self.require_auth = require_auth
        self.base_url = self.config.base_url

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["User-Agent"] = user_agent if user_agent else _default_user_agent()

        self.client = httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(
                max_connections=MAX_CONCURRENT_API_REQUESTS, max_keepalive_connections=20
            ),
        )
        # Held for one HTTP attempt only, never across a retry backoff sleep.
        self._request_slots = asyncio.Semaphore(MAX_CONCURRENT_API_REQUESTS)

    async def _send(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]],
        json: Optional[Dict[str, Any]],
        timeout: Optional[float],
    ) -> httpx.Response:
        async with self._request_slots:
            return await self.client.request(method, url, params=params, json=json, timeout=timeout)

    def _check_auth_required(self) -> None:
        if self.require_auth and not self.api_key:
            raise APIError(
                "No API key configured. Set PRIME_API_KEY environment variable.",
            )

    @retry(
        retry=retry_if_exception(_is_idempotent_request_retryable_error),
        stop=stop_after_attempt(3),
        wait=_PLATFORM_RETRY_WAIT,
        reraise=True,
    )
    async def _idempotent_request_with_retry(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Make async idempotent HTTP request with retry on transient failures."""
        response = await self._send(method, url, params, json, timeout)
        response.raise_for_status()
        return response

    @retry(
        retry=retry_if_exception(_is_non_idempotent_request_retryable_error),
        stop=stop_after_attempt(3),
        wait=_PLATFORM_RETRY_WAIT,
        reraise=True,
    )
    async def _non_idempotent_request_with_retry(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Make async non-idempotent request with only pre-processing safe retries."""
        response = await self._send(method, url, params, json, timeout)
        if response.status_code == 429:
            response.raise_for_status()
        return response

    @retry(
        retry=retry_if_exception(_is_idempotent_request_retryable_error),
        stop=stop_after_attempt(3),
        wait=_PLATFORM_RETRY_WAIT,
        reraise=True,
    )
    async def _idempotent_post_request_with_retry(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Make async idempotent POST with retries for ambiguous transient failures."""
        response = await self._send(method, url, params, json, timeout)
        response.raise_for_status()
        return response

    async def request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        idempotent_post: bool = False,
    ) -> Dict[str, Any]:
        """Make an async request to the API"""
        self._check_auth_required()

        if not endpoint.startswith("/"):
            endpoint = f"/api/v1/{endpoint}"
        else:
            endpoint = f"/api/v1{endpoint}"

        url = f"{self.base_url}{endpoint}"

        try:
            method_upper = method.upper()
            is_idempotent_post = method_upper == "POST" and idempotent_post
            if method_upper == "POST":
                request_fn = (
                    self._idempotent_post_request_with_retry
                    if is_idempotent_post
                    else self._non_idempotent_request_with_retry
                )
            elif method_upper in IDEMPOTENT_HTTP_METHODS:
                request_fn = self._idempotent_request_with_retry
            else:
                request_fn = self._non_idempotent_request_with_retry
            response = await request_fn(method, url, params=params, json=json, timeout=timeout)
            if not is_idempotent_post:
                response.raise_for_status()
            if response.status_code == 204:
                return {}

            result = response.json()
            if not isinstance(result, dict):
                raise APIError("API response was not a dictionary")
            return result
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError("API key unauthorized. Check PRIME_API_KEY.") from e
            if e.response.status_code == 402:
                raise PaymentRequiredError("Payment required. Check billing status.") from e

            try:
                error_response = e.response.json()
                if isinstance(error_response, dict) and "detail" in error_response:
                    raise APIError(f"HTTP {e.response.status_code}: {error_response['detail']}")
            except (ValueError, KeyError):
                pass

            raise APIError(f"HTTP {e.response.status_code}: {e.response.text or str(e)}") from e
        except httpx.TimeoutException as e:
            raise APITimeoutError(f"Request timed out: {e}") from e
        except httpx.RequestError as e:
            req = getattr(e, "request", None)
            method = getattr(req, "method", "?")
            u = getattr(req, "url", "?")
            raise APIError(f"Request failed: {e.__class__.__name__} at {method} {u}: {e}") from e

    async def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self.request("GET", endpoint, params=params)

    async def post(self, endpoint: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self.request("POST", endpoint, json=json)

    async def patch(self, endpoint: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self.request("PATCH", endpoint, json=json)

    async def delete(self, endpoint: str) -> Dict[str, Any]:
        return await self.request("DELETE", endpoint)

    async def aclose(self) -> None:
        await self.client.aclose()

    async def __aenter__(self) -> "AsyncAPIClient":
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()

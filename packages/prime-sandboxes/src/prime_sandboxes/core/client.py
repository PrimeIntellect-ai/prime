"""Lightweight HTTP client for SDK packages."""

import asyncio
import functools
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


_HARD_QUOTA_429_CODES = frozenset(
    {
        "quota_exceeded",
        "sandbox_limit_exceeded",
        "limit_exceeded",
        "resource_limit_exceeded",
        "wallet_limit_exceeded",
        "storage_limit_exceeded",
        "concurrency_limit_exceeded",
    }
)

_HARD_QUOTA_429_MARKERS = (
    "limit exceeded",
    "quota exceeded",
    "quota limit",
    "maximum number of",
    "max sandboxes",
    "sandbox limit",
    "concurrency limit",
    "storage limit",
    "image limit",
)

_NON_RETRYABLE_5XX_CODES = frozenset(
    {
        "sandbox_not_found",
        "sandbox_shutting_down",
        "port_closed",
        "egress_secret_unavailable",
    }
)


# Older data-plane servers sent these codes; they map to the current public codes.
_LEGACY_DATAPLANE_CODES = {
    "gateway_draining": "service_unavailable",
    "gateway_overloaded": "service_unavailable",
    "ingress_unavailable": "service_unavailable",
    "route_closing": "sandbox_unreachable",
    "route_unavailable": "sandbox_unreachable",
}
_LEGACY_DATAPLANE_MESSAGES = {
    "service_unavailable": "The service is temporarily unavailable. Retry shortly.",
    "sandbox_unreachable": "The sandbox is unreachable.",
}


def _public_dataplane_metadata(code: Optional[str], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only tenant-meaningful data-plane metadata: the port, and the shutdown reason."""
    public: Dict[str, Any] = {}
    if "port" in metadata:
        public["port"] = metadata["port"]
    if code == "sandbox_shutting_down" and isinstance(metadata.get("reason"), str):
        reason = metadata["reason"]
        public["reason"] = "timeout" if reason == "lifetime" else reason
    return public


# Non-JSON error bodies are kept for debugging but capped: an edge or proxy
# page should not ride along on every exception into logs and trackers.
_MAX_RAW_BODY = 500


def _extract_response_error_fields(response: httpx.Response) -> dict[str, Any]:
    """Parse structured fields from any known server or edge error response."""
    status_code = response.status_code
    header_request_id = response.headers.get("x-request-id") or None
    content_type = (response.headers.get("content-type") or "").lower()
    raw_text = response.text or ""
    stripped = raw_text.lstrip()

    is_html = "text/html" in content_type or stripped[:20].lower().startswith(
        ("<!doctype html", "<html", "<head", "<body")
    )
    if is_html:
        if status_code == 403:
            msg = "Blocked at edge (HTTP 403)"
            code = "edge_blocked"
            retryable: Optional[bool] = False
        elif status_code == 429:
            msg = "Rate limited at edge (HTTP 429)"
            code = "edge_rate_limited"
            retryable = True
        else:
            msg = f"Edge error (HTTP {status_code})"
            code = "edge_error"
            retryable = status_code >= 500
        return {
            "status_code": status_code,
            "code": code,
            "message": msg,
            "request_id": header_request_id,
            "sandbox_id": None,
            "retryable": retryable,
            "body": stripped[:_MAX_RAW_BODY],
            "details": None,
            "is_html": True,
        }

    parsed: Any = None
    try:
        parsed = response.json()
    except ValueError:
        parsed = None

    code_val: Optional[str] = None
    message: str = ""
    request_id: Optional[str] = header_request_id
    sandbox_id: Optional[str] = None
    retryable_val: Optional[bool] = None
    details: Optional[Dict[str, Any]] = None

    if isinstance(parsed, dict):
        # Shape 1: Unified ingress envelope
        # {"error": {"code", "message", "sandbox_id", ...}, "detail": "..."}
        err_obj = parsed.get("error")
        if isinstance(err_obj, dict):
            raw_code = err_obj.get("code")
            code_val = str(raw_code) if raw_code is not None else None
            err_msg = err_obj.get("message")
            detail_val = parsed.get("detail")
            if isinstance(err_msg, str) and err_msg.strip():
                message = err_msg.strip()
            elif isinstance(detail_val, str) and detail_val.strip():
                message = detail_val.strip()
            sandbox_id = err_obj.get("sandbox_id") or err_obj.get("sandboxId")
            request_id = (
                err_obj.get("request_id")
                or err_obj.get("requestId")
                or parsed.get("request_id")
                or parsed.get("requestId")
                or header_request_id
            )
            if isinstance(err_obj.get("retryable"), bool):
                retryable_val = err_obj["retryable"]
            if isinstance(err_obj.get("details"), dict):
                details = err_obj["details"]
                # Append formatted validation field errors if present and message is generic.
                val_errors = details.get("errors")
                if isinstance(val_errors, list) and val_errors:
                    formatted_fields = _format_validation_errors(val_errors)
                    if formatted_fields and (
                        not message
                        or message.lower()
                        in ("validation error", "unprocessable entity", "request validation failed")
                    ):
                        message = formatted_fields
        # Shape 2: Data-plane Connect-compatible JSON
        # {"error": "<code_str>", "message", "sandboxId", "requestId", ...}
        elif isinstance(err_obj, str):
            code_val = err_obj
            raw_msg = parsed.get("message") or parsed.get("detail")
            message = str(raw_msg).strip() if raw_msg else err_obj
            if code_val in _LEGACY_DATAPLANE_CODES:
                code_val = _LEGACY_DATAPLANE_CODES[code_val]
                message = _LEGACY_DATAPLANE_MESSAGES[code_val]
            sandbox_id = parsed.get("sandboxId") or parsed.get("sandbox_id")
            request_id = parsed.get("requestId") or parsed.get("request_id") or header_request_id
            if isinstance(parsed.get("retryable"), bool):
                retryable_val = parsed["retryable"]
            # Connect requires "details" to be a list, so servers now send "metadata";
            # a dict "details" is the older server spelling.
            for key in ("metadata", "details"):
                if isinstance(parsed.get(key), dict):
                    details = _public_dataplane_metadata(code_val, parsed[key])
                    break
            if code_val == "service_unavailable":
                retryable_val = True
        # Shape 3a: FastAPI custom 422 {"errors": [{"param": ..., "details": ...}]}
        elif isinstance(parsed.get("errors"), list):
            formatted_fields = _format_validation_errors(parsed["errors"])
            message = formatted_fields or raw_text.strip()[:_MAX_RAW_BODY]
            code_val = "validation_error" if status_code == 422 else None
            details = {"errors": parsed["errors"]}
            request_id = parsed.get("request_id") or parsed.get("requestId") or header_request_id
            sandbox_id = parsed.get("sandbox_id") or parsed.get("sandboxId")
        # Shape 3b: Legacy {"detail": ...}
        elif "detail" in parsed:
            detail = parsed["detail"]
            if isinstance(detail, list):
                message = _format_validation_errors(detail) or str(detail)
                code_val = "validation_error" if status_code == 422 else None
                details = {"errors": detail}
            elif detail is not None:
                message = str(detail).strip()
            request_id = parsed.get("request_id") or parsed.get("requestId") or header_request_id
            sandbox_id = parsed.get("sandbox_id") or parsed.get("sandboxId")
            if isinstance(parsed.get("retryable"), bool):
                retryable_val = parsed["retryable"]
        elif isinstance(parsed.get("message"), str):
            message = parsed["message"].strip()
            request_id = parsed.get("request_id") or parsed.get("requestId") or header_request_id
            sandbox_id = parsed.get("sandbox_id") or parsed.get("sandboxId")
            if isinstance(parsed.get("retryable"), bool):
                retryable_val = parsed["retryable"]
        else:
            message = raw_text.strip()[:_MAX_RAW_BODY]
            request_id = parsed.get("request_id") or parsed.get("requestId") or header_request_id
            sandbox_id = parsed.get("sandbox_id") or parsed.get("sandboxId")
    else:
        message = raw_text.strip()[:_MAX_RAW_BODY]

    return {
        "status_code": status_code,
        "code": code_val,
        "message": message,
        "request_id": request_id,
        "sandbox_id": sandbox_id,
        "retryable": retryable_val,
        "body": parsed if parsed is not None else (raw_text[:_MAX_RAW_BODY] or None),
        "details": details,
        "is_html": False,
    }


def _format_validation_errors(errors: list[Any]) -> str:
    parts: list[str] = []
    for item in errors:
        if isinstance(item, dict):
            if "param" in item and "details" in item:
                param = str(item["param"]).strip()
                detail = str(item["details"]).strip()
                parts.append(f"{param}: {detail}" if param else detail)
            elif "loc" in item and "msg" in item:
                loc = item["loc"]
                if isinstance(loc, (list, tuple)):
                    loc_str = " -> ".join(str(p) for p in loc)
                else:
                    loc_str = str(loc)
                msg = str(item["msg"]).strip()
                parts.append(f"{loc_str}: {msg}" if loc_str else msg)
            else:
                parts.append(str(item))
        else:
            parts.append(str(item))
    return "; ".join(p for p in parts if p)


def _parse_retry_after_seconds(response: httpx.Response) -> Optional[float]:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    if value < 0:
        return None
    return min(value, 60.0)


def _is_retryable_429_response(response: httpx.Response) -> bool:
    if response.status_code != 429:
        return False
    parsed = _extract_response_error_fields(response)
    if parsed["retryable"] is False:
        return False
    if parsed["retryable"] is True:
        return True
    code = (parsed["code"] or "").lower()
    if code in _HARD_QUOTA_429_CODES or "quota" in code:
        return False
    msg_lower = (parsed["message"] or "").lower()
    # Transient rate limits (e.g. "creation burst limit exceeded") carry Retry-After.
    if response.headers.get("retry-after") or "burst" in msg_lower:
        return True
    if any(marker in msg_lower for marker in _HARD_QUOTA_429_MARKERS):
        return False
    return True


def _is_retryable_5xx_response(response: httpx.Response) -> bool:
    if response.status_code not in IDEMPOTENT_RETRYABLE_STATUSES:
        return False
    parsed = _extract_response_error_fields(response)
    if parsed["retryable"] is False:
        return False
    code = (parsed["code"] or "").lower()
    if code in _NON_RETRYABLE_5XX_CODES:
        return False
    return True


class _RateLimitAwareWait(wait_base):
    def __init__(self, default_wait: wait_base, rate_limit_delays: tuple[float, ...]):
        self._default_wait = default_wait
        self._rate_limit_delays = rate_limit_delays

    def __call__(self, retry_state: RetryCallState) -> float:
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exception, httpx.HTTPStatusError) and exception.response.status_code == 429:
            retry_after = _parse_retry_after_seconds(exception.response)
            if retry_after is not None:
                return retry_after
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
    # A rate-limit 429 rejects the request before processing, so retrying is safe for every method.
    # Hard quota 429s (retryable=False or quota/limit exceeded) are never retried.
    return isinstance(exc, httpx.HTTPStatusError) and _is_retryable_429_response(exc.response)


def _is_non_idempotent_request_retryable_error(exc: BaseException) -> bool:
    return isinstance(exc, POST_RETRYABLE_EXCEPTIONS) or _is_rate_limit_error(exc)


def _is_idempotent_request_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, IDEMPOTENT_RETRYABLE_EXCEPTIONS) or _is_rate_limit_error(exc):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and _is_retryable_5xx_response(exc.response)


def _default_user_agent() -> str:
    """Build default User-Agent string"""
    from prime_sandboxes import __version__

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return f"prime-sandboxes/{__version__} python/{python_version}"


class APIError(Exception):
    """Base API exception carrying structured server error metadata."""

    def __init__(
        self,
        message: str = "",
        *,
        status_code: Optional[int] = None,
        code: Optional[str] = None,
        request_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        retryable: Optional[bool] = None,
        body: Any = None,
        details: Optional[Dict[str, Any]] = None,
        display_message: Optional[str] = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id
        self.sandbox_id = sandbox_id
        self.retryable = retryable
        self.body = body
        self.details = details
        super().__init__(display_message if display_message is not None else message)


class UnauthorizedError(APIError):
    """Raised when API returns 401 unauthorized"""

    pass


class PaymentRequiredError(APIError):
    """Raised when API returns 402 payment required"""

    pass


class APITimeoutError(APIError):
    """Raised when API request times out"""

    pass


def build_api_error_from_response(
    response: httpx.Response,
    *,
    fallback_error: Optional[BaseException] = None,
    api_key_source: Optional[str] = None,
    base_url: Optional[str] = None,
    team_id: Optional[str] = None,
    team_id_source: Optional[str] = None,
    prefix: Optional[str] = None,
) -> APIError:
    """Build a structured APIError (or subclass) from an HTTP error response."""
    parsed = _extract_response_error_fields(response)
    status_code: int = parsed["status_code"]
    code: Optional[str] = parsed["code"]
    message: str = parsed["message"]
    request_id: Optional[str] = parsed["request_id"]
    sandbox_id: Optional[str] = parsed["sandbox_id"]
    retryable: Optional[bool] = parsed["retryable"]
    body: Any = parsed["body"]
    details: Optional[Dict[str, Any]] = parsed["details"]
    is_html: bool = parsed["is_html"]

    if not message and fallback_error is not None:
        # str(httpx.HTTPStatusError) names the request URL.
        message = f"HTTP {status_code}"

    common_kwargs: dict[str, Any] = {
        "status_code": status_code,
        "code": code,
        "request_id": request_id,
        "sandbox_id": sandbox_id,
        "retryable": retryable,
        "body": body,
        "details": details,
    }

    if status_code == 401:
        base_msg = message or "API key unauthorized."
        context_parts: list[str] = []
        if api_key_source:
            context_parts.append(f"key source: {api_key_source}")
        if base_url:
            context_parts.append(f"base_url: {base_url}")
        if request_id:
            context_parts.append(f"request_id: {request_id}")
        display = f"{base_msg} ({', '.join(context_parts)})" if context_parts else base_msg
        if prefix:
            display = f"{prefix}: {display}"
        return UnauthorizedError(base_msg, display_message=display, **common_kwargs)

    if status_code == 402:
        base_msg = message or "Payment required. Check billing status."
        display = f"{base_msg} (request_id: {request_id})" if request_id else base_msg
        if prefix:
            display = f"{prefix}: {display}"
        return PaymentRequiredError(base_msg, display_message=display, **common_kwargs)

    if status_code == 403 and not is_html:
        base_msg = message or "Forbidden"
        context_parts = []
        if api_key_source:
            context_parts.append(f"key source: {api_key_source}")
        if base_url:
            context_parts.append(f"base_url: {base_url}")
        if team_id and (
            "team" in base_msg.lower()
            or (code and "team" in code.lower())
            or team_id_source is not None
        ):
            context_parts.append(
                f"team_id from {team_id_source}" if team_id_source else "team_id set"
            )
        if request_id:
            context_parts.append(f"request_id: {request_id}")
        suffix = f" ({', '.join(context_parts)})" if context_parts else ""
        display = f"HTTP {status_code}: {base_msg}{suffix}"
        if prefix:
            display = f"{prefix}: {display}"
        return APIError(base_msg, display_message=display, **common_kwargs)

    base_msg = message or f"HTTP {status_code}"
    if is_html:
        display = f"HTTP {status_code}: {base_msg}"
    else:
        display = f"HTTP {status_code}: {base_msg}"
    if request_id:
        display = f"{display} (request_id: {request_id})"
    if prefix:
        display = f"{prefix}: {display}"
    return APIError(base_msg, display_message=display, **common_kwargs)


def _resolve_request_timeout(timeout: Optional[float]) -> Any:
    """Use the httpx client's default timeout when the caller omits one."""
    return httpx.USE_CLIENT_DEFAULT if timeout is None else timeout


class APIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        require_auth: bool = True,
        user_agent: Optional[str] = None,
    ):
        self.config = Config()
        self._explicit_api_key = bool(api_key)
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
        response = self.client.request(
            method, url, params=params, json=json, timeout=_resolve_request_timeout(timeout)
        )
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
        response = self.client.request(
            method, url, params=params, json=json, timeout=_resolve_request_timeout(timeout)
        )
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
        response = self.client.request(
            method, url, params=params, json=json, timeout=_resolve_request_timeout(timeout)
        )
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
        retries: bool = True,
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
            if not retries:
                # One attempt only: call the function beneath the tenacity wrapper.
                request_fn = functools.partial(request_fn.__wrapped__, self)
            response = request_fn(method, url, params=params, json=json, timeout=timeout)
            if not is_idempotent_post:
                response.raise_for_status()
            if response.status_code == 204:
                return {}

            try:
                result = response.json()
            except ValueError as e:
                request_id = response.headers.get("x-request-id") or None
                msg = f"Expected JSON response (HTTP {response.status_code})"
                display = f"{msg} (request_id: {request_id})" if request_id else msg
                raise APIError(
                    msg,
                    status_code=response.status_code,
                    code="invalid_json",
                    request_id=request_id,
                    body=(response.text or "")[:_MAX_RAW_BODY],
                    display_message=display,
                ) from e
            if not isinstance(result, dict):
                request_id = response.headers.get("x-request-id") or None
                raise APIError(
                    "API response was not a dictionary",
                    status_code=response.status_code,
                    code="invalid_json",
                    request_id=request_id,
                    body=result,
                )
            return result
        except httpx.HTTPStatusError as e:
            key_source = (
                "explicit api_key argument"
                if getattr(self, "_explicit_api_key", False)
                else getattr(self.config, "api_key_source", "none")
            )
            raise build_api_error_from_response(
                e.response,
                fallback_error=e,
                api_key_source=key_source,
                base_url=self.base_url,
                team_id=getattr(self.config, "team_id", None),
                team_id_source=getattr(self.config, "team_id_source", None),
            ) from e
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
        self._explicit_api_key = bool(api_key)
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
            return await self.client.request(
                method, url, params=params, json=json, timeout=_resolve_request_timeout(timeout)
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
        retries: bool = True,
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
            if not retries:
                # One attempt only: call the function beneath the tenacity wrapper.
                request_fn = functools.partial(request_fn.__wrapped__, self)
            response = await request_fn(method, url, params=params, json=json, timeout=timeout)
            if not is_idempotent_post:
                response.raise_for_status()
            if response.status_code == 204:
                return {}

            try:
                result = response.json()
            except ValueError as e:
                request_id = response.headers.get("x-request-id") or None
                msg = f"Expected JSON response (HTTP {response.status_code})"
                display = f"{msg} (request_id: {request_id})" if request_id else msg
                raise APIError(
                    msg,
                    status_code=response.status_code,
                    code="invalid_json",
                    request_id=request_id,
                    body=(response.text or "")[:_MAX_RAW_BODY],
                    display_message=display,
                ) from e
            if not isinstance(result, dict):
                request_id = response.headers.get("x-request-id") or None
                raise APIError(
                    "API response was not a dictionary",
                    status_code=response.status_code,
                    code="invalid_json",
                    request_id=request_id,
                    body=result,
                )
            return result
        except httpx.HTTPStatusError as e:
            key_source = (
                "explicit api_key argument"
                if getattr(self, "_explicit_api_key", False)
                else getattr(self.config, "api_key_source", "none")
            )
            raise build_api_error_from_response(
                e.response,
                fallback_error=e,
                api_key_source=key_source,
                base_url=self.base_url,
                team_id=getattr(self.config, "team_id", None),
                team_id_source=getattr(self.config, "team_id_source", None),
            ) from e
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

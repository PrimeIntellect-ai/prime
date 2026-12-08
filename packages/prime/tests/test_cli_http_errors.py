import httpx
import pytest
from prime_cli.commands.evals import _handle_log_poll_error
from prime_cli.core.client import APIError, _build_cli_http_error

URL = "https://gw.internal/ns-1/job-1/upload?sig=secret"


def _error(status: int, **kwargs) -> APIError:
    request = httpx.Request("POST", URL)
    response = httpx.Response(status, request=request, **kwargs)
    exc = httpx.HTTPStatusError("boom", request=request, response=response)
    return _build_cli_http_error(exc, api_key_source="config", base_url="https://api")


def test_cli_http_errors_never_crash_leak_urls_or_print_whole_bodies() -> None:
    # 422 with a non-dict details value is an APIError, not an AttributeError.
    assert "HTTP 422" in str(_error(422, json={"error": {"message": "bad", "details": ["x"]}}))
    # Empty body: the status phrase, never the request URL.
    assert URL not in str(_error(502, text=""))
    # Non-JSON bodies are capped.
    assert len(str(_error(500, text="x" * 5000))) < 1000


def test_log_poll_429_check_ignores_request_id_digits() -> None:
    not_rate_limited = APIError("HTTP 500: oops (request_id: ab429cd)")
    with pytest.raises(APIError):
        _handle_log_poll_error("ev-1", not_rate_limited, 1)

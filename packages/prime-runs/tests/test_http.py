"""Transport behaviour: error mapping and retry."""

import httpx
import pytest
from cryptography.hazmat.primitives import serialization

from prime_runs import _dpop
from prime_runs._http import PlatformClient
from prime_runs.exceptions import (
    APIError,
    ForbiddenError,
    NotFoundError,
    PaymentRequiredError,
    RetryableAPIError,
    TransportError,
    UnauthorizedError,
    is_transient,
)


def client_for(handler, *, base_url: str = "http://testserver", **kwargs) -> PlatformClient:
    return PlatformClient(
        api_key="test-key",
        base_url=base_url,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, UnauthorizedError),
        (402, PaymentRequiredError),
        (403, ForbiddenError),
        (404, NotFoundError),
        (400, APIError),
        (422, APIError),
    ],
)
def test_status_codes_map_to_types_callers_can_branch_on(status, expected):
    client = client_for(lambda request: httpx.Response(status, json={"detail": "nope"}))

    with pytest.raises(expected) as caught:
        client.get("/evaluations/x")

    assert caught.value.status_code == status
    if status not in (401, 402):
        assert "nope" in str(caught.value)


def test_a_forbidden_response_is_permanent_so_a_sink_retires_on_it():
    client = client_for(lambda request: httpx.Response(403, json={"code": "service_not_enabled"}))

    with pytest.raises(ForbiddenError) as caught:
        client.get("/evaluations/x")

    assert not is_transient(caught.value)


def test_retryable_statuses_are_retried_then_surface(no_sleep):
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(503, json={"detail": "overloaded"})

    with pytest.raises(RetryableAPIError) as caught:
        client_for(handler, max_attempts=3).get("/evaluations/x")

    assert len(attempts) == 3
    assert caught.value.status_code == 503
    # Two waits between three attempts, on prime_traces' jittered schedule.
    assert len(no_sleep) == 2
    assert all(0.0 < delay <= 30.0 for delay in no_sleep)


def test_retry_after_is_honoured(no_sleep):
    responses = [
        httpx.Response(429, headers={"Retry-After": "7.5"}),
        httpx.Response(200, json={"ok": True}),
    ]

    client_for(lambda request: responses.pop(0)).get("/evaluations/x")

    assert no_sleep == [7.5]


def test_transport_failures_are_retried_and_typed(no_sleep):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransportError):
        client_for(handler, max_attempts=2).get("/evaluations/x")

    assert len(no_sleep) == 1


def test_an_omitted_request_timeout_keeps_the_clients_default():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(17.0, connect=3.0),
    )
    client = PlatformClient(
        api_key="test-key",
        base_url="http://testserver",
        client=http_client,
    )

    assert client.get("/evaluations/x") == {"ok": True}
    assert seen == [{"connect": 3.0, "read": 17.0, "write": 17.0, "pool": 17.0}]
    http_client.close()


def test_an_empty_body_is_a_valid_response():
    client = client_for(lambda request: httpx.Response(204))

    assert client.post("/evaluations/x/finalize", json_body={"metrics": {}}) == {}


def test_a_non_json_body_names_the_request_that_produced_it():
    client = client_for(lambda request: httpx.Response(200, text="<html>gateway</html>"))

    with pytest.raises(APIError, match="non-JSON"):
        client.get("/evaluations/x")


def test_an_ambiguous_failure_does_not_replay_a_create(no_sleep):
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(502, text="bad gateway")

    with pytest.raises(RetryableAPIError):
        client_for(handler, max_attempts=5).post("/evaluations/", json_body={"name": "r"})

    assert len(attempts) == 1
    assert no_sleep == []


def test_a_refusal_is_replayed_even_for_a_create(no_sleep):
    responses = [httpx.Response(429), httpx.Response(201, json={"evaluation_id": "e1"})]

    client = client_for(lambda request: responses.pop(0))

    assert client.post("/evaluations/", json_body={"name": "r"})["evaluation_id"] == "e1"


def test_a_connection_that_was_never_made_is_replayed_for_a_create(no_sleep):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(201, json={"evaluation_id": "e1"})

    assert client_for(handler).post("/evaluations/", json_body={"name": "r"})


def test_a_read_timeout_does_not_replay_a_create(no_sleep):
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(TransportError):
        client_for(handler, max_attempts=5).post("/evaluations/", json_body={"name": "r"})

    assert len(calls) == 1


def test_a_post_declared_idempotent_still_retries(no_sleep):
    responses = [httpx.Response(502), httpx.Response(200, json={"data": {"id": "env-1"}})]

    client = client_for(lambda request: responses.pop(0))

    assert client.post("/environmentshub/resolve", json_body={}, idempotent=True)


@pytest.mark.parametrize(
    "given",
    [
        "http://testserver",
        "http://testserver/",
        "http://testserver/api/v1",
        "http://testserver/api/v1/",
    ],
)
def test_a_base_url_written_with_the_api_prefix_is_not_doubled(given):
    assert client_for(lambda request: httpx.Response(200, json={}), base_url=given).api_prefix == (
        "http://testserver/api/v1"
    )


def test_idempotent_methods_still_replay_ambiguous_failures(no_sleep):
    responses = [httpx.Response(504), httpx.Response(200, json={"ok": True})]

    client = client_for(lambda request: responses.pop(0))

    assert client.put("/evaluations/x", json_body={"metrics": {}}) == {"ok": True}


def _recording(seen):
    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": {"status": "success"}})

    return handler


@pytest.mark.parametrize(
    "base_url",
    [
        "http://testserver/api/internal/rft",
        "http://testserver/api/internal/rft/",
        "http://testserver/api/internal",
    ],
)
def test_the_internal_rft_root_addresses_that_router_with_the_run_token(base_url):
    """A hosted run's ``$PRIME_API_BASE``: paths go under ``/api/internal`` and the
    token travels in ``x-api-key`` as well, which is what that router checks."""
    seen = []
    client = client_for(_recording(seen), base_url=base_url)

    client.post("/rft/metrics", json_body={"run_id": "run-1", "metrics": {"loss": 1.0}})

    assert client.internal
    assert client.api_prefix == "http://testserver/api/internal"
    assert str(seen[0].url) == "http://testserver/api/internal/rft/metrics"
    assert seen[0].headers["x-api-key"] == "test-key"
    assert seen[0].headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://testserver",
        "http://testserver/",
        "http://testserver/api/v1",
        "http://testserver/api/v1/rft",
    ],
)
def test_the_public_root_stays_under_api_v1_without_the_run_token_header(base_url):
    seen = []
    client = client_for(_recording(seen), base_url=base_url)

    client.post("/rft/metrics", json_body={"run_id": "run-1", "metrics": {"loss": 1.0}})

    assert not client.internal
    assert client.api_prefix == "http://testserver/api/v1"
    assert str(seen[0].url) == "http://testserver/api/v1/rft/metrics"
    assert "x-api-key" not in seen[0].headers
    assert seen[0].headers["Authorization"] == "Bearer test-key"


def test_an_injected_client_is_authenticated_per_request():
    """The pool's default headers are also sent per call, so a caller-supplied
    ``httpx.Client`` without them still authenticates."""
    seen = []
    client = client_for(_recording(seen))

    client.get("/evaluations/x")

    assert seen[0].headers["Authorization"] == "Bearer test-key"
    assert seen[0].headers["User-Agent"].startswith("prime-runs/")


@pytest.mark.parametrize(
    "base_url,expected_prefix",
    [
        ("http://rft", "http://rft/api/v1"),
        ("http://rft/", "http://rft/api/v1"),
        ("https://rft.internal:8080", "https://rft.internal:8080/api/v1"),
        ("http://api", "http://api/api/v1"),
        ("http://api/v1", "http://api/v1/api/v1"),
        (
            "https://platform.test/proxy/api/internal/rft",
            "https://platform.test/proxy/api/internal",
        ),
    ],
)
def test_only_the_path_is_normalised_never_a_host_named_like_a_suffix(base_url, expected_prefix):
    """A service host called ``rft`` or ``api`` (Docker, Kubernetes) is not a path
    suffix; the API path is recognised on the URL's path only."""
    client = client_for(lambda request: httpx.Response(200, json={}), base_url=base_url)

    assert client.api_prefix == expected_prefix


def test_an_injected_client_signs_each_attempt(monkeypatch):
    pem = (
        _dpop.generate_key()
        .private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        .decode()
    )
    monkeypatch.setenv(_dpop.DPOP_KEY_ENV_VAR, pem)
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(503 if len(seen) == 1 else 200, json={"ok": True})

    client_for(handler).get("/evaluations/x")

    first, retry = seen
    assert first.headers["Authorization"] == "DPoP test-key"
    assert first.headers["DPoP"] != retry.headers["DPoP"]


def test_shared_injected_client_supports_multiple_bound_keys_without_wiping_proofs():
    import base64
    import hashlib
    import json

    key_a = _dpop.generate_key()
    key_b = _dpop.generate_key()
    _dpop.store_device_key("key-a", key_a)
    _dpop.store_device_key("key-b", key_b)

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/redirect"):
            return httpx.Response(307, headers={"Location": "http://storage.other/blob"})
        return httpx.Response(200, json={"ok": True})

    shared = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    client_a = PlatformClient(api_key="key-a", base_url="http://testserver", client=shared)
    client_b = PlatformClient(api_key="key-b", base_url="http://testserver", client=shared)
    # Re-attaching the same key must not accumulate duplicate signers.
    PlatformClient(api_key="key-a", base_url="http://testserver", client=shared)
    assert len(shared.event_hooks["request"]) == 2

    client_a.get("/evaluations/a")
    client_b.get("/evaluations/b")
    client_a.get("/evaluations/redirect")

    req_a, req_b, req_redirect, req_cross_origin = seen
    assert req_a.headers["Authorization"] == "DPoP key-a"
    assert req_b.headers["Authorization"] == "DPoP key-b"
    assert "DPoP" in req_a.headers
    assert "DPoP" in req_b.headers

    def _decode_part(part: str) -> dict:
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))

    jwk_a, claims_a = (
        _decode_part(req_a.headers["DPoP"].split(".")[0])["jwk"],
        _decode_part(req_a.headers["DPoP"].split(".")[1]),
    )
    jwk_b, claims_b = (
        _decode_part(req_b.headers["DPoP"].split(".")[0])["jwk"],
        _decode_part(req_b.headers["DPoP"].split(".")[1]),
    )
    assert jwk_a == _dpop._public_jwk(key_a)
    assert jwk_b == _dpop._public_jwk(key_b)
    assert claims_a["ath"] == _dpop._b64url(hashlib.sha256(b"key-a").digest())
    assert claims_b["ath"] == _dpop._b64url(hashlib.sha256(b"key-b").digest())

    # Cross-origin redirect strips Authorization, so DPoP is stripped too.
    assert "DPoP" in req_redirect.headers
    assert "Authorization" not in req_cross_origin.headers
    assert "DPoP" not in req_cross_origin.headers

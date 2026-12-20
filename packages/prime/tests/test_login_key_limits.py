import base64
import hashlib
import json
from typing import Any, Dict, List, Optional

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from prime_cli.core import dpop
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "COLUMNS": "200",
    "LINES": "50",
    "PRIME_DISABLE_VERSION_CHECK": "1",
}


class FakeResponse:
    def __init__(self, payload: Dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> Dict[str, Any]:
        return self._payload


class FakeBackend:
    """Stands in for the challenge endpoints, approving on the first poll."""

    def __init__(self) -> None:
        self.generate_bodies: List[Dict[str, Any]] = []
        self.supports_dpop = True

    def post(self, url: str, json: Dict[str, Any]) -> FakeResponse:
        self.generate_bodies.append(json)
        if "dpopProof" in json and not self.supports_dpop:
            return FakeResponse({"detail": "dpopProof is only supported for admin keys"}, 422)
        self.public_pem = json["encryptionPublicKey"]
        return FakeResponse({"challenge": "code", "status_auth_token": "status"})

    def get(self, url: str, params: Dict[str, Any], headers: Dict[str, str]) -> FakeResponse:
        public_key = serialization.load_pem_public_key(self.public_pem.encode())
        encrypted = public_key.encrypt(  # type: ignore[union-attr]
            b"pit_minted",
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )
        return FakeResponse({"result": base64.b64encode(encrypted).decode()})


@pytest.fixture
def backend(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRIME_API_KEY", raising=False)
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))

    fake = FakeBackend()
    monkeypatch.setattr("prime_cli.commands.login.httpx.post", fake.post)
    monkeypatch.setattr("prime_cli.commands.login.httpx.get", fake.get)

    def mock_get(self: Any, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if endpoint == "/user/whoami":
            return {"data": {"id": "user-id", "name": "Test User"}}
        return {"data": [], "total_count": 0}

    monkeypatch.setattr("prime_cli.commands.login.APIClient.get", mock_get)
    return fake


def test_login_sends_requested_key_limits(backend: FakeBackend) -> None:
    result = runner.invoke(
        app,
        ["login", "--headless", "--max-concurrent-sandboxes", "10", "--max-tunnel-ttl-hours", "2"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert backend.generate_bodies[0]["limits"] == {
        "maxConcurrentSandboxes": 10,
        "maxTunnelTtlHours": 2,
    }
    assert "Successfully logged in!" in result.output
    assert "maxConcurrentSandboxes=10" in result.output


def test_login_without_limit_flags_sends_no_limits(backend: FakeBackend) -> None:
    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert "limits" not in backend.generate_bodies[0]
    assert "API key limits" not in result.output


def test_login_rejects_out_of_range_limit(backend: FakeBackend) -> None:
    result = runner.invoke(app, ["login", "--max-tunnel-ttl-hours", "0"], env=TEST_ENV)

    assert result.exit_code != 0
    assert backend.generate_bodies == []


def test_login_binds_the_key_to_this_device(backend: FakeBackend) -> None:
    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    body = backend.generate_bodies[0]
    claims = json.loads(base64.urlsafe_b64decode(body["dpopProof"].split(".")[1] + "=="))
    encryption_key_hash = hashlib.sha256(body["encryptionPublicKey"].encode()).digest()
    assert claims["ath"] == base64.urlsafe_b64encode(encryption_key_hash).rstrip(b"=").decode()
    device_key = dpop.load_device_key("pit_minted")
    assert device_key is not None
    assert dpop.device_code(device_key) in result.output


def test_login_binds_the_key_to_prime_dpop_key_when_set(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI signs every request with PRIME_DPOP_KEY, so login binds to it."""
    env_key = dpop.generate_key()
    pem = env_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    result = runner.invoke(
        app, ["login", "--headless"], env={**TEST_ENV, dpop.DPOP_KEY_ENV_VAR: pem.decode()}
    )

    assert result.exit_code == 0, result.output
    assert dpop.device_code(env_key) in result.output


def test_login_falls_back_to_an_unbound_key_on_an_older_platform(
    backend: FakeBackend,
) -> None:
    backend.supports_dpop = False
    result = runner.invoke(app, ["login", "--headless"], env=TEST_ENV)

    assert result.exit_code == 0, result.output
    assert [("dpopProof" in body) for body in backend.generate_bodies] == [True, False]
    assert dpop.load_device_key("pit_minted") is None
    assert "device code" not in result.output

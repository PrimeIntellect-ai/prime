import base64
import hashlib
import json
from pathlib import Path

import httpx
import keyring
import keyring.backend
import keyring.backends.fail
import keyring.errors
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from prime_cli.commands import config as config_command
from prime_cli.core import dpop
from prime_cli.main import app
from typer.testing import CliRunner

PACKAGES = Path(__file__).resolve().parents[2]
COPIES = [
    "prime-sandboxes/src/prime_sandboxes/core/dpop.py",
    "prime-evals/src/prime_evals/core/dpop.py",
    "prime-tunnel/src/prime_tunnel/core/dpop.py",
    "prime-runs/src/prime_runs/_dpop.py",
]


def _b64decode(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _verified(proof: str) -> tuple[dict, dict]:
    """Header and claims of a proof whose signature its own JWK verifies."""
    header_b64, claims_b64, signature_b64 = proof.split(".")
    header = json.loads(_b64decode(header_b64))
    jwk = header["jwk"]
    public_key = ec.EllipticCurvePublicNumbers(
        int.from_bytes(_b64decode(jwk["x"]), "big"),
        int.from_bytes(_b64decode(jwk["y"]), "big"),
        ec.SECP256R1(),
    ).public_key()
    signature = _b64decode(signature_b64)
    public_key.verify(
        encode_dss_signature(
            int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big")
        ),
        f"{header_b64}.{claims_b64}".encode(),
        ec.ECDSA(hashes.SHA256()),
    )
    return header, json.loads(_b64decode(claims_b64))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(dpop.DPOP_KEY_ENV_VAR, raising=False)
    monkeypatch.delenv("PRIME_API_KEY", raising=False)
    monkeypatch.delenv("PRIME_BASE_URL", raising=False)
    return tmp_path


@pytest.mark.parametrize("copy", COPIES)
def test_every_package_ships_the_same_module(copy):
    assert (PACKAGES / copy).read_text() == Path(dpop.__file__).read_text()


def test_proof_is_a_signed_dpop_jwt_for_the_request():
    key = dpop.generate_key()

    header, claims = _verified(
        dpop.sign_proof(key, "post", "https://api.example.com/api/v1/pods?x=1#f", "pit_key")
    )

    assert (header["typ"], header["alg"], set(header["jwk"])) == (
        "dpop+jwt",
        "ES256",
        {"kty", "crv", "x", "y"},
    )
    assert claims["htm"] == "POST"
    assert claims["htu"] == "https://api.example.com/api/v1/pods"
    expected_ath = base64.urlsafe_b64encode(hashlib.sha256(b"pit_key").digest())
    assert claims["ath"] == expected_ath.rstrip(b"=").decode()
    assert "ath" not in _verified(dpop.sign_proof(key, "GET", "https://x"))[1]


def test_unbound_key_stays_bearer(home):
    assert dpop.client_auth("pit_unbound") == ("Bearer pit_unbound", [])
    assert dpop.auth_headers("pit_unbound", "GET", "https://x") == {
        "Authorization": "Bearer pit_unbound"
    }


def test_stored_key_is_found_from_the_api_key_and_deleted_with_it(home):
    key = dpop.generate_key()
    dpop.store_device_key("pit_bound", key)

    key_file = next((home / ".prime" / "keys").iterdir())
    assert key_file.stat().st_mode & 0o777 == 0o600
    assert dpop.device_code(dpop.load_device_key("pit_bound")) == dpop.device_code(key)
    assert dpop.load_device_key("pit_other") is None

    dpop.delete_device_key("pit_bound")
    assert dpop.load_device_key("pit_bound") is None


def test_env_key_signs_for_a_key_used_off_this_device(home, monkeypatch):
    key = dpop.generate_key()
    pem = key.private_bytes(
        dpop.serialization.Encoding.PEM,
        dpop.serialization.PrivateFormat.PKCS8,
        dpop.serialization.NoEncryption(),
    ).decode()
    monkeypatch.setenv(dpop.DPOP_KEY_ENV_VAR, pem.replace("\n", "\\n"))

    assert dpop.device_code(dpop.load_device_key("pit_ci")) == dpop.device_code(key)


def test_bound_client_signs_each_request_for_its_own_url(home):
    dpop.store_device_key("pit_bound", dpop.generate_key())
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/old":
            return httpx.Response(307, headers={"Location": "/new"})
        return httpx.Response(200)

    authorization, hooks = dpop.client_auth("pit_bound")
    with httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": authorization},
        event_hooks={"request": hooks},
        follow_redirects=True,
    ) as client:
        client.get("https://api.example.com/old")
        client.get("https://other.example.com/x", headers={"Authorization": "Bearer gw"})

    old, new, other = seen
    assert old.headers["Authorization"] == "DPoP pit_bound"
    assert _verified(old.headers["DPoP"])[1]["htu"] == "https://api.example.com/old"
    assert _verified(new.headers["DPoP"])[1]["htu"] == "https://api.example.com/new"
    assert "DPoP" not in other.headers


def test_keygen_prints_a_matching_key_pair():
    result = CliRunner().invoke(app, ["auth", "keygen"])

    assert result.exit_code == 0, result.output
    private_line, *public_lines = result.stdout.strip().splitlines()
    key = dpop._load_private_key(private_line)
    public = serialization.load_pem_public_key("\n".join(public_lines).encode())
    assert public.public_numbers() == key.public_key().public_numbers()
    assert dpop.device_code(key) in result.stderr


def _pem(key: ec.EllipticCurvePrivateKey) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


class _Platform:
    """Stands in for /user/whoami: refuses pending or bound keys without a matching proof."""

    def __init__(self, *, pending=False, bound_to=None, reject_first_use=False):
        self.pending = pending
        self.bound_to = bound_to
        self.reject_first_use = reject_first_use
        self.signed_with = []

    def client(self, api_key):
        key = dpop.load_device_key(api_key)
        platform = self

        class Client:
            def get(self, path):
                if platform.pending:
                    if key is None:
                        raise config_command.APIError(
                            "This key binds to the first device that uses it."
                        )
                    if platform.reject_first_use:
                        raise config_command.APIError("Another device bound this key first.")
                if platform.bound_to is not None:
                    if key is None:
                        raise config_command.APIError(
                            "This key is bound to a device: send Authorization: DPoP."
                        )
                    if dpop.device_code(key) != dpop.device_code(platform.bound_to):
                        raise config_command.APIError(
                            "This key is bound to a different device key."
                        )
                platform.signed_with.append(key and dpop.device_code(key))
                return {"data": {"id": "user-1"}}

        return Client()


def test_set_api_key_leaves_an_unbound_key_on_bearer(home, monkeypatch):
    platform = _Platform(pending=False)
    monkeypatch.setattr(config_command, "APIClient", platform.client)

    result = CliRunner().invoke(
        app, ["config", "set-api-key", "pit_plain"], env={"PRIME_DISABLE_VERSION_CHECK": "1"}
    )

    assert result.exit_code == 0, result.output
    assert platform.signed_with == [None]
    assert dpop.load_device_key("pit_plain") is None


def test_set_api_key_leaves_an_unbound_key_on_bearer_even_with_env_key(home, monkeypatch):
    platform = _Platform(pending=False)
    monkeypatch.setattr(config_command, "APIClient", platform.client)
    env = {
        "PRIME_DISABLE_VERSION_CHECK": "1",
        dpop.DPOP_KEY_ENV_VAR: _pem(dpop.generate_key()).replace("\n", "\\n"),
    }

    result = CliRunner().invoke(app, ["config", "set-api-key", "pit_plain"], env=env)

    assert result.exit_code == 0, result.output
    assert platform.signed_with == [None]
    assert dpop.load_device_key("pit_plain") is None


def test_set_api_key_binds_a_first_use_key_to_this_device(home, monkeypatch):
    platform = _Platform(pending=True)
    monkeypatch.setattr(config_command, "APIClient", platform.client)

    result = CliRunner().invoke(
        app, ["config", "set-api-key", "pit_pending"], env={"PRIME_DISABLE_VERSION_CHECK": "1"}
    )

    assert result.exit_code == 0, result.output
    assert platform.signed_with == [dpop.device_code(dpop.load_device_key("pit_pending"))]


def test_set_api_key_failed_first_use_retry_leaves_no_stored_key(home, monkeypatch):
    from prime_cli.core import Config

    Config().set_api_key("pit_existing")
    platform = _Platform(pending=True, reject_first_use=True)
    monkeypatch.setattr(config_command, "APIClient", platform.client)

    result = CliRunner().invoke(
        app, ["config", "set-api-key", "pit_pending"], env={"PRIME_DISABLE_VERSION_CHECK": "1"}
    )

    assert result.exit_code == 1
    assert "configured successfully" not in result.output
    assert dpop.load_device_key("pit_pending") is None
    assert Config().api_key == "pit_existing"


def test_set_api_key_keeps_a_generated_private_key(home, monkeypatch):
    generated = dpop.generate_key()
    platform = _Platform(bound_to=generated)
    monkeypatch.setattr(config_command, "APIClient", platform.client)
    dpop.store_device_key("pit_public", dpop.generate_key())
    env = {
        "PRIME_DISABLE_VERSION_CHECK": "1",
        dpop.DPOP_KEY_ENV_VAR: _pem(generated).replace("\n", "\\n"),
    }

    result = CliRunner().invoke(app, ["config", "set-api-key", "pit_public"], env=env)

    assert result.exit_code == 0, result.output
    assert dpop.device_code(dpop.load_device_key("pit_public")) == dpop.device_code(generated)


def test_set_api_key_explains_a_key_bound_to_a_pasted_public_key(home, monkeypatch):
    platform = _Platform(bound_to=dpop.generate_key())
    monkeypatch.setattr(config_command, "APIClient", platform.client)
    result = CliRunner().invoke(
        app, ["config", "set-api-key", "pit_public"], env={"PRIME_DISABLE_VERSION_CHECK": "1"}
    )

    assert result.exit_code == 1
    assert dpop.DPOP_KEY_ENV_VAR in result.output
    assert "configured successfully" not in result.output


def test_set_api_key_mismatch_preserves_existing_device_key_and_config(home, monkeypatch):
    from prime_cli.core import Config

    device_a = dpop.generate_key()
    wrong_key = dpop.generate_key()
    dpop.store_device_key("pit_bound", device_a)
    Config().set_api_key("pit_prev")

    platform = _Platform(bound_to=device_a)
    monkeypatch.setattr(config_command, "APIClient", platform.client)
    env = {
        "PRIME_DISABLE_VERSION_CHECK": "1",
        dpop.DPOP_KEY_ENV_VAR: _pem(wrong_key).replace("\n", "\\n"),
    }

    result = CliRunner().invoke(app, ["config", "set-api-key", "pit_bound"], env=env)

    assert result.exit_code == 1
    assert dpop.DPOP_KEY_ENV_VAR in result.output
    assert "configured successfully" not in result.output
    assert dpop.device_code(dpop.load_device_key("pit_bound")) == dpop.device_code(device_a)
    assert Config().api_key == "pit_prev"


def test_set_api_key_rejects_malformed_env_key_before_mutating_config(home):
    from prime_cli.core import Config

    Config().set_api_key("pit_prev")
    env = {"PRIME_DISABLE_VERSION_CHECK": "1", dpop.DPOP_KEY_ENV_VAR: "not-a-private-key"}

    result = CliRunner().invoke(app, ["config", "set-api-key", "pit_new"], env=env)

    assert result.exit_code == 1
    assert f"Invalid {dpop.DPOP_KEY_ENV_VAR}" in result.output
    assert "Traceback" not in result.output
    assert Config().api_key == "pit_prev"


def test_k8s_token_rejects_malformed_env_key_cleanly(home):
    from prime_cli.commands.auth import EXIT_AUTH_EXPIRED
    from prime_cli.core import Config
    from prime_cli.utils import kube_token_cache

    config = Config()
    config.set_api_key("pit_k8s")
    env = {
        "PRIME_DISABLE_VERSION_CHECK": "1",
        kube_token_cache.KEY_FINGERPRINT_ENV: kube_token_cache.key_fingerprint(
            base_url=config.base_url, api_key="pit_k8s"
        ),
        dpop.DPOP_KEY_ENV_VAR: "not-a-private-key",
    }

    result = CliRunner().invoke(app, ["auth", "k8s-token", "--cluster", "c1"], env=env)

    assert result.exit_code == EXIT_AUTH_EXPIRED
    assert result.stdout == ""
    assert f"Invalid {dpop.DPOP_KEY_ENV_VAR}" in result.stderr
    assert "Traceback" not in result.stderr


class _MemoryKeyring(keyring.backend.KeyringBackend):
    priority = 1

    def __init__(self, locked=False):
        super().__init__()
        self.passwords = {}
        self.locked = locked

    def get_password(self, service, username):
        return self.passwords.get((service, username))

    def set_password(self, service, username, password):
        if self.locked:
            raise keyring.errors.KeyringLocked("locked")
        self.passwords[(service, username)] = password

    def delete_password(self, service, username):
        if self.locked:
            raise keyring.errors.KeyringLocked("locked")
        if self.passwords.pop((service, username), None) is None:
            raise keyring.errors.PasswordDeleteError("not found")


def test_a_missing_key_is_looked_up_again(home):
    assert dpop.load_device_key("pit_later") is None
    key = dpop.generate_key()
    dpop.store_device_key("pit_later", key)
    dpop._device_keys.clear()

    assert dpop.device_code(dpop.load_device_key("pit_later")) == dpop.device_code(key)


def test_storing_in_the_keychain_removes_a_stale_file_copy(home):
    dpop.store_device_key("pit_moved", dpop.generate_key())
    keyring.set_keyring(_MemoryKeyring())
    key = dpop.generate_key()
    dpop.store_device_key("pit_moved", key)
    dpop._device_keys.clear()

    assert not any((home / ".prime" / "keys").iterdir())
    assert dpop.device_code(dpop.load_device_key("pit_moved")) == dpop.device_code(key)


def test_deleting_from_a_locked_keychain_is_reported(home):
    keyring.set_keyring(_MemoryKeyring(locked=True))

    with pytest.raises(keyring.errors.KeyringLocked):
        dpop.delete_device_key("pit_locked")


def test_a_locked_keychain_still_stores_the_key_in_the_file(home):
    keyring.set_keyring(_MemoryKeyring(locked=True))
    key = dpop.generate_key()
    dpop.store_device_key("pit_locked", key)

    assert (home / ".prime" / "keys").exists()
    keyring.set_keyring(keyring.backends.fail.Keyring())
    dpop._device_keys.clear()
    assert dpop.device_code(dpop.load_device_key("pit_locked")) == dpop.device_code(key)

"""DPoP (RFC 9449) proofs for API keys bound to a device: by `prime login`, or
in the dashboard to a pasted public key or to the first device that uses them.

A bound key only works on the platform API together with a fresh proof signed
by the device key it was bound to, so a copied key on its own is useless there.
The device key is found from the API key alone, so every prime package and
context that holds the key signs with it.

Kept identical in every prime package that calls the platform API; a test
fails when the copies drift.
"""

import base64
import contextlib
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Callable, Iterator, Optional

import httpx
import keyring
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from keyring.errors import KeyringError, NoKeyringError, PasswordDeleteError

DPOP_KEY_ENV_VAR = "PRIME_DPOP_KEY"
KEYRING_SERVICE = "prime-dpop"

# Only keys found: a miss is looked up again, in case the keychain was locked.
_device_keys: dict[str, ec.EllipticCurvePrivateKey] = {}
_override_keys: dict[str, Optional[ec.EllipticCurvePrivateKey]] = {}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _b64url_json(value: dict) -> str:
    return _b64url(json.dumps(value, separators=(",", ":")).encode())


def generate_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def _load_private_key(pem: str) -> ec.EllipticCurvePrivateKey:
    # CI secret stores and .env files often hold the PEM on one line with
    # literal "\n" separators.
    try:
        key = serialization.load_pem_private_key(pem.strip().replace("\\n", "\n").encode(), None)
    except TypeError as exc:
        raise ValueError("DPoP key must not be encrypted") from exc
    if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("DPoP key must be an EC P-256 private key")
    return key


def _public_jwk(key: ec.EllipticCurvePrivateKey) -> dict:
    # Fixed 32-byte coordinates: the server rejects a P-256 JWK whose leading
    # zero bytes were dropped.
    numbers = key.public_key().public_numbers()
    return {
        "kty": "EC",
        "crv": "P-256",
        "x": _b64url(numbers.x.to_bytes(32, "big")),
        "y": _b64url(numbers.y.to_bytes(32, "big")),
    }


def device_code(key: ec.EllipticCurvePrivateKey) -> str:
    """What the approval page shows, so the user can match it to this terminal."""
    canonical = json.dumps(_public_jwk(key), separators=(",", ":"), sort_keys=True)
    jkt = _b64url(hashlib.sha256(canonical.encode()).digest())
    return f"{jkt[:4]}-{jkt[4:8]}"


def sign_proof(
    key: ec.EllipticCurvePrivateKey, method: str, url: str, access_token: Optional[str] = None
) -> str:
    header = {"typ": "dpop+jwt", "alg": "ES256", "jwk": _public_jwk(key)}
    claims = {
        "jti": uuid.uuid4().hex,
        "htm": method.upper(),
        "htu": url.split("?", 1)[0].split("#", 1)[0],
        "iat": int(time.time()),
    }
    if access_token:
        claims["ath"] = _b64url(hashlib.sha256(access_token.encode()).digest())
    signing_input = f"{_b64url_json(header)}.{_b64url_json(claims)}"
    r, s = decode_dss_signature(key.sign(signing_input.encode(), ec.ECDSA(hashes.SHA256())))
    return f"{signing_input}.{_b64url(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


def _account(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:32]


def _key_file(api_key: str) -> Path:
    return Path.home() / ".prime" / "keys" / f"{_account(api_key)}.pem"


def store_device_key(api_key: str, key: ec.EllipticCurvePrivateKey) -> None:
    """In the OS keychain, else a 0600 file where there is none (headless Linux).
    The other place's copy is removed, so a stale key is never read instead."""
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    key_file = _key_file(api_key)
    try:
        keyring.set_password(KEYRING_SERVICE, _account(api_key), pem)
        key_file.unlink(missing_ok=True)
    except KeyringError:
        # Best effort: a locked keychain refuses this too, and the key must
        # still land in the file.
        with contextlib.suppress(KeyringError):
            _delete_from_keychain(api_key)
        key_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        key_file.touch(mode=0o600)
        key_file.write_text(pem)
    _device_keys[api_key] = key


def _delete_from_keychain(api_key: str) -> None:
    try:
        keyring.delete_password(KEYRING_SERVICE, _account(api_key))
    except (PasswordDeleteError, NoKeyringError):
        pass  # none stored, or no keychain on this machine


def delete_device_key(api_key: str) -> None:
    """Raises KeyringError when the keychain refuses, e.g. while locked."""
    _device_keys.pop(api_key, None)
    _key_file(api_key).unlink(missing_ok=True)
    _delete_from_keychain(api_key)


def env_device_key() -> Optional[ec.EllipticCurvePrivateKey]:
    """``PRIME_DPOP_KEY``'s key, which signs for every API key."""
    pem = os.getenv(DPOP_KEY_ENV_VAR)
    return _load_private_key(pem) if pem else None


@contextlib.contextmanager
def override_device_key(api_key: str, key: Optional[ec.EllipticCurvePrivateKey]) -> Iterator[None]:
    """Try ``key`` (or ``None`` for Bearer) for ``api_key`` before storing it."""
    had_prev = api_key in _override_keys
    prev = _override_keys.get(api_key)
    _override_keys[api_key] = key
    try:
        yield
    finally:
        if had_prev:
            _override_keys[api_key] = prev
        else:
            _override_keys.pop(api_key, None)


def load_device_key(api_key: str) -> Optional[ec.EllipticCurvePrivateKey]:
    """The device key `api_key` is bound to, or ``PRIME_DPOP_KEY`` for a bound
    key used where the keychain isn't (CI); None for an unbound key."""
    if api_key in _override_keys:
        return _override_keys[api_key]
    env_key = env_device_key()
    if env_key:
        return env_key
    if api_key not in _device_keys:
        try:
            pem = keyring.get_password(KEYRING_SERVICE, _account(api_key))
        except KeyringError:
            pem = None
        key_file = _key_file(api_key)
        if not pem and key_file.exists():
            pem = key_file.read_text()
        if not pem:
            return None
        _device_keys[api_key] = _load_private_key(pem)
    return _device_keys[api_key]


class DPoPSigner:
    """httpx request event hook that signs a fresh proof for every request.

    An event hook rather than ``httpx.Auth``: hooks also run for each redirect
    hop, and every hop needs its own proof for its own URL. A request whose
    ``Authorization`` is not this key's (another host's token) is left alone.
    """

    def __init__(self, access_token: str, key: ec.EllipticCurvePrivateKey):
        self.access_token = access_token
        self.key = key
        self.authorization = f"DPoP {access_token}"

    def __call__(self, request: httpx.Request) -> None:
        auth = request.headers.get("Authorization") or ""
        if auth != self.authorization:
            if not auth.startswith("DPoP "):
                request.headers.pop("DPoP", None)
            return
        request.headers["DPoP"] = sign_proof(
            self.key, request.method, str(request.url), self.access_token
        )

    async def async_hook(self, request: httpx.Request) -> None:
        self(request)


def client_auth(api_key: str, *, asynchronous: bool = False) -> tuple[str, list[Callable]]:
    """The ``Authorization`` header for an httpx client that calls the platform
    API with ``api_key``, and the request hooks that sign it when it is bound."""
    key = load_device_key(api_key)
    if key is None:
        return f"Bearer {api_key}", []
    signer = DPoPSigner(api_key, key)
    return signer.authorization, [signer.async_hook if asynchronous else signer]


def auth_headers(api_key: str, method: str, url: str) -> dict[str, str]:
    """Headers for one platform API request outside a signing client."""
    key = load_device_key(api_key)
    if key is None:
        return {"Authorization": f"Bearer {api_key}"}
    return {"Authorization": f"DPoP {api_key}", "DPoP": sign_proof(key, method, url, api_key)}

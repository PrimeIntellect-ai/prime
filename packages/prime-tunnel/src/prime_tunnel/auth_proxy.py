"""Auth proxy that puts Prime sign-in in front of a tunnel.

The tunnel forwards to this proxy instead of to the service, and the proxy lets
a request through only when it comes from an allowed Prime user:

- API clients send their Prime API key, as ``X-Prime-Api-Key: <key>`` or
  ``Authorization: Bearer <key>``. The key is checked with ``/user/whoami``.
- Browsers without a session are sent to a sign-in page that uses the same
  approval flow as ``prime login``: the visitor approves on the Prime platform
  (signing in first if they have no session there), and the proxy then sets a
  session cookie for this tunnel's host.

Prime credentials are removed before a request is forwarded. The service gets
``X-Prime-User-Id``, ``X-Prime-User-Name`` and ``X-Prime-User-Email`` instead.

Needs the ``protect`` extra: ``pip install 'prime-tunnel[protect]'``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from importlib import resources
from typing import Iterable, Optional
from urllib.parse import quote, urlsplit

import httpx

from prime_tunnel.exceptions import TunnelAuthError, TunnelError

try:
    import aiohttp
    from aiohttp import web
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
    from cryptography.hazmat.primitives.asymmetric import rsa
except ImportError as e:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "Protected tunnels need extra packages: pip install 'prime-tunnel[protect]'"
    ) from e

logger = logging.getLogger(__name__)

AUTH_PREFIX = "/__prime_auth"
SESSION_COOKIE = "__prime_tunnel_session"
LOGIN_COOKIE = "__prime_tunnel_login"
API_KEY_HEADER = "X-Prime-Api-Key"
PROBE_HEADER = "X-Prime-Tunnel-Probe"
IDENTITY_HEADERS = ("X-Prime-User-Id", "X-Prime-User-Name", "X-Prime-User-Email")

_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_WS_HANDSHAKE = {
    "sec-websocket-key",
    "sec-websocket-version",
    "sec-websocket-extensions",
    "sec-websocket-accept",
}

_KEY_CACHE_TTL = 60.0
_KEY_CACHE_DENY_TTL = 10.0
_KEY_CACHE_MAX = 1000
_LOGIN_TTL = 600.0
_LOGIN_MAX = 200
_LOGIN_POLL_MIN_INTERVAL = 2.0


@dataclass(frozen=True)
class PrimeUser:
    """A Prime user the proxy has identified."""

    user_id: str
    name: Optional[str] = None
    email: Optional[str] = None


class AccessPolicy:
    """Who may use a protected tunnel.

    Allowed: the owner, anyone listed in ``allowed_users`` (user IDs or emails),
    members of ``team_id``, or every Prime user when ``allow_all`` is set.
    """

    def __init__(
        self,
        owner_user_id: str,
        team_id: Optional[str] = None,
        allowed_users: Optional[Iterable[str]] = None,
        allow_all: bool = False,
    ):
        self.owner_user_id = owner_user_id
        self.team_id = team_id
        self.allowed_users = {u.strip().lower() for u in (allowed_users or []) if u.strip()}
        self.allow_all = allow_all

    async def permits(self, user: PrimeUser, api: "PrimeAPI", api_key: str) -> bool:
        if self.allow_all or user.user_id == self.owner_user_id:
            return True
        if user.user_id.lower() in self.allowed_users:
            return True
        if user.email and user.email.lower() in self.allowed_users:
            return True
        if self.team_id:
            return self.team_id in await api.team_ids(api_key)
        return False


class ChallengeExpired(Exception):
    """The platform no longer knows the sign-in challenge."""


class PrimeAPI:
    """The few Prime API calls the proxy makes."""

    def __init__(self, base_url: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def whoami(self, api_key: str) -> Optional[PrimeUser]:
        """The user an API key belongs to, or None if the key is not accepted."""
        r = await self._client.get(
            f"{self.base_url}/api/v1/user/whoami",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        if r.status_code in (401, 403):
            return None
        r.raise_for_status()
        data = r.json().get("data") or {}
        user_id = data.get("id")
        if not user_id:
            return None
        return PrimeUser(user_id=str(user_id), name=data.get("name"), email=data.get("email"))

    async def team_ids(self, api_key: str) -> set[str]:
        """IDs of the teams the key's user belongs to."""
        ids: set[str] = set()
        offset, limit = 0, 100
        while True:
            r = await self._client.get(
                f"{self.base_url}/api/v1/user/teams",
                params={"offset": offset, "limit": limit},
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if r.status_code in (401, 403):
                return ids
            r.raise_for_status()
            body = r.json()
            batch = body.get("data") or []
            ids.update(str(t["teamId"]) for t in batch if t.get("teamId"))
            offset += limit
            if not batch or offset >= body.get("total_count", 0):
                return ids

    async def create_challenge(self, public_pem: str) -> tuple[str, str]:
        """Start a sign-in approval. Returns (challenge code, status token)."""
        r = await self._client.post(
            f"{self.base_url}/api/v1/auth_challenge/generate",
            json={"encryptionPublicKey": public_pem},
        )
        r.raise_for_status()
        data = r.json()
        return data["challenge"], data["status_auth_token"]

    async def challenge_result(self, challenge: str, status_token: str) -> Optional[bytes]:
        """The encrypted API key once the visitor approved, else None."""
        r = await self._client.get(
            f"{self.base_url}/api/v1/auth_challenge/status",
            params={"challenge": challenge},
            headers={"Authorization": f"Bearer {status_token}"},
        )
        if r.status_code == 404:
            raise ChallengeExpired()
        r.raise_for_status()
        result = r.json().get("result")
        return base64.b64decode(result) if result else None


@dataclass
class _PendingLogin:
    private_key: "rsa.RSAPrivateKey"
    challenge: str
    status_token: str
    next_path: str
    created: float = field(default_factory=time.monotonic)
    last_poll: float = 0.0
    user: Optional[PrimeUser] = None
    denied: bool = False
    expired: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _safe_next(value: Optional[str]) -> str:
    """Keep redirects on this host: only paths, never another origin."""
    if not value or not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    parts = urlsplit(value)
    if parts.scheme or parts.netloc or parts.path.startswith(AUTH_PREFIX):
        return "/"
    return value


class AuthProxy:
    """Reverse proxy to ``upstream_host:upstream_port`` that requires Prime auth."""

    def __init__(
        self,
        upstream_port: int,
        policy: AccessPolicy,
        api: PrimeAPI,
        frontend_url: str,
        upstream_host: str = "127.0.0.1",
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        session_ttl: float = 12 * 3600,
        secure_cookies: bool = True,
        session_secret: Optional[bytes] = None,
    ):
        self.upstream_port = upstream_port
        self.upstream_host = upstream_host
        self.policy = policy
        self.api = api
        self.frontend_url = frontend_url.rstrip("/")
        self.listen_host = listen_host
        self.listen_port = listen_port
        self.session_ttl = session_ttl
        self.secure_cookies = secure_cookies
        self.probe_token = secrets.token_urlsafe(32)
        self._secret = session_secret or secrets.token_bytes(32)
        self._key_cache: dict[str, tuple[Optional[PrimeUser], bool, float]] = {}
        self._logins: dict[str, _PendingLogin] = {}
        self._runner: Optional[web.AppRunner] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self.port: Optional[int] = None

    # -- lifecycle -------------------------------------------------------------

    async def start(self) -> int:
        """Start listening. Returns the port."""
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._session = aiohttp.ClientSession(
            auto_decompress=False,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
            cookie_jar=aiohttp.DummyCookieJar(),
        )
        self._runner = web.AppRunner(app, access_log=None, handle_signals=False)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.listen_host, self.listen_port)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return self.port

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        if self._session is not None:
            await self._session.close()
            self._session = None
        await self.api.close()

    # -- sessions --------------------------------------------------------------

    def _sign(self, payload: bytes) -> str:
        return _b64(hmac.new(self._secret, payload, hashlib.sha256).digest())

    def _make_session(self, user: PrimeUser) -> str:
        payload = json.dumps(
            {
                "uid": user.user_id,
                "name": user.name,
                "email": user.email,
                "exp": int(time.time() + self.session_ttl),
            },
            separators=(",", ":"),
        ).encode()
        return f"{_b64(payload)}.{self._sign(payload)}"

    def _read_session(self, value: Optional[str]) -> Optional[PrimeUser]:
        if not value or "." not in value:
            return None
        body, sig = value.rsplit(".", 1)
        try:
            payload = _unb64(body)
        except (ValueError, TypeError):
            return None
        if not hmac.compare_digest(sig, self._sign(payload)):
            return None
        try:
            data = json.loads(payload)
        except ValueError:
            return None
        if data.get("exp", 0) < time.time():
            return None
        return PrimeUser(user_id=data["uid"], name=data.get("name"), email=data.get("email"))

    def _set_cookie(self, resp: web.StreamResponse, name: str, value: str, max_age: int) -> None:
        resp.set_cookie(
            name,
            value,
            max_age=max_age,
            path="/",
            httponly=True,
            secure=self.secure_cookies,
            samesite="Lax",
        )

    # -- API keys --------------------------------------------------------------

    async def _check_key(self, api_key: str) -> tuple[Optional[PrimeUser], bool]:
        """(user, allowed) for an API key, cached briefly."""
        digest = hashlib.sha256(api_key.encode()).hexdigest()
        now = time.monotonic()
        cached = self._key_cache.get(digest)
        if cached and cached[2] > now:
            return cached[0], cached[1]
        user = await self.api.whoami(api_key)
        allowed = user is not None and await self.policy.permits(user, self.api, api_key)
        ttl = _KEY_CACHE_TTL if allowed else _KEY_CACHE_DENY_TTL
        if len(self._key_cache) >= _KEY_CACHE_MAX:
            self._key_cache = {k: v for k, v in self._key_cache.items() if v[2] > now}
            if len(self._key_cache) >= _KEY_CACHE_MAX:
                self._key_cache.clear()
        self._key_cache[digest] = (user, allowed, now + ttl)
        return user, allowed

    # -- request handling ------------------------------------------------------

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == AUTH_PREFIX or request.path.startswith(AUTH_PREFIX + "/"):
            return await self._handle_auth(request)

        if hmac.compare_digest(request.headers.get(PROBE_HEADER, ""), self.probe_token):
            return await self._forward(request, None, strip_authorization=False)

        api_key = request.headers.get(API_KEY_HEADER, "").strip()
        bearer = False
        if not api_key:
            auth = request.headers.get("Authorization", "")
            if auth[:7].lower() == "bearer ":
                api_key, bearer = auth[7:].strip(), True

        session_user = self._read_session(request.cookies.get(SESSION_COOKIE))
        if session_user and not request.headers.get(API_KEY_HEADER):
            # A browser with a session may still send its own Authorization header to
            # the service; leave that alone.
            return await self._forward(request, session_user, strip_authorization=False)

        if api_key:
            try:
                user, allowed = await self._check_key(api_key)
            except httpx.HTTPError as e:
                logger.warning("Prime API unreachable while checking a key: %s", e)
                return _json_error(503, "Could not reach Prime to check credentials")
            if allowed:
                return await self._forward(request, user, strip_authorization=bearer)
            if user is None:
                return _json_error(401, "Invalid Prime API key")
            return _json_error(403, "This Prime user has no access to this tunnel")

        if self._wants_html(request):
            login = self._logins.get(request.cookies.get(LOGIN_COOKIE, ""))
            if login is not None:
                # The visitor may come back here (e.g. with Back) after approving.
                try:
                    await self._advance_login(login)
                except (httpx.HTTPError, ValueError) as e:
                    logger.warning("Checking Prime sign-in failed: %s", e)
                if login.user is not None and not login.denied:
                    resp = web.HTTPFound(request.path_qs)
                    self._finish_login(resp, request.cookies[LOGIN_COOKIE], login)
                    raise resp
            raise web.HTTPFound(f"{AUTH_PREFIX}/login?next={quote(request.path_qs, safe='')}")

        resp = _json_error(401, "Prime authentication required")
        resp.headers["WWW-Authenticate"] = 'Bearer realm="prime-tunnel"'
        return resp

    @staticmethod
    def _wants_html(request: web.Request) -> bool:
        if request.method not in ("GET", "HEAD"):
            return False
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return False
        return "text/html" in request.headers.get("Accept", "")

    async def _handle_auth(self, request: web.Request) -> web.StreamResponse:
        action = request.path[len(AUTH_PREFIX) :].strip("/")
        if action == "login" and request.method == "GET":
            return await self._login_page(request)
        if action == "poll" and request.method == "GET":
            return await self._poll(request)
        if action == "logout":
            resp = web.HTTPFound("/")
            resp.del_cookie(SESSION_COOKIE, path="/")
            resp.del_cookie(LOGIN_COOKIE, path="/")
            raise resp
        if action == "me":
            user = self._read_session(request.cookies.get(SESSION_COOKIE))
            if user is None:
                return _json_error(401, "Not signed in")
            return web.json_response(
                {"user_id": user.user_id, "name": user.name, "email": user.email}
            )
        raise web.HTTPNotFound()

    def _prune_logins(self) -> None:
        now = time.monotonic()
        for login_id, login in list(self._logins.items()):
            if now - login.created > _LOGIN_TTL:
                del self._logins[login_id]
        while len(self._logins) >= _LOGIN_MAX:
            del self._logins[next(iter(self._logins))]

    async def _login_page(self, request: web.Request) -> web.StreamResponse:
        next_path = _safe_next(request.query.get("next"))
        if self._read_session(request.cookies.get(SESSION_COOKIE)):
            raise web.HTTPFound(next_path)

        login_id = request.cookies.get(LOGIN_COOKIE, "")
        login = self._logins.get(login_id)
        if login is None or login.expired or login.denied:
            self._prune_logins()
            private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            public_pem = (
                private_key.public_key()
                .public_bytes(
                    serialization.Encoding.PEM,
                    serialization.PublicFormat.SubjectPublicKeyInfo,
                )
                .decode()
            )
            try:
                challenge, status_token = await self.api.create_challenge(public_pem)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                logger.warning("Could not start Prime sign-in: %s", e)
                return _page(
                    503,
                    "Sign-in unavailable",
                    _error_body(
                        "Could not reach Prime Intellect to start sign-in. Try again shortly."
                    ),
                )
            login_id = secrets.token_urlsafe(24)
            login = _PendingLogin(private_key, challenge, status_token, next_path)
            self._logins[login_id] = login
        else:
            login.next_path = next_path

        approve_url = (
            f"{self.frontend_url}/dashboard/tokens/challenge?code={quote(login.challenge)}"
        )
        resp = _page(
            200,
            "Sign in",
            _login_body(approve_url, login.challenge, request.host),
            script=_LOGIN_JS,
        )
        self._set_cookie(resp, LOGIN_COOKIE, login_id, int(_LOGIN_TTL))
        return resp

    async def _advance_login(self, login: _PendingLogin) -> None:
        """Check with Prime whether the visitor approved, at most every couple of seconds."""
        async with login.lock:
            if login.user is not None or login.expired or login.denied:
                return
            now = time.monotonic()
            if now - login.last_poll < _LOGIN_POLL_MIN_INTERVAL:
                return
            login.last_poll = now
            try:
                encrypted = await self.api.challenge_result(login.challenge, login.status_token)
            except ChallengeExpired:
                login.expired = True
                return
            if encrypted is None:
                return
            api_key = login.private_key.decrypt(
                encrypted,
                asym_padding.OAEP(
                    mgf=asym_padding.MGF1(algorithm=hashes.SHA256()),
                    algorithm=hashes.SHA256(),
                    label=None,
                ),
            ).decode()
            user = await self.api.whoami(api_key)
            if user is None:
                login.expired = True
                return
            login.user = user
            login.denied = not await self.policy.permits(user, self.api, api_key)
            # The key was only needed to learn who approved; it is not kept.

    def _finish_login(self, resp: web.StreamResponse, login_id: str, login: _PendingLogin) -> None:
        assert login.user is not None
        session = self._make_session(login.user)
        self._set_cookie(resp, SESSION_COOKIE, session, int(self.session_ttl))
        resp.del_cookie(LOGIN_COOKIE, path="/")
        self._logins.pop(login_id, None)

    async def _poll(self, request: web.Request) -> web.StreamResponse:
        login_id = request.cookies.get(LOGIN_COOKIE, "")
        login = self._logins.get(login_id)
        if login is None:
            return web.json_response({"status": "expired"})
        try:
            await self._advance_login(login)
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("Checking Prime sign-in failed: %s", e)
            return web.json_response({"status": "pending"})
        if login.expired:
            return web.json_response({"status": "expired"})
        if login.denied:
            user = login.user
            who = (user.email or user.name or user.user_id) if user else "this user"
            return web.json_response({"status": "denied", "user": who})
        if login.user is None:
            return web.json_response({"status": "pending"})
        resp = web.json_response({"status": "done", "next": login.next_path})
        self._finish_login(resp, login_id, login)
        return resp

    # -- forwarding ------------------------------------------------------------

    def _upstream_headers(
        self, request: web.Request, user: Optional[PrimeUser], strip_authorization: bool
    ) -> dict[str, str]:
        drop = set(_HOP_BY_HOP)
        drop.update({API_KEY_HEADER.lower(), PROBE_HEADER.lower(), "cookie"})
        drop.update(h.lower() for h in IDENTITY_HEADERS)
        if strip_authorization:
            drop.add("authorization")
        headers: dict[str, str] = {}
        for name, value in request.headers.items():
            if name.lower() not in drop:
                headers[name] = value

        cookies = [
            f"{k}={v}"
            for k, v in request.cookies.items()
            if k not in (SESSION_COOKIE, LOGIN_COOKIE)
        ]
        if cookies:
            headers["Cookie"] = "; ".join(cookies)

        if user is not None:
            headers["X-Prime-User-Id"] = user.user_id
            if user.name:
                headers["X-Prime-User-Name"] = quote(user.name, safe=" @.-_")
            if user.email:
                headers["X-Prime-User-Email"] = user.email

        peer = request.remote or ""
        prior = request.headers.get("X-Forwarded-For")
        headers["X-Forwarded-For"] = f"{prior}, {peer}" if prior else peer
        headers.setdefault("X-Forwarded-Proto", "https" if self.secure_cookies else "http")
        if request.host:
            headers.setdefault("X-Forwarded-Host", request.host)
        return headers

    def _upstream_url(self, request: web.Request, scheme: str = "http") -> str:
        host = f"[{self.upstream_host}]" if ":" in self.upstream_host else self.upstream_host
        return f"{scheme}://{host}:{self.upstream_port}{request.raw_path}"

    async def _forward(
        self, request: web.Request, user: Optional[PrimeUser], strip_authorization: bool
    ) -> web.StreamResponse:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await self._forward_websocket(request, user, strip_authorization)

        assert self._session is not None
        headers = self._upstream_headers(request, user, strip_authorization)
        try:
            upstream = await self._session.request(
                request.method,
                self._upstream_url(request),
                headers=headers,
                data=request.content if request.body_exists else None,
                allow_redirects=False,
                skip_auto_headers=("Accept-Encoding", "User-Agent", "Content-Type"),
            )
        except aiohttp.ClientError as e:
            logger.debug("Upstream request failed: %s", e)
            return web.Response(
                status=502, text="Bad gateway: the tunneled service is not answering"
            )

        async with upstream:
            resp = web.StreamResponse(status=upstream.status, reason=upstream.reason)
            for name, value in upstream.headers.items():
                if name.lower() not in _HOP_BY_HOP:
                    resp.headers.add(name, value)
            await resp.prepare(request)
            try:
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
            except (aiohttp.ClientError, ConnectionResetError):
                if not request.transport or request.transport.is_closing():
                    return resp
                raise
            await resp.write_eof()
            return resp

    async def _forward_websocket(
        self, request: web.Request, user: Optional[PrimeUser], strip_authorization: bool
    ) -> web.StreamResponse:
        assert self._session is not None
        headers = {
            k: v
            for k, v in self._upstream_headers(request, user, strip_authorization).items()
            if k.lower() not in _WS_HANDSHAKE and k.lower() != "sec-websocket-protocol"
        }
        protocols = [
            p.strip()
            for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            if p.strip()
        ]
        try:
            upstream = await self._session.ws_connect(
                self._upstream_url(request, "ws"),
                headers=headers,
                protocols=protocols,
                autoping=False,
                max_msg_size=0,
            )
        except (aiohttp.ClientError, aiohttp.WSServerHandshakeError) as e:
            logger.debug("Upstream websocket failed: %s", e)
            return web.Response(status=502, text="Bad gateway: the tunneled service refused")

        downstream = web.WebSocketResponse(
            protocols=[upstream.protocol] if upstream.protocol else (),
            autoping=False,
            max_msg_size=0,
        )
        await downstream.prepare(request)

        async def pump(src, dst) -> None:
            async for msg in src:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await dst.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await dst.send_bytes(msg.data)
                elif msg.type == aiohttp.WSMsgType.PING:
                    await dst.ping(msg.data)
                elif msg.type == aiohttp.WSMsgType.PONG:
                    await dst.pong(msg.data)
                else:
                    break
            await dst.close()

        tasks = [
            asyncio.ensure_future(pump(downstream, upstream)),
            asyncio.ensure_future(pump(upstream, downstream)),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await upstream.close()
            await downstream.close()
        return downstream


def _json_error(status: int, detail: str) -> web.Response:
    return web.json_response({"detail": detail}, status=status)


def _asset(name: str) -> str:
    return (resources.files("prime_tunnel") / "auth_assets" / name).read_text(encoding="utf-8")


# Pages are styled after the Prime Intellect platform (app.primeintellect.ai).
_PAGE_CSS = _asset("page.css")
_LOGIN_JS = _asset("login.js")
_LOGO_SVG = _asset("prime-logo.svg")

_LOCK_ICON = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>'
)
_GLOBE_ICON = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M2 12h20"/>'
    '<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 '
    '15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>'
)
_ARROW_ICON = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M7 17 17 7"/><path d="M8 7h9v9"/></svg>'
)


def _page(status: int, title: str, body: str, script: str = "") -> web.Response:
    script_tag = f"<script>{script}</script>" if script else ""
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{html.escape(title)} · Prime Intellect</title>
<style>{_PAGE_CSS}</style></head>
<body><main class="card"><div class="logo">{_LOGO_SVG}</div>{body}</main>
<footer>Secured by
<a href="https://www.primeintellect.ai" target="_blank" rel="noopener">Prime Intellect</a>
</footer>{script_tag}</body></html>"""
    resp = web.Response(status=status, text=doc, content_type="text/html")
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


def _eyebrow(text: str) -> str:
    return f'<div class="eyebrow mono">{_LOCK_ICON}{html.escape(text)}</div>'


def _error_body(message: str) -> str:
    return f"""{_eyebrow("Protected tunnel")}
<h1>Sign-in unavailable</h1>
<p>{html.escape(message)}</p>
<button class="btn" type="button" onclick="location.reload()">Try again</button>"""


def _login_body(approve_url: str, challenge: str, host: str = "") -> str:
    url = html.escape(approve_url, quote=True)
    host_chip = (
        f'<div class="host mono" title="{html.escape(host, quote=True)}">{_GLOBE_ICON}'
        f"<span>{html.escape(host)}</span></div>"
        if host
        else ""
    )
    return f"""{_eyebrow("Protected tunnel")}
<h1>Sign in to continue</h1>
<p>This tunnel is protected. Sign in with your Prime Intellect account to access it.</p>
{host_chip}
<a class="btn" id="go" href="{url}" target="prime-auth" rel="opener"
   data-poll="{AUTH_PREFIX}/poll">Continue with Prime Intellect {_ARROW_ICON}</a>
<div class="status" id="status" role="status" aria-live="polite"></div>
<div class="divider"></div>
<div class="code-label mono">Verification code</div>
<div class="code mono">{html.escape(challenge)}</div>
<div class="hint">Check that the approval page shows this code.</div>"""


async def start_auth_proxy(
    upstream_port: int,
    owner_api_key: str,
    base_url: str,
    frontend_url: str,
    upstream_host: str = "127.0.0.1",
    team_id: Optional[str] = None,
    allowed_users: Optional[Iterable[str]] = None,
    allow_all: bool = False,
    secure_cookies: bool = True,
) -> AuthProxy:
    """Identify the owner from their API key and start an AuthProxy on a free local port."""
    api = PrimeAPI(base_url)
    try:
        owner = await api.whoami(owner_api_key)
    except httpx.HTTPError as e:
        await api.close()
        raise TunnelError(f"Could not reach Prime to set up tunnel protection: {e}") from e
    if owner is None:
        await api.close()
        raise TunnelAuthError("API key unauthorized. Check PRIME_API_KEY.")
    policy = AccessPolicy(
        owner_user_id=owner.user_id,
        team_id=team_id,
        allowed_users=allowed_users,
        allow_all=allow_all,
    )
    proxy = AuthProxy(
        upstream_port=upstream_port,
        upstream_host=upstream_host,
        policy=policy,
        api=api,
        frontend_url=frontend_url,
        secure_cookies=secure_cookies,
    )
    try:
        await proxy.start()
    except BaseException:
        await proxy.stop()
        raise
    return proxy

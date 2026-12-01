"""Requests to the Hub, and to the storage its signed links point at."""

import contextlib
import logging
import random
import sys
import threading
import time
from typing import IO, Any, Dict, Iterator, List, Optional
from urllib.parse import quote

import httpx

from . import config
from .exceptions import (
    IntegrityError,
    PrimeTasksError,
    StorageError,
    TransportError,
    UnauthorizedError,
    error_from,
)

logger = logging.getLogger(__name__)

TIMEOUT = httpx.Timeout(120.0, connect=15.0)
CHUNK = 64 * 1024

_ATTEMPTS = 4
# The Hub counts requests per minute, so waiting out a refusal can take one.
_RATE_LIMIT_ATTEMPTS = 8
_RETRY_STATUSES = frozenset({429, 502, 503, 504})
# The request never reached the Hub, so sending it again can't do it twice.
_UNSENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_MAX_WAIT = 30.0

# Answered with 503 until someone configures the deployment: not worth a wait.
_NOT_TRANSIENT_CODES = frozenset({"tasks_unavailable"})


def delay(attempt: int, response: Optional[httpx.Response] = None) -> float:
    """Seconds to wait before trying again. `attempt` counts from 0."""
    if response is not None:
        try:
            return max(0.0, min(60.0, float(response.headers["Retry-After"])))
        except (KeyError, ValueError):
            pass
    return min(_MAX_WAIT, 1.0 * 2**attempt) * (0.5 + random.random() / 2)


def segment(value: str) -> str:
    """One path segment. A task's name keeps its slashes: see `task_path`."""
    return quote(value, safe="")


def task_path(owner: str, name: str) -> str:
    return f"{segment(owner)}/{quote(name, safe='/')}"


def user_agent() -> str:
    from . import __version__

    version = ".".join(str(part) for part in sys.version_info[:3])
    return f"prime-tasks/{__version__} python/{version}"


class _Clients:
    """A client for each request running at once, reused by the next one.

    One shared `httpx.Client` is thread-safe, but on Python 3.13 and later its
    connection pool slows down sharply from about 64 threads: 1,000 small downloads
    on 128 threads took 24 s with it, and 3 s this way.
    """

    def __init__(self, **options: Any):
        self._options = options
        self._idle: List[httpx.Client] = []
        self._all: List[httpx.Client] = []
        self._lock = threading.Lock()
        self._closed = False

    @contextlib.contextmanager
    def borrow(self) -> Iterator[httpx.Client]:
        with self._lock:
            if self._closed:
                raise RuntimeError("The client is closed")
            client = self._idle.pop() if self._idle else None
        if client is None:
            client = httpx.Client(**self._options)
            with self._lock:
                self._all.append(client)
        try:
            yield client
        finally:
            with self._lock:
                # The last one used first, so its connection is still open.
                self._idle.append(client)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients, self._all = self._all, []
        for client in clients:
            client.close()


class HubHTTP:
    """Requests from any number of threads."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        agent: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.api_key = config.api_key() if api_key is None else api_key
        self.base_url = config.strip_api_v1(base_url) if base_url else config.base_url()
        options: Dict[str, Any] = {
            "timeout": TIMEOUT,
            "transport": transport,
            # One, because reading the certificates takes a while.
            "verify": httpx.create_ssl_context(),
        }
        headers = {"User-Agent": agent or user_agent()}
        self._storage = _Clients(headers=headers, **options)
        # Not the clients for links: the key must never reach the storage.
        key = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._api = _Clients(headers={**headers, **key}, **options)

    def close(self) -> None:
        self._api.close()
        self._storage.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        content: Optional[bytes] = None,
        content_type: Optional[str] = None,
        repeatable: bool = True,
        timeout: Optional[httpx.Timeout] = None,
    ) -> Dict[str, Any]:
        """The JSON object the Hub answers. `repeatable`: sending the request twice
        does what sending it once does, so a lost answer is worth another try."""
        if not self.api_key:
            raise UnauthorizedError(
                401,
                "unauthenticated",
                "No API key configured: set PRIME_API_KEY, or run `prime login`",
            )
        url = f"{self.base_url}/api/v1/hub{path}"
        headers = {"Content-Type": content_type} if content_type else None
        attempt = 0
        while True:
            response: Optional[httpx.Response] = None
            try:
                with self._api.borrow() as client:
                    response = client.request(
                        method,
                        url,
                        params=params,
                        json=json,
                        content=content,
                        headers=headers,
                        timeout=timeout or TIMEOUT,
                    )
            except httpx.RequestError as exc:
                if attempt + 1 >= _ATTEMPTS or not (repeatable or isinstance(exc, _UNSENT)):
                    raise TransportError(
                        f"No answer from {self.base_url}: {type(exc).__name__} {exc}".rstrip()
                    ) from exc
            else:
                if response.is_success:
                    return self._object(response)
                error = error_from(response)
                limited = response.status_code == 429
                again = limited or (
                    repeatable
                    and response.status_code in _RETRY_STATUSES
                    and error.code not in _NOT_TRANSIENT_CODES
                )
                if not again or attempt + 1 >= (_RATE_LIMIT_ATTEMPTS if limited else _ATTEMPTS):
                    raise error
            wait = delay(attempt, response)
            answer = response.status_code if response is not None else "no answer"
            logger.debug("%s %s: %s, trying again in %.1f s", method, path, answer, wait)
            time.sleep(wait)
            attempt += 1

    @staticmethod
    def _object(response: httpx.Response) -> Dict[str, Any]:
        try:
            value = response.json()
        except ValueError as exc:
            raise TransportError("The Hub's answer isn't JSON") from exc
        if not isinstance(value, dict):
            raise TransportError("The Hub's answer isn't a JSON object")
        return value

    def fetch(self, url: str, output: IO[bytes], *, size: Optional[int] = None) -> None:
        """GET a signed link into `output`, which is rewound for each attempt."""
        for attempt in range(_ATTEMPTS):
            response: Optional[httpx.Response] = None
            problem: PrimeTasksError
            try:
                output.seek(0)
                output.truncate()
                received = 0
                with self._storage.borrow() as client, client.stream("GET", url) as response:
                    if response.status_code == 200:
                        # Raw: the archive is a gzip file, not a gzip-encoded answer.
                        for chunk in response.iter_raw(CHUNK):
                            received += len(chunk)
                            if size is not None and received > size:
                                raise IntegrityError("The download is larger than it should be")
                            output.write(chunk)
                        output.seek(0)
                        return
                problem = StorageError(
                    f"The download was refused: HTTP {response.status_code}", response.status_code
                )
                if response.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise problem
            except httpx.RequestError as exc:
                problem = TransportError(f"The download was interrupted: {type(exc).__name__}")
            if attempt + 1 == _ATTEMPTS:
                raise problem
            time.sleep(delay(attempt, response))

    def put(self, url: str, data: bytes) -> None:
        """PUT bytes to a signed link. The link signs the length, so `data` is sent
        whole, with its `Content-Length`."""
        for attempt in range(_ATTEMPTS):
            response: Optional[httpx.Response] = None
            problem: PrimeTasksError
            try:
                with self._storage.borrow() as client:
                    response = client.put(
                        url, content=data, timeout=httpx.Timeout(600.0, connect=15.0)
                    )
                if response.is_success:
                    return
                problem = StorageError(
                    f"The upload was refused: HTTP {response.status_code}", response.status_code
                )
                if response.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise problem
            except httpx.RequestError as exc:
                problem = TransportError(f"The upload was interrupted: {type(exc).__name__}")
            if attempt + 1 == _ATTEMPTS:
                raise problem
            time.sleep(delay(attempt, response))

"""Tests for pyqwest Connect RPC TLS CA resolution (SSL_CERT_FILE / SSL_CERT_DIR / certifi)."""

from __future__ import annotations

import os
import shutil
import socket
import ssl
import struct
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import certifi
import pytest
from pyqwest import Client as HTTPClient

import prime_sandboxes.sandbox as sandbox_module
from prime_sandboxes._connectrpc import GOOGLE_PROTOBUF_BINARY_CODEC
from prime_sandboxes._proto.command_session import command_session_pb2
from prime_sandboxes.core.client import APIClient
from prime_sandboxes.exceptions import APIError
from prime_sandboxes.sandbox import (
    AsyncSandboxClient,
    SandboxClient,
    _ca_bundle,
    _plaintext_transport,
    _sync_command_transport,
)

_H2_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"


def _mint_ca_and_leaf(directory: Path, name: str) -> tuple[Path, Path, Path]:
    """Mint a 2-tier synthetic CA (CA:TRUE) and 127.0.0.1 leaf (CA:FALSE)."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl CLI not available")
    ca_key = directory / f"{name}-ca.key"
    ca_pem = directory / f"{name}-ca.pem"
    leaf_key = directory / f"{name}-leaf.key"
    leaf_csr = directory / f"{name}-leaf.csr"
    leaf_pem = directory / f"{name}-leaf.pem"
    ext = directory / f"{name}-ext.cnf"
    ext.write_text(
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=IP:127.0.0.1\n"
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_pem),
            "-days",
            "1",
            "-subj",
            f"/CN=Synthetic-{name}-CA",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign,cRLSign",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(leaf_key),
            "-out",
            str(leaf_csr),
            "-subj",
            "/CN=127.0.0.1",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(leaf_csr),
            "-CA",
            str(ca_pem),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(leaf_pem),
            "-days",
            "1",
            "-extfile",
            str(ext),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return ca_pem, leaf_pem, leaf_key


def _connect_start_stream_body(stdout: bytes = b"ok\n", exit_code: int = 0) -> bytes:
    """Build Connect server-stream frames for a single command execution."""
    start_response = getattr(command_session_pb2, "StartResponse")
    event_cls = getattr(command_session_pb2, "CommandSessionEvent")
    messages = [
        start_response(event=event_cls(start=event_cls.StartEvent(pid=101))),
        start_response(event=event_cls(data=event_cls.DataEvent(stdout=stdout))),
        start_response(event=event_cls(end=event_cls.EndEvent(exit_code=exit_code))),
    ]
    out = bytearray()
    for msg in messages:
        payload = GOOGLE_PROTOBUF_BINARY_CODEC.encode(msg)
        out += struct.pack(">BI", 0x00, len(payload)) + payload
    # Connect end-stream envelope (flag 0x02, empty JSON object)
    out += struct.pack(">BI", 0x02, 2) + b"{}"
    return bytes(out)


def _h2_frame(frame_type: int, flags: int, stream_id: int, payload: bytes) -> bytes:
    length = len(payload)
    header = struct.pack(
        ">BBBBBI",
        (length >> 16) & 0xFF,
        (length >> 8) & 0xFF,
        length & 0xFF,
        frame_type,
        flags,
        stream_id & 0x7FFFFFFF,
    )
    return header + payload


def _recv_exact(conn: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = conn.recv(count - len(buf))
        if not chunk:
            raise EOFError("short read")
        buf += chunk
    return bytes(buf)


class _LoopbackConnectTLSServer:
    """Minimal loopback TLS server serving HTTP/2 Connect RPC or HTTP/1.1 200 OK."""

    def __init__(self, leaf_pem: Path, leaf_key: Path, *, alpn: list[str]) -> None:
        self._ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        self._ctx.load_cert_chain(str(leaf_pem), str(leaf_key))
        self._ctx.set_alpn_protocols(alpn)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self.url = f"https://127.0.0.1:{self.port}"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> "_LoopbackConnectTLSServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=2.0)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                raw, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(raw,), daemon=True).start()

    def _handle_conn(self, raw: socket.socket) -> None:
        try:
            raw.settimeout(5.0)
            with self._ctx.wrap_socket(raw, server_side=True) as tls_conn:
                proto = tls_conn.selected_alpn_protocol()
                if proto == "h2":
                    self._serve_h2(tls_conn)
                else:
                    self._serve_h1(tls_conn)
        except OSError:
            pass

    @staticmethod
    def _serve_h1(conn: ssl.SSLSocket) -> None:
        conn.recv(4096)
        body = b"ok"
        conn.sendall(
            b"HTTP/1.1 200 OK\r\n"
            + f"Content-Length: {len(body)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + body
        )

    @staticmethod
    def _serve_h2(conn: ssl.SSLSocket) -> None:
        preface = _recv_exact(conn, len(_H2_PREFACE))
        if preface != _H2_PREFACE:
            return
        # Send empty server SETTINGS.
        conn.sendall(_h2_frame(0x04, 0x00, 0, b""))
        body = _connect_start_stream_body()
        ct = b"application/connect+proto"
        # HPACK: :status 200 (indexed 8 = 0x88) + content-type (literal w/o indexing, name idx 31).
        headers_block = b"\x88\x0f\x10" + bytes([len(ct)]) + ct
        while True:
            hdr = _recv_exact(conn, 9)
            length = (hdr[0] << 16) | (hdr[1] << 8) | hdr[2]
            ftype = hdr[3]
            flags = hdr[4]
            stream_id = struct.unpack(">I", hdr[5:9])[0] & 0x7FFFFFFF
            if length:
                _recv_exact(conn, length)
            if ftype == 0x04 and not (flags & 0x01):
                # ACK client SETTINGS.
                conn.sendall(_h2_frame(0x04, 0x01, 0, b""))
            elif ftype in (0x01, 0x00) and (flags & 0x01) and stream_id > 0:
                conn.sendall(_h2_frame(0x01, 0x04, stream_id, headers_block))
                conn.sendall(_h2_frame(0x00, 0x01, stream_id, body))
                conn.settimeout(0.2)
                try:
                    conn.recv(1024)
                except OSError:
                    pass
                return


def _synthetic_auth_payload(gateway_url: str) -> dict[str, str]:
    return {
        "gateway_url": gateway_url,
        "user_ns": "synthetic-ns",
        "job_id": "synthetic-job",
        "token": "synthetic-unauthenticated-token",
        "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
    }


class _SyntheticSyncAuthCache:
    def __init__(self, gateway_url: str) -> None:
        self._payload = _synthetic_auth_payload(gateway_url)

    def get_or_refresh(self, _sandbox_id: str) -> dict[str, str]:
        return self._payload

    def invalidate(self, _sandbox_id: str) -> None:
        pass


class _SyntheticAsyncAuthCache:
    def __init__(self, gateway_url: str) -> None:
        self._payload = _synthetic_auth_payload(gateway_url)

    async def get_or_refresh(self, _sandbox_id: str) -> dict[str, str]:
        return self._payload

    async def invalidate(self, _sandbox_id: str) -> None:
        pass


def test_ca_bundle_default_uses_certifi(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    assert _ca_bundle() == Path(certifi.where()).read_bytes()


def test_ca_bundle_prefers_ssl_cert_file_over_ssl_cert_dir(monkeypatch, tmp_path):
    file_ca = tmp_path / "file-ca.pem"
    file_ca.write_bytes(b"-----BEGIN CERTIFICATE-----\nFILE\n-----END CERTIFICATE-----\n")
    dir_path = tmp_path / "certs"
    dir_path.mkdir()
    (dir_path / "dir-ca.pem").write_bytes(
        b"-----BEGIN CERTIFICATE-----\nDIR\n-----END CERTIFICATE-----\n"
    )
    monkeypatch.setenv("SSL_CERT_FILE", str(file_ca))
    monkeypatch.setenv("SSL_CERT_DIR", str(dir_path))
    assert _ca_bundle() == file_ca.read_bytes()


def test_ca_bundle_reads_ssl_cert_dir_and_deduplicates_symlinks(monkeypatch, tmp_path):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    pem_a = b"-----BEGIN CERTIFICATE-----\nCERT-A\n-----END CERTIFICATE-----\n"
    pem_b = b"-----BEGIN CERTIFICATE-----\nCERT-B\n-----END CERTIFICATE-----\n"
    (dir_a / "a.pem").write_bytes(pem_a)
    (dir_a / "deadbeef.0").symlink_to(dir_a / "a.pem")
    (dir_a / "README.txt").write_text("not a cert")
    (dir_a / "subdir").mkdir()
    (dir_b / "b.crt").write_bytes(pem_b)

    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join([str(dir_a), str(dir_b)]))
    bundle = _ca_bundle()
    assert bundle.count(b"CERT-A") == 1
    assert bundle.count(b"CERT-B") == 1
    assert b"not a cert" not in bundle


def test_ca_bundle_fails_closed_on_missing_or_empty_env_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    with pytest.raises(FileNotFoundError):
        _ca_bundle()

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "missing-dir"))
    with pytest.raises(FileNotFoundError):
        _ca_bundle()

    empty_file = tmp_path / "empty.pem"
    empty_file.write_bytes(b"")
    monkeypatch.setenv("SSL_CERT_FILE", str(empty_file))
    with pytest.raises(ValueError):
        _sync_command_transport()
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    empty_dir = tmp_path / "empty-dir"
    empty_dir.mkdir()
    (empty_dir / "notes.txt").write_text("no certificates here")
    monkeypatch.setenv("SSL_CERT_DIR", str(empty_dir))
    with pytest.raises(ValueError, match="SSL_CERT_DIR"):
        _ca_bundle()


def test_sync_execute_command_trusts_merged_platform_bundle_via_ssl_cert_file(
    monkeypatch, tmp_path
):
    """Clean dev/platform CA case: SSL_CERT_FILE points to merged certifi + platform CA."""
    ca_pem, leaf_pem, leaf_key = _mint_ca_and_leaf(tmp_path, "platform")
    merged = tmp_path / "platform-bundle.pem"
    merged.write_bytes(Path(certifi.where()).read_bytes() + b"\n" + ca_pem.read_bytes())

    monkeypatch.setenv("SSL_CERT_FILE", str(merged))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    with _LoopbackConnectTLSServer(leaf_pem, leaf_key, alpn=["h2"]) as server:
        client = SandboxClient(APIClient(api_key="synthetic-key"))
        cast(Any, client)._auth_cache = _SyntheticSyncAuthCache(server.url)
        result = client.execute_command("sbx-synthetic", "echo ok", timeout=10)
        assert result.exit_code == 0
        assert result.stdout == "ok\n"


@pytest.mark.asyncio
async def test_async_execute_command_and_plaintext_fallback_trust_ssl_cert_file(
    monkeypatch, tmp_path
):
    """AsyncSandboxClient.execute_command and _plaintext_transport honor SSL_CERT_FILE."""
    ca_pem, leaf_pem, leaf_key = _mint_ca_and_leaf(tmp_path, "platform")
    merged = tmp_path / "platform-bundle.pem"
    merged.write_bytes(Path(certifi.where()).read_bytes() + b"\n" + ca_pem.read_bytes())

    monkeypatch.setenv("SSL_CERT_FILE", str(merged))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    with _LoopbackConnectTLSServer(leaf_pem, leaf_key, alpn=["h2"]) as h2_server:
        client = AsyncSandboxClient(api_key="synthetic-key")
        cast(Any, client)._auth_cache = _SyntheticAsyncAuthCache(h2_server.url)
        try:
            result = await client.execute_command("sbx-synthetic", "echo ok", timeout=10)
            assert result.exit_code == 0
            assert result.stdout == "ok\n"
        finally:
            await client.aclose()

    with _LoopbackConnectTLSServer(leaf_pem, leaf_key, alpn=["http/1.1"]) as h1_server:
        transport = _plaintext_transport()
        try:
            resp = await HTTPClient(transport=transport).get(f"{h1_server.url}/health")
            assert resp.status == 200
        finally:
            await transport.aclose()


def test_explicit_custom_ca_precedence_and_strict_verification(monkeypatch, tmp_path):
    """Explicit SSL_CERT_FILE trusts only that CA and rejects certificates from another CA."""
    ca_a, leaf_a, key_a = _mint_ca_and_leaf(tmp_path, "custom-a")
    _ca_b, leaf_b, key_b = _mint_ca_and_leaf(tmp_path, "custom-b")

    monkeypatch.setenv("SSL_CERT_FILE", str(ca_a))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    with _LoopbackConnectTLSServer(leaf_a, key_a, alpn=["h2"]) as server_a:
        client_a = SandboxClient(APIClient(api_key="synthetic-key"))
        cast(Any, client_a)._auth_cache = _SyntheticSyncAuthCache(server_a.url)
        result = client_a.execute_command("sbx-a", "echo ok", timeout=10)
        assert result.exit_code == 0

    monkeypatch.setattr(sandbox_module, "_EXEC_MAX_REATTACHES", 0)
    with _LoopbackConnectTLSServer(leaf_b, key_b, alpn=["h2"]) as server_b:
        client_b = SandboxClient(APIClient(api_key="synthetic-key"))
        cast(Any, client_b)._auth_cache = _SyntheticSyncAuthCache(server_b.url)
        with pytest.raises(APIError, match="UnknownIssuer|invalid peer certificate"):
            client_b.execute_command("sbx-b", "echo ok", timeout=5)


def test_ssl_cert_dir_trusts_matching_ca_and_rejects_untrusted_ca(monkeypatch, tmp_path):
    ca_a, leaf_a, key_a = _mint_ca_and_leaf(tmp_path, "dir-a")
    _ca_b, leaf_b, key_b = _mint_ca_and_leaf(tmp_path, "dir-b")
    cert_dir = tmp_path / "ca-dir"
    cert_dir.mkdir()
    shutil.copy(ca_a, cert_dir / "custom.pem")
    (cert_dir / "12345678.0").symlink_to(cert_dir / "custom.pem")

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(cert_dir))

    with _LoopbackConnectTLSServer(leaf_a, key_a, alpn=["h2"]) as server_a:
        client_a = SandboxClient(APIClient(api_key="synthetic-key"))
        cast(Any, client_a)._auth_cache = _SyntheticSyncAuthCache(server_a.url)
        assert client_a.execute_command("sbx-dir-a", "echo ok", timeout=10).exit_code == 0

    monkeypatch.setattr(sandbox_module, "_EXEC_MAX_REATTACHES", 0)
    with _LoopbackConnectTLSServer(leaf_b, key_b, alpn=["h2"]) as server_b:
        client_b = SandboxClient(APIClient(api_key="synthetic-key"))
        cast(Any, client_b)._auth_cache = _SyntheticSyncAuthCache(server_b.url)
        with pytest.raises(APIError, match="UnknownIssuer|invalid peer certificate"):
            client_b.execute_command("sbx-dir-b", "echo ok", timeout=5)


def test_ordinary_non_sandbox_default_rejects_untrusted_ca(monkeypatch, tmp_path):
    """Without SSL_CERT_FILE / SSL_CERT_DIR, default certifi trust still rejects private CAs."""
    _ca_pem, leaf_pem, leaf_key = _mint_ca_and_leaf(tmp_path, "untrusted")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    monkeypatch.setattr(sandbox_module, "_EXEC_MAX_REATTACHES", 0)
    with _LoopbackConnectTLSServer(leaf_pem, leaf_key, alpn=["h2"]) as server:
        # Exercise both the transport directly and the SDK caller without any real credentials.
        transport = _sync_command_transport()
        assert transport is not None
        client = SandboxClient(APIClient(api_key="synthetic-key"))
        cast(Any, client)._auth_cache = _SyntheticSyncAuthCache(server.url)
        with pytest.raises(APIError, match="UnknownIssuer|invalid peer certificate"):
            client.execute_command("sbx-default", "echo ok", timeout=5)

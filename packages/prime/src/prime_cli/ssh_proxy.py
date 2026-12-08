"""OpenSSH ProxyCommand transport for VM sandbox SSH sessions."""

import os
import socket
import sys
import threading


def main() -> None:
    if len(sys.argv) != 4:
        sys.stderr.write("prime_cli.ssh_proxy: expected <host> <port> <session_id>\n")
        sys.exit(1)
    host, port_str, session_id = sys.argv[1:]
    try:
        port = int(port_str)
    except ValueError:
        sys.stderr.write(f"prime_cli.ssh_proxy: invalid port {port_str!r}\n")
        sys.exit(1)

    try:
        with socket.create_connection((host, port)) as connection:
            connection.sendall(f"PRIME-SSH-SESSION {session_id}\n".encode())

            def upload() -> None:
                try:
                    while chunk := os.read(sys.stdin.fileno(), 64 * 1024):
                        connection.sendall(chunk)
                    connection.shutdown(socket.SHUT_WR)
                except (BrokenPipeError, OSError):
                    pass

            threading.Thread(target=upload, daemon=True).start()
            while chunk := connection.recv(64 * 1024):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
    except OSError as exc:
        sys.stderr.write(f"prime_cli.ssh_proxy: failed to connect to {host}:{port}: {exc}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()

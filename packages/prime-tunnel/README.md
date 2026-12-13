# Prime Tunnel SDK

Expose local services via secure tunnels on Prime infrastructure.

## Installation

```bash
uv pip install prime-tunnel
```

Or with pip:

```bash
pip install prime-tunnel
```

## Quick Start

```python
from prime_tunnel import Tunnel

# Create and start a tunnel
async with Tunnel(local_port=8765) as tunnel:
    print(f"Tunnel URL: {tunnel.url}")
    # Your local service on port 8765 is now accessible at tunnel.url
```

If a tunnel stops serving while it should stay at the same URL, restart its
client. The registration is kept, so `tunnel.url` does not change:

```python
await tunnel.restart()
```

A tunnel that was deleted, expired, or stayed disconnected for too long cannot
be restarted: `restart()` raises `TunnelGoneError`, and `tunnel.is_gone` turns
true as soon as the tunnel service rejects the client. Stop it and start a new
tunnel, which gets a new URL. `await tunnel.status()` reports the client
process and the service's record of the tunnel:

```python
status = await tunnel.status()
if status.gone:
    await tunnel.stop()
```

### Keeping a tunnel up

`keep_serving()` checks that requests reach your service through the tunnel's
URL, and restarts the client if they stop. Give it a path on your service that
returns 2xx, and run it as a task:

```python
watch = asyncio.create_task(tunnel.keep_serving("/health"))
```

If your service itself is down, nothing is restarted. If the tunnel was deleted
or expired, the task raises `TunnelGoneError`, and you need a new tunnel with a
new URL. Cancel the task to stop watching.

## Protected tunnels

By default a tunnel URL is open to anyone. With `protect=True`, every request
needs a Prime identity. It needs the `protect` extra
(`pip install 'prime-tunnel[protect]'`, already included with the `prime` CLI):

```python
async with Tunnel(local_port=8765, protect=True) as tunnel:
    print(tunnel.url)
```

- **API clients** send a Prime API key, as `X-Prime-Api-Key: <key>` or
  `Authorization: Bearer <key>`. Without one they get `401`. A key whose user
  is not allowed gets `403`.
- **Browsers** are sent to a sign-in page. "Continue with Prime" opens the
  same approval page as `prime login`: if the visitor is already signed in to
  the platform they only approve, otherwise they sign in first. The tunnel tab
  then continues by itself. The session lasts 12 hours, on that tunnel only.
  `/__prime_auth/logout` ends it.

Allowed: the tunnel owner (the API key the tunnel runs with) and, for a team
tunnel, the team's members. Add people with `allowed_users=["id-or-email", ...]`,
or let in every signed-in Prime user with `allow_all_prime_users=True`.

The service behind the tunnel never sees Prime credentials. It gets
`X-Prime-User-Id`, `X-Prime-User-Name` and `X-Prime-User-Email` for the caller
instead (any copies the client sent are removed first).

This works without changes to the tunnel service: a small auth proxy runs in
the same process as the tunnel, and frpc forwards to it instead of to your
port. Paths under `/__prime_auth/` are used by the proxy and never reach your
service. A browser sign-in creates an API key for the visitor, as `prime login`
does. The proxy uses it once to learn who signed in and does not keep it.

```bash
prime tunnel start --port 8765 --protect
prime tunnel start --port 8765 --protect --allow alice@example.com
prime tunnel start --port 8765 --protect --allow-all-users
curl -H "X-Prime-Api-Key: $PRIME_API_KEY" https://<tunnel-url>/
```

## CLI Usage

```bash
# Start a tunnel
prime tunnel start --port 8765

# List active tunnels
prime tunnel list

# Get tunnel status
prime tunnel status <tunnel_id>
```

## Documentation

Full API reference: https://github.com/PrimeIntellect-ai/prime/tree/main/packages/prime-tunnel

## Related Packages

- **`prime`** - Full CLI + SDK with pods, inference, and more (includes this package)

## License

MIT License - see LICENSE file for details

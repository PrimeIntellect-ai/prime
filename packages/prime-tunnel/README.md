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
import asyncio

from prime_tunnel import Tunnel

async def main():
    async with Tunnel(local_port=8765) as tunnel:
        print(f"Tunnel URL: {tunnel.url}")
        await asyncio.Event().wait()  # Keep serving until cancelled

asyncio.run(main())
```

### Choose who can connect

Tunnels are public by default, even when you select a team.
To restrict access, pass one of these options to `Tunnel`.

| Who can connect | Option |
| --- | --- |
| Only the creator's Prime account | `access="owner"` |
| Current members of a team | `access="team", team_id="your-team-id"` |
| Anyone with the tunnel credentials | `http_user="alice"` |

**Prime sign-in** uses each visitor's Prime account. Team access requires
a team ID. If you omit `team_id`, the SDK checks `PRIME_TEAM_ID`, then your
configured team. For owner access on a team tunnel, the creator must
remain a member.

Prime sign-in removes the visitor's `Authorization` header. Apps that
require this header for Bearer tokens or other credentials won't work
with Prime sign-in.

Each tunnel session lasts one hour from sign-in. After it expires, reload
the page to sign in again. **Sign out of tunnel** ends only this browser's
session for that tunnel. Signing out of Prime leaves tunnel sessions active.
On shared devices, sign out of each tunnel, then sign out of Prime.

**HTTP Basic auth** requires the username you choose and a generated
password. Read `tunnel.http_password` after startup. You can't combine
`http_user` and `access`.

### Restarting a tunnel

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

`keep_serving()` requires public or Basic-authenticated access. Its HTTP
probe cannot sign in through a browser.

## CLI Usage

```bash
# Start a public tunnel
prime tunnel start --port 8765

# Restrict access to your Prime account
prime tunnel start --port 8765 --access owner

# Share the URL with members of a team
prime tunnel start --port 8765 --access team --team-id YOUR_TEAM_ID

# Require a username and password
prime tunnel start --port 8765 --basic-auth alice

# List active tunnels
prime tunnel list

# Get tunnel status
prime tunnel status <tunnel_id>
```

`--auth USER` remains an alias for `--basic-auth USER`. Neither spelling
can be combined with `--access`.

## Documentation

Full API reference: https://github.com/PrimeIntellect-ai/prime/tree/main/packages/prime-tunnel

## Related Packages

- **`prime`** - Full CLI + SDK with pods, inference, and more (includes this package)

## License

MIT License - see LICENSE file for details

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

### Restrict browser access with Prime

Tunnels are public by default, even when you select a team. To require
Prime sign-in, choose one of these options in the example above.

| Who can open the URL | Constructor |
| --- | --- |
| Only the creator | `Tunnel(local_port=8765, access="owner")` |
| Current members of a team | `Tunnel(local_port=8765, access="team", team_id="your-team-id")` |

Share the URL directly. Viewers sign in with their own Prime accounts.
If you omit `team_id`, the SDK checks `PRIME_TEAM_ID`, then your configured
team. Team mode fails if neither is set. If an owner-only tunnel belongs
to a team, the creator must remain a member to open it.

Tunnel sessions last one hour. Reload the page to sign back in. On a
shared computer, use **Sign out of tunnel** in the tunnel actions menu
before signing out of Prime. Prime sign-in reserves the `Authorization`
header, so your application won't receive it.

For automated clients, use `http_user="alice"` instead. The SDK exposes
the generated Basic auth password through `tunnel.http_password` after
startup. You cannot combine `http_user` and `access`.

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

# Open a dashboard using your Prime account
prime tunnel start --port 8765 --access owner

# Share the URL with members of a team
prime tunnel start --port 8765 --access team --team-id YOUR_TEAM_ID

# Use Basic auth for a script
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

# Model Factory Node Reboot

This document describes the `prime factory reboot` command, which requests a graceful reboot of one node of a dedicated Model Factory cluster.

## Overview

The reboot is graceful. The CLI only records the request. The cluster's own maintenance flow then:

1. drains the node from Slurm and Kubernetes,
2. reboots it,
3. re-validates it before it takes work again.

The flow respects maintenance windows. It can take up to about 15 minutes for the reboot to start. Nothing is power-cycled or forced.

**Requirements:**
- A cluster that supports node reboot (`reboot_supported` is `true` on its `prime factory status --json` entry)
- Team admin of the team the cluster is dedicated to
- An owner-issued API key with the `factory:write` scope (system-issued keys, such as a hosted run's own key, are refused)
- The exact node name, typed again to confirm

Requests are rate limited to 10 per minute.

**API Contract:** Based on [platform PR #8988](https://github.com/PrimeIntellect-ai/platform/pull/8988)

## Usage

```bash
prime factory reboot <cluster> <node> [options]
```

### Arguments

- `cluster`: Cluster id, or the display name / 1-based index from `prime factory status`
- `node`: Exact node name, as shown by `prime factory nodes`

### Options

- `--confirm <node>`: The node name again, to confirm without the interactive prompt. It must match `node` exactly.
- `--json`: Print the API response as JSON
- `--output, -o`: Output format: table or json

Without `--confirm`, the command asks you to type the node name. There is no `--yes`: a reboot always needs the node name typed or passed.

## Examples

Find the node:

```bash
prime factory nodes --cluster research-h100
```

Request the reboot and confirm at the prompt:

```bash
$ prime factory reboot research-h100 gpu-node-07
Reboot node 'gpu-node-07' on cluster 'research-h100 (cmabc123def456ghi789jkl0)'.
This is a graceful reboot. The cluster first drains the node from Slurm and Kubernetes, then reboots and re-validates it, respecting maintenance windows. It can take up to about 15 minutes for the reboot to start.
Type the node name (gpu-node-07) to confirm: gpu-node-07
Reboot requested for node 'gpu-node-07'.
State: reboot pending (requested 2026-12-02T09:50:00Z)
```

Non-interactive, with JSON output (diagnostics go to stderr):

```bash
$ prime factory reboot research-h100 gpu-node-07 --confirm gpu-node-07 --json
{
  "nodeName": "gpu-node-07",
  "requestedAt": "2026-12-02T09:50:00Z"
}
```

## Error Handling

| Exit code | JSON `error.code` | Meaning |
|---|---|---|
| 0 | — | Reboot requested; it is now pending |
| 1 | `server_error`, `cancelled`, `rate_limited` | Other error, the prompt was cancelled, or more than 10 requests in a minute |
| 2 | `invalid_argument`, `ambiguous_cluster`, `confirmation_mismatch`, `bad_request` | Invalid usage, the confirmation did not match, or the node cannot be rebooted (control-plane nodes) |
| 3 | `not_found` | Cluster or node not found, or you are not a member of the cluster's team |
| 4 | `unauthorized`, `forbidden` | The API key is invalid, system-issued or lacks `factory:write`, or you are not a team admin |
| 5 | `cluster_unreachable` | The cluster, or the cluster lookup by name or index, could not be reached; try again in a few minutes |
| 6 | `already_pending` | A reboot is already pending for this node |
| 7 | `not_supported` | Node reboot is not available on this cluster |

A mismatched `--confirm` or typed name is refused before any request is sent. The server checks the confirmation again.

When the cluster is given by display name or index, the CLI already reads `prime factory status`, so a cluster reporting `reboot_supported: false` is refused before the confirmation prompt. A cluster id skips that lookup; the server then answers 422 and the CLI shows the same error.

Only the API's own short message is shown for a refused request. Server and cluster errors (5xx) always show the fixed "The cluster could not be reached" message, never backend or Kubernetes details.

## Backend API Contract

```
POST /api/v1/model-factory/clusters/{cluster_id}/nodes/{node_name}/reboot
{"confirmNodeName": "<node_name>"}

200 {"nodeName": "<node_name>", "requestedAt": "<ISO 8601 UTC>"}
400 confirmation missing or mismatched, or a control-plane node
401 no or invalid key, a system-issued key, or no factory:write scope
403 a member of the cluster's team without the ADMIN role (or a banned user)
404 unknown cluster or node, or outside the cluster's team
409 a reboot is already pending
422 node reboot is not available on this cluster (reboot_supported is false)
429 rate limited
503 the cluster could not be reached; nothing changed
```

## See Also

- `prime factory nodes`: node states for your clusters
- `prime factory status`: cluster display names and indexes

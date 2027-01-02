"""Slurm deployment roster API client (factory `slurm` subcommand)."""

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from prime_cli.core import APIClient, APIError

# After the standard->url-safe base64 translation below, only these
# characters are ever valid, with 0-2 trailing "=" padding chars (RSA
# and ECDSA blobs routinely end in "=" or "=="; this pattern is passed
# the prefix exactly as it appears in a key line, which may be the
# whole blob). A prefix outside this set — notably a bare "." or
# ".." — is not just a malformed blob match: as a URL path segment it
# is a dot-segment, which RFC 3986 normalization collapses away.
# "ssh-keys/.." resolves to the member's own delete route, so this
# check rejects it before the request is ever built, not after.
_URL_SAFE_BASE64_PREFIX = re.compile(r"^[A-Za-z0-9_-]+={0,2}$")


class FactorySlurmCluster(BaseModel):
    """One Slurm deployment row, per the /slurm-clusters list response.

    ``id`` is the Job id — the addressable cluster id for every route.
    """

    id: str
    prime_cluster_id: str = Field(alias="primeClusterId")
    display_name: str = Field(alias="displayName")
    status: str
    gpu_type: Optional[str] = Field(None, alias="gpuType")
    gpu_count: int = Field(alias="gpuCount")
    created_at: str = Field(alias="createdAt")
    started_at: Optional[str] = Field(None, alias="startedAt")

    model_config = ConfigDict(populate_by_name=True)

    # The raw row is retained so --json can echo the exact server payload.
    _raw: Dict[str, Any] = {}

    def model_post_init(self, __context: Any) -> None:
        # pydantic strips unknown keys; keep the exact raw dict for --json.
        self._raw = self.model_dump(by_alias=True, exclude_none=True)


class FactorySlurmMember(BaseModel):
    """One member roster row (public SSH keys and POSIX uid are deliberately
    exposed by the API for troubleshooting — not credentials)."""

    username: str
    uid: int
    ssh_authorized_keys: List[str] = Field(alias="sshAuthorizedKeys")
    sudo: bool
    status: str
    linked_user_id: Optional[str] = Field(None, alias="linkedUserId")
    linked_user_name: Optional[str] = Field(None, alias="linkedUserName")
    linked_user_email: Optional[str] = Field(None, alias="linkedUserEmail")

    model_config = ConfigDict(populate_by_name=True)


class FactorySlurmConnection(BaseModel):
    """SSH login coordinates for one deployment.

    `connectable` is the server's own verdict: a non-RUNNING
    deployment, or one with no customer-reachable endpoint, reports
    False with null fields. `ssh_command` is the authoritative
    copy-paste command, resolved server-side so it always matches the
    dashboard's connect box. A null `ssh_port` means the default port
    22, NOT a missing value; an admin-set full-command override
    carries no host or port at all. Field names are snake_case because
    the API spells them that way on this route.
    """

    connectable: bool
    ssh_host: Optional[str] = None
    ssh_port: Optional[int] = None
    ssh_command: Optional[str] = None


AUTOSCALE_MIN_NODES = 0
AUTOSCALE_MIN_SCALE_STEP = 1
AUTOSCALE_MAX_SCALE_STEP = 64
AUTOSCALE_MIN_IDLE_MINUTES = 1
AUTOSCALE_MAX_IDLE_MINUTES = 1440
AUTOSCALE_MIN_COOLDOWN_SECONDS = 0
AUTOSCALE_MAX_COOLDOWN_SECONDS = 86400


def validate_autoscaling_bounds(
    *,
    min_nodes: Optional[int] = None,
    max_nodes: Optional[int] = None,
    scale_up_step: Optional[int] = None,
    scale_down_step: Optional[int] = None,
    scale_down_idle_minutes: Optional[int] = None,
    scale_up_cooldown_seconds: Optional[int] = None,
    scale_down_cooldown_seconds: Optional[int] = None,
) -> None:
    """Validate autoscaling bounds against the platform API contract."""
    if min_nodes is not None:
        if isinstance(min_nodes, bool) or min_nodes < AUTOSCALE_MIN_NODES:
            raise ValueError(f"min_nodes must be >= {AUTOSCALE_MIN_NODES} (got {min_nodes}).")
    if max_nodes is not None:
        if isinstance(max_nodes, bool) or max_nodes < AUTOSCALE_MIN_NODES:
            raise ValueError(f"max_nodes must be >= {AUTOSCALE_MIN_NODES} (got {max_nodes}).")
    if min_nodes is not None and max_nodes is not None and max_nodes < min_nodes:
        raise ValueError(
            f"max_nodes ({max_nodes}) must be greater than or equal to min_nodes ({min_nodes})."
        )
    if scale_up_step is not None and (
        isinstance(scale_up_step, bool)
        or not (AUTOSCALE_MIN_SCALE_STEP <= scale_up_step <= AUTOSCALE_MAX_SCALE_STEP)
    ):
        raise ValueError(
            f"scale_up_step must be between {AUTOSCALE_MIN_SCALE_STEP} and "
            f"{AUTOSCALE_MAX_SCALE_STEP} (got {scale_up_step})."
        )
    if scale_down_step is not None and (
        isinstance(scale_down_step, bool)
        or not (AUTOSCALE_MIN_SCALE_STEP <= scale_down_step <= AUTOSCALE_MAX_SCALE_STEP)
    ):
        raise ValueError(
            f"scale_down_step must be between {AUTOSCALE_MIN_SCALE_STEP} and "
            f"{AUTOSCALE_MAX_SCALE_STEP} (got {scale_down_step})."
        )
    if scale_down_idle_minutes is not None and (
        isinstance(scale_down_idle_minutes, bool)
        or not (AUTOSCALE_MIN_IDLE_MINUTES <= scale_down_idle_minutes <= AUTOSCALE_MAX_IDLE_MINUTES)
    ):
        raise ValueError(
            f"scale_down_idle_minutes must be between {AUTOSCALE_MIN_IDLE_MINUTES} and "
            f"{AUTOSCALE_MAX_IDLE_MINUTES} (got {scale_down_idle_minutes})."
        )
    if scale_up_cooldown_seconds is not None and (
        isinstance(scale_up_cooldown_seconds, bool)
        or not (
            AUTOSCALE_MIN_COOLDOWN_SECONDS
            <= scale_up_cooldown_seconds
            <= AUTOSCALE_MAX_COOLDOWN_SECONDS
        )
    ):
        raise ValueError(
            f"scale_up_cooldown_seconds must be between {AUTOSCALE_MIN_COOLDOWN_SECONDS} and "
            f"{AUTOSCALE_MAX_COOLDOWN_SECONDS} (got {scale_up_cooldown_seconds})."
        )
    if scale_down_cooldown_seconds is not None and (
        isinstance(scale_down_cooldown_seconds, bool)
        or not (
            AUTOSCALE_MIN_COOLDOWN_SECONDS
            <= scale_down_cooldown_seconds
            <= AUTOSCALE_MAX_COOLDOWN_SECONDS
        )
    ):
        raise ValueError(
            f"scale_down_cooldown_seconds must be between {AUTOSCALE_MIN_COOLDOWN_SECONDS} and "
            f"{AUTOSCALE_MAX_COOLDOWN_SECONDS} (got {scale_down_cooldown_seconds})."
        )


class FactorySlurmAutoscalingEvent(BaseModel):
    """One autoscaling scaling or config event for a Slurm deployment."""

    id: str
    action: str
    reason: str
    summary: str
    from_nodes: int = Field(alias="fromNodes")
    to_nodes: int = Field(alias="toNodes")
    pending_jobs: int = Field(0, alias="pendingJobs")
    pending_nodes: int = Field(0, alias="pendingNodes")
    idle_nodes: int = Field(0, alias="idleNodes")
    added_node_count: int = Field(0, alias="addedNodeCount")
    removed_node_count: int = Field(0, alias="removedNodeCount")
    created_at: str = Field(alias="createdAt")

    model_config = ConfigDict(populate_by_name=True)


class FactorySlurmAutoscaling(BaseModel):
    """Autoscaling configuration, runtime state, and recent events."""

    enabled: bool
    min_nodes: int = Field(alias="minNodes")
    max_nodes: int = Field(alias="maxNodes")
    scale_up_step: int = Field(alias="scaleUpStep")
    scale_down_step: int = Field(alias="scaleDownStep")
    scale_down_idle_minutes: int = Field(alias="scaleDownIdleMinutes")
    scale_up_cooldown_seconds: int = Field(alias="scaleUpCooldownSeconds")
    scale_down_cooldown_seconds: int = Field(alias="scaleDownCooldownSeconds")
    cluster_capacity_nodes: Optional[int] = Field(None, alias="clusterCapacityNodes")
    current_nodes: int = Field(alias="currentNodes")
    supported: bool
    unsupported_reason: Optional[str] = Field(None, alias="unsupportedReason")
    status: str
    last_evaluated_at: Optional[str] = Field(None, alias="lastEvaluatedAt")
    last_decision: Optional[str] = Field(None, alias="lastDecision")
    last_decision_reason: Optional[str] = Field(None, alias="lastDecisionReason")
    last_decision_summary: Optional[str] = Field(None, alias="lastDecisionSummary")
    last_pending_jobs: Optional[int] = Field(None, alias="lastPendingJobs")
    last_pending_nodes: Optional[int] = Field(None, alias="lastPendingNodes")
    last_unfit_jobs: Optional[int] = Field(None, alias="lastUnfitJobs")
    last_idle_nodes: Optional[int] = Field(None, alias="lastIdleNodes")
    last_target_nodes: Optional[int] = Field(None, alias="lastTargetNodes")
    last_scale_up_at: Optional[str] = Field(None, alias="lastScaleUpAt")
    last_scale_down_at: Optional[str] = Field(None, alias="lastScaleDownAt")
    events: List[FactorySlurmAutoscalingEvent] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True)


class FactorySlurmClient:
    """Client for the team-scoped /slurm-clusters roster surface."""

    def __init__(self, client: APIClient) -> None:
        self.client = client

    def _get_json(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """GET one endpoint; normalize malformed success bodies to APIError."""
        try:
            return self.client.get(endpoint, params=params)
        except ValueError as exc:
            raise APIError("Slurm cluster API returned a malformed response body.") from exc

    def list_clusters(self, team_id: str) -> Dict[str, Any]:
        """The team's Slurm deployments (raw envelope for exact --json)."""
        return self._get_json(f"/slurm-clusters/{team_id}")

    def list_members(self, team_id: str, cluster_id: str) -> Dict[str, Any]:
        return self._get_json(f"/slurm-clusters/{team_id}/{cluster_id}/members")

    def get_connection(self, team_id: str, cluster_id: str) -> Dict[str, Any]:
        """SSH login coordinates for one deployment.

        Note the route shape: the team is a query parameter here, not a
        path segment as in every other route on this surface. The server
        replies in snake_case (`ssh_host`/`ssh_port`), unlike the
        camelCase roster payloads — echoed verbatim so --json stays an
        exact copy of the response.
        """
        return self._get_json(
            f"/slurm-clusters/{cluster_id}/connection", params={"team_id": team_id}
        )

    def add_member(
        self,
        team_id: str,
        cluster_id: str,
        username: str,
        ssh_authorized_keys: List[str],
        linked_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"username": username, "sshAuthorizedKeys": ssh_authorized_keys}
        if linked_user_id:
            body["linkedUserId"] = linked_user_id
        try:
            return self.client.post(f"/slurm-clusters/{team_id}/{cluster_id}/members", json=body)
        except ValueError as exc:
            # An HTTP 2xx with a non-JSON body: the same coarse
            # malformed-response normalization the GETs apply.
            raise APIError("Slurm cluster API returned a malformed response body.") from exc

    def remove_member(self, team_id: str, cluster_id: str, username: str) -> None:
        self.client.delete(f"/slurm-clusters/{team_id}/{cluster_id}/members/{username}")

    def add_ssh_key(
        self, team_id: str, cluster_id: str, username: str, ssh_authorized_key: str
    ) -> Dict[str, Any]:
        """Add one SSH key to an already-existing member, without touching
        their other keys or their `sudo` flag.

        Platform API: POST /slurm-clusters/{team_id}/{job_id}/members/{username}/ssh-keys
        Contract: github.com/PrimeIntellect-ai/platform PR #10358

        Raises:
            APIError: 404 cluster/member not found; 400 malformed or
                      multi-line key; 403 not a team admin.
        """
        body = {"sshAuthorizedKey": ssh_authorized_key}
        try:
            return self.client.post(
                f"/slurm-clusters/{team_id}/{cluster_id}/members/{username}/ssh-keys", json=body
            )
        except ValueError as exc:
            raise APIError("Slurm cluster API returned a malformed response body.") from exc

    def remove_ssh_key(self, team_id: str, cluster_id: str, username: str, key_prefix: str) -> None:
        """Remove one SSH key from a member by a prefix of its base64 blob
        (the second field of the `ssh-ed25519 AAAA...` line, exactly as
        `members` displays it — at least 8 characters to disambiguate).

        Platform API:
        DELETE /slurm-clusters/{team_id}/{job_id}/members/{username}/ssh-keys/{key_prefix}
        Contract: github.com/PrimeIntellect-ai/platform PR #10358

        The server's path segment is the RFC 4648 §5 URL-safe alphabet
        (`-`/`_` instead of standard base64's `+`/`/`); SSH key blobs are
        plain standard base64, so this translates before building the URL —
        callers pass the prefix exactly as it appears in a key line.

        Raises:
            APIError: 404 member or no match; 400 prefix too short (<8
                      chars), ambiguous (matches >1 key), or would remove
                      the member's last key; 403 not a team admin.
        """
        url_safe_prefix = key_prefix.strip().replace("+", "-").replace("/", "_")
        if not _URL_SAFE_BASE64_PREFIX.match(url_safe_prefix):
            raise APIError(
                f"'{key_prefix}' is not a valid SSH key prefix — a base64 key blob only "
                "contains letters, digits, '+', and '/' (or their URL-safe '-'/'_' forms)."
            )
        self.client.delete(
            f"/slurm-clusters/{team_id}/{cluster_id}/members/{username}/ssh-keys/{url_safe_prefix}"
        )

    def resize_cluster(
        self, team_id: str, cluster_id: str, num_nodes: int, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """Resize a Slurm cluster to the specified node count.

        Platform API: POST /api/v1/slurm-clusters/{team_id}/{job_id}/resize
        Contract: github.com/PrimeIntellect-ai/platform PR #6917

        Args:
            team_id: The team ID that owns the cluster
            cluster_id: The cluster/job identifier (id field from list_clusters)
            num_nodes: The desired total node count (absolute target, not delta)
                       Must be >= 1 and <= 512
            timeout: Optional request timeout in seconds

        Returns:
            API response dict with:
            - numNodes: int (new total node count)
            - added: list[str] (names of nodes added)
            - removed: list[str] (names of nodes removed)

        Raises:
            APIError: If the resize request fails
            - 400: invalid numNodes or insufficient resources
            - 403: API key lacks the factory:write scope, not team admin,
                   or self-service disabled
            - 404: cluster not found or wrong team
            - 409: not running / concurrent operation / insufficient idle nodes
            - 502: labels changed but verification failed
            - 503: Slurm state unavailable (retryable)
        """
        endpoint = f"/slurm-clusters/{team_id}/{cluster_id}/resize"
        try:
            return self.client.post(endpoint, json={"numNodes": num_nodes}, timeout=timeout)
        except ValueError as exc:
            raise APIError("Slurm cluster resize API returned a malformed response body.") from exc

    def get_autoscaling(self, team_id: str, cluster_id: str) -> Dict[str, Any]:
        """Read autoscaling configuration, runtime state, and recent events.

        Platform API: GET /api/v1/slurm-clusters/{team_id}/{job_id}/autoscaling
        Contract: github.com/PrimeIntellect-ai/platform PR #9843
        """
        return self._get_json(f"/slurm-clusters/{team_id}/{cluster_id}/autoscaling")

    def update_autoscaling(
        self,
        team_id: str,
        cluster_id: str,
        enabled: bool,
        min_nodes: int,
        max_nodes: int,
        scale_up_step: Optional[int] = None,
        scale_down_step: Optional[int] = None,
        scale_down_idle_minutes: Optional[int] = None,
        scale_up_cooldown_seconds: Optional[int] = None,
        scale_down_cooldown_seconds: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Update autoscaling settings for a Slurm cluster.

        Platform API: PUT /api/v1/slurm-clusters/{team_id}/{job_id}/autoscaling
        Contract: github.com/PrimeIntellect-ai/platform PR #9843
        """
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean.")
        validate_autoscaling_bounds(
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            scale_up_step=scale_up_step,
            scale_down_step=scale_down_step,
            scale_down_idle_minutes=scale_down_idle_minutes,
            scale_up_cooldown_seconds=scale_up_cooldown_seconds,
            scale_down_cooldown_seconds=scale_down_cooldown_seconds,
        )

        body: Dict[str, Any] = {
            "enabled": enabled,
            "minNodes": min_nodes,
            "maxNodes": max_nodes,
        }
        if scale_up_step is not None:
            body["scaleUpStep"] = scale_up_step
        if scale_down_step is not None:
            body["scaleDownStep"] = scale_down_step
        if scale_down_idle_minutes is not None:
            body["scaleDownIdleMinutes"] = scale_down_idle_minutes
        if scale_up_cooldown_seconds is not None:
            body["scaleUpCooldownSeconds"] = scale_up_cooldown_seconds
        if scale_down_cooldown_seconds is not None:
            body["scaleDownCooldownSeconds"] = scale_down_cooldown_seconds

        endpoint = f"/slurm-clusters/{team_id}/{cluster_id}/autoscaling"
        try:
            if timeout is not None:
                return self.client.request("PUT", endpoint, json=body, timeout=timeout)
            return self.client.request("PUT", endpoint, json=body)
        except ValueError as exc:
            raise APIError(
                "Slurm cluster autoscaling API returned a malformed response body."
            ) from exc


__all__ = [
    "AUTOSCALE_MAX_COOLDOWN_SECONDS",
    "AUTOSCALE_MAX_IDLE_MINUTES",
    "AUTOSCALE_MAX_SCALE_STEP",
    "AUTOSCALE_MIN_COOLDOWN_SECONDS",
    "AUTOSCALE_MIN_IDLE_MINUTES",
    "AUTOSCALE_MIN_NODES",
    "AUTOSCALE_MIN_SCALE_STEP",
    "FactorySlurmAutoscaling",
    "FactorySlurmAutoscalingEvent",
    "FactorySlurmClient",
    "FactorySlurmCluster",
    "FactorySlurmConnection",
    "FactorySlurmMember",
    "validate_autoscaling_bounds",
]

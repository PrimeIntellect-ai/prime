"""Kubernetes reservation API client (factory `k8s` subcommand).

Team self-service reservations on dedicated clusters, under
`/factory/k8s-pools`: reserve nodes into a named pool, scale it, grant team
members access, release it. Writes need team admin of the cluster's team and
the cluster's self-service flag; the platform checks both.
"""

from typing import Any, Dict, List

from prime_cli.core import APIClient, APIError

# Reserve and scale check the requested nodes against the cluster and apply
# under the backend's node locks; on a large cluster that outlasts the default
# timeout while the backend still finishes. Same budget as the dashboard's.
WRITE_TIMEOUT_S = 180.0


class FactoryK8sClient:
    def __init__(self, client: APIClient) -> None:
        self.client = client

    def _call(self, method: str, endpoint: str, **kwargs: Any) -> Any:
        """One request; an HTTP 2xx with a non-JSON body is an APIError."""
        try:
            return getattr(self.client, method)(endpoint, **kwargs)
        except ValueError as exc:
            raise APIError(
                "Kubernetes reservation API returned a malformed response body."
            ) from exc

    def list_reservations(self, team_id: str) -> List[Dict[str, Any]]:
        """The team's reservations: {pool, nodeNames, grants[], ownGrant, statusAgeMs}."""
        rows = self._call("get", "/factory/k8s-pools", params={"teamId": team_id}, allow_list=True)
        if not isinstance(rows, list):
            raise APIError("Kubernetes reservation API returned a malformed response body.")
        return rows

    def candidate_nodes(self, prime_cluster_id: str) -> Dict[str, Any]:
        """Every node of the cluster with whether a reservation could take it,
        plus the cluster's selfServiceEnabled / supportsNodePools /
        supportsDevPrimeFactoryOperator flags. Team admins only."""
        return self._call(
            "get",
            "/factory/k8s-pools/candidate-nodes",
            params={"primeClusterId": prime_cluster_id},
        )

    def tailscale_credentials(self, team_id: str) -> List[Dict[str, Any]]:
        """The team's saved Tailscale credentials as {id, name, createdAt}.
        Team admins only, and the key needs clusters:write."""
        rows = self._call(
            "get", "/factory/tailscale-credentials", params={"teamId": team_id}, allow_list=True
        )
        if not isinstance(rows, list):
            raise APIError("Kubernetes reservation API returned a malformed response body.")
        return rows

    def reserve(
        self,
        *,
        prime_cluster_id: str,
        pool_name: str,
        node_names: List[str],
        member_user_ids: List[str],
        tailscale_credential_id: str,
        dev_prime_factory_operator: bool = False,
    ) -> Dict[str, Any]:
        """Create the pool and grant each member: {pool, memberOutcomes[]}.

        Re-sending the same pool name resumes a reservation that failed
        partway, adding only the members without a live grant.
        """
        body: Dict[str, Any] = {
            "primeClusterId": prime_cluster_id,
            "poolName": pool_name,
            "nodeNames": node_names,
            "memberUserIds": member_user_ids,
            "tailscaleCredentialId": tailscale_credential_id,
        }
        if dev_prime_factory_operator:
            body["devPrimeFactoryOperator"] = True
        return self._call("post", "/factory/k8s-pools", json=body, timeout=WRITE_TIMEOUT_S)

    def scale(self, pool_id: str, node_names: List[str], expected_version: int) -> Dict[str, Any]:
        """Replace the pool's node set. A stale `expected_version` is a 409."""
        return self._call(
            "patch",
            f"/factory/k8s-pools/{pool_id}",
            json={"nodeNames": node_names, "expectedMembershipVersion": expected_version},
            timeout=WRITE_TIMEOUT_S,
        )

    def release(self, pool_id: str) -> Dict[str, Any]:
        """Accepted, not done: the pool is released once the cluster has torn it down."""
        return self._call("delete", f"/factory/k8s-pools/{pool_id}")

    def add_members(self, pool_id: str, user_ids: List[str]) -> Dict[str, Any]:
        return self._call(
            "post", f"/factory/k8s-pools/{pool_id}/members", json={"userIds": user_ids}
        )

    def remove_member(self, pool_id: str, grant_id: str) -> Dict[str, Any]:
        return self._call("delete", f"/factory/k8s-pools/{pool_id}/members/{grant_id}")

    def login_access(self) -> List[Dict[str, Any]]:
        """The caller's own reservations they can log in to (`/clusters`)."""
        data = self._call("get", "/clusters")
        return (data or {}).get("clusters") or []


__all__ = ["FactoryK8sClient", "WRITE_TIMEOUT_S"]

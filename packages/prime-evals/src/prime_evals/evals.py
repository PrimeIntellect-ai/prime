import asyncio
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .core import APIError, AsyncAPIClient
from .exceptions import EvalsAPIError, InvalidEvaluationError


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429
    return isinstance(exc, httpx.RequestError)


def _build_user_agent() -> str:
    from prime_evals import __version__

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return f"prime-evals/{__version__} python/{python_version}"


def _samples_upload_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": _build_user_agent(),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class EvalsClient:
    """
    Client for the Prime Evals API
    """

    def __init__(self, api_client: Any) -> None:
        """Initialize with an API client.

        Args:
            api_client: Any API client with get/post/request methods and a config attribute.
                       Can be prime_cli.core.APIClient or prime_evals.core.APIClient.
        """
        self.client = api_client

    def _lookup_environment_id(self, env_id: str) -> str:
        """
        Lookup an environment by ID to verify it exists.

        Raises:
            EvalsAPIError: If the environment does not exist (404)
        """
        try:
            lookup_data: Dict[str, Any] = {"id": env_id}
            response = self.client.post("/environmentshub/lookup", json=lookup_data)
            return response["data"]["id"]
        except APIError as e:
            raise EvalsAPIError(
                f"Environment with ID '{env_id}' does not exist in the hub. "
                f"Please verify the environment ID is correct."
            ) from e

    def _lookup_environment_by_slug(self, owner_slug: str, name: str) -> str:
        """
        Lookup an environment by owner slug and name (lookup only, does not create).

        Raises:
            EvalsAPIError: If the environment does not exist (404)
        """
        try:
            response = self.client.get(f"/environmentshub/{owner_slug}/{name}/@latest")
            details = response.get("data", response)
            return details["id"]
        except APIError as e:
            raise EvalsAPIError(
                f"Environment '{owner_slug}/{name}' does not exist in the hub. "
                f"Please ensure the environment exists and you have access to it."
            ) from e

    def _resolve_environment_id(self, env_name: str) -> str:
        """
        Resolve environment ID by name (get-or-create behavior).
        Only used when no owner slug is provided.

        Raises:
            EvalsAPIError: If the environment does not exist (404)
        """
        try:
            resolve_data: Dict[str, Any] = {"name": env_name}

            if self.client.config.team_id:
                resolve_data["team_id"] = self.client.config.team_id

            response = self.client.post("/environmentshub/resolve", json=resolve_data)
            return response["data"]["id"]

        except APIError as e:
            raise EvalsAPIError(
                f"Environment '{env_name}' does not exist in the hub. "
                f"Please push the environment first with: prime env push"
            ) from e

    def _resolve_environments(
        self, environments: List[Union[str, Dict[str, str]]]
    ) -> List[Dict[str, str]]:
        """
        Resolve a list of environments from various identifier formats to database IDs.
        """
        resolved_environments = []
        for env in environments:
            # Handle string inputs (convert to dict format)
            if isinstance(env, str):
                env = {"slug": env} if "/" in env else {"name": env}

            resolved_env = env.copy() if isinstance(env, dict) else {}

            # Handle different identifier types explicitly
            # Check for explicit "slug" or "name" keys first
            try:
                if "slug" in resolved_env:
                    # Owner/name format, lookup (does not create)
                    slug = resolved_env.pop("slug")
                    if "/" not in slug:
                        # Invalid slug format - skip this environment
                        continue
                    owner_slug, name = slug.split("/", 1)
                    resolved_env["id"] = self._lookup_environment_by_slug(owner_slug, name)
                elif "name" in resolved_env:
                    # Just a name, resolve to database ID (get-or-create)
                    resolved_env["id"] = self._resolve_environment_id(resolved_env.pop("name"))
                elif "id" in resolved_env:
                    # "id" key exists - validate it exists in the hub via lookup
                    resolved_env["id"] = self._lookup_environment_id(resolved_env["id"])
                else:
                    # Skip environments without valid identifiers
                    continue
                resolved_environments.append(resolved_env)
            except EvalsAPIError:
                # Skip environments that don't exist in the hub
                # Continue processing remaining environments
                continue
        return resolved_environments

    def create_evaluation(
        self,
        name: str,
        environments: Optional[List[Dict[str, str]]] = None,
        suite_id: Optional[str] = None,
        run_id: Optional[str] = None,
        model_name: Optional[str] = None,
        dataset: Optional[str] = None,
        framework: Optional[str] = None,
        task_type: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        is_public: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Create a new evaluation

        Either run_id or environments must be provided.
        Environments should be a list of dicts with 'id' and optional 'version_id'.

        Example: [{"id": "simpleqa", "version_id": "v1"}]

        Raises:
            InvalidEvaluationError: If neither run_id nor environments is provided
        """
        if not run_id and not environments:
            raise InvalidEvaluationError(
                "Either 'run_id' or 'environments' must be provided. "
                "For environment evals, provide environments=[{'id': 'env-id', 'version_id': 'v1'}]"
            )

        resolved_environments = None
        if environments:
            resolved_environments = self._resolve_environments(environments)

            # Validate that we have at least one resolved environment if run_id is not provided
            # This check happens AFTER resolution to catch cases where all environments were invalid
            if not resolved_environments and not run_id:
                raise InvalidEvaluationError(
                    "All provided environments lack valid identifiers (slug, name, or id). "
                    "Either provide valid environment identifiers or provide a 'run_id'. "
                )

        payload = {
            "name": name,
            "environments": resolved_environments,
            "suite_id": suite_id,
            "run_id": run_id,
            "model_name": model_name,
            "dataset": dataset,
            "framework": framework,
            "task_type": task_type,
            "description": description,
            "tags": tags or [],
            "metadata": metadata,
            "metrics": metrics,
        }
        # Include team_id from config if set (for team-owned evaluations)
        if self.client.config.team_id:
            payload["team_id"] = self.client.config.team_id
        # Only include is_public if it's explicitly set (not None)
        if is_public is not None:
            payload["is_public"] = is_public
        payload = {k: v for k, v in payload.items() if v is not None or k in ["tags"]}

        response = self.client.request("POST", "/evaluations/", json=payload)
        return response

    def push_samples(
        self,
        evaluation_id: str,
        samples: List[Dict[str, Any]],
        max_payload_bytes: int = 25 * 1024 * 1024,
        max_workers: int = 4,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Any]:
        """Push evaluation samples in adaptive batches with concurrent uploads."""
        if not samples:
            return {"samples_pushed": 0, "samples_skipped": 0}
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")

        batches, skipped_count = self._build_batches(samples, max_payload_bytes)
        if skipped_count and progress_callback is not None:
            progress_callback(skipped_count)

        total_samples_pushed = 0
        errors = []
        headers = _samples_upload_headers(self.client.api_key)

        with httpx.Client(headers=headers, timeout=300.0) as http_client:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self._upload_batch, http_client, evaluation_id, b): i
                    for i, b in enumerate(batches)
                }
                for future in as_completed(futures):
                    try:
                        uploaded_count = future.result()
                        total_samples_pushed += uploaded_count
                        if progress_callback is not None:
                            progress_callback(uploaded_count)
                    except Exception as e:
                        errors.append(f"Batch {futures[future] + 1}: {e}")

        if errors:
            raise EvalsAPIError(f"Failed to push samples: {'; '.join(errors)}")

        return {"samples_pushed": total_samples_pushed, "samples_skipped": skipped_count}

    def _upload_batch(
        self,
        http_client: httpx.Client,
        evaluation_id: str,
        batch: List[Dict[str, Any]],
    ) -> int:
        """Upload a single batch of samples with retry on rate limit."""
        url = f"{self.client.base_url}/api/v1/evaluations/{evaluation_id}/samples"

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=1, min=1, max=16),
            reraise=True,
        )
        def do_upload() -> int:
            response = http_client.post(url, json={"samples": batch})
            response.raise_for_status()
            return len(batch)

        try:
            return do_upload()
        except httpx.HTTPStatusError as e:
            raise EvalsAPIError(f"HTTP {e.response.status_code}: {e.response.text}") from e
        except httpx.RequestError as e:
            raise EvalsAPIError(f"Request failed: {e}") from e

    def _build_batches(
        self, samples: List[Dict[str, Any]], max_payload_bytes: int
    ) -> Tuple[List[List[Dict[str, Any]]], int]:
        """Build batches that fit within payload size limit."""
        batches: List[List[Dict[str, Any]]] = []
        current_batch: List[Dict[str, Any]] = []
        current_bytes = 20
        skipped_count = 0

        for idx, sample in enumerate(samples):
            sample_size = len(json.dumps(sample)) + 1

            if sample_size + 20 > max_payload_bytes:
                warnings.warn(
                    f"Sample {idx} exceeds maximum payload size "
                    f"({sample_size} bytes > {max_payload_bytes - 20} bytes limit), skipping",
                    stacklevel=3,
                )
                skipped_count += 1
                continue

            if current_bytes + sample_size > max_payload_bytes and current_batch:
                batches.append(current_batch)
                current_batch = []
                current_bytes = 20

            current_batch.append(sample)
            current_bytes += sample_size

        if current_batch:
            batches.append(current_batch)

        return batches, skipped_count

    def finalize_evaluation(
        self, evaluation_id: str, metrics: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Finalize an evaluation with final metrics"""
        payload = {"metrics": metrics} if metrics else {}
        response = self.client.request(
            "POST", f"/evaluations/{evaluation_id}/finalize", json=payload
        )
        return response

    def list_evaluations(
        self,
        env_name: Optional[str] = None,
        suite_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
        *,
        team_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List evaluations with optional filters"""
        params: Dict[str, Any] = {"skip": skip, "limit": limit}
        if env_name:
            params["environment_name"] = env_name
        if suite_id:
            params["suite_id"] = suite_id
        if team_id:
            params["team_id"] = team_id

        response = self.client.request("GET", "/evaluations/", params=params)
        return response

    def get_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        """Get evaluation details by ID"""
        response = self.client.request("GET", f"/evaluations/{evaluation_id}")
        return response

    def update_evaluation(
        self,
        evaluation_id: str,
        name: Optional[str] = None,
        model_name: Optional[str] = None,
        dataset: Optional[str] = None,
        framework: Optional[str] = None,
        task_type: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "name": name,
            "model_name": model_name,
            "dataset": dataset,
            "framework": framework,
            "task_type": task_type,
            "description": description,
            "tags": tags if tags is not None else [],
            "metadata": metadata,
            "metrics": metrics,
        }
        payload = {k: v for k, v in payload.items() if v is not None or k in ["tags"]}

        response = self.client.request("PUT", f"/evaluations/{evaluation_id}", json=payload)
        return response

    def get_samples(self, evaluation_id: str, page: int = 1, limit: int = 100) -> Dict[str, Any]:
        """Get samples for an evaluation"""
        params: Dict[str, Any] = {"page": page, "limit": limit}
        response = self.client.request(
            "GET", f"/evaluations/{evaluation_id}/samples", params=params
        )
        return response

    def create_hosted_evaluation(
        self,
        environment_ids: List[str],
        inference_model: str,
        eval_config: Dict[str, Any],
        *,
        name: Optional[str] = None,
        team_id: Optional[str] = None,
        taskset: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start a hosted evaluation on the platform.

        environment_ids must be resolved environment IDs; this method performs
        no environment resolution. To evaluate a stored taskset instead, pass an
        empty list and ``taskset``, as ``owner/name`` or ``owner/name@RELEASE``.

        Single non-idempotent POST: no retry is attempted on transport/server
        failure, so an ambiguous failure never creates duplicate evaluations.

        eval_config is passed through verbatim, so inference credentials
        (api_base_url, api_key_var, custom_secrets, headers) stay caller-owned.

        Returns the raw API response, containing ``evaluation_id`` and/or
        ``evaluation_ids`` for multi-environment runs.
        """
        payload: Dict[str, Any] = {
            "environment_ids": environment_ids,
            "inference_model": inference_model,
            "eval_config": eval_config,
        }
        if name is not None:
            payload["name"] = name
        if team_id is None:
            team_id = self.client.config.team_id
        if team_id:
            payload["team_id"] = team_id
        if taskset is not None:
            payload["taskset"] = taskset

        return self.client.request("POST", "/hosted-evaluations", json=payload)

    def cancel_hosted_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        """Cancel a running hosted evaluation. Returns the raw API response."""
        return self.client.request("PATCH", f"/hosted-evaluations/{evaluation_id}/cancel")


class AsyncEvalsClient:
    """Async client for Prime Evals API"""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.client = AsyncAPIClient(api_key=api_key, user_agent=_build_user_agent())

    async def _lookup_environment_id(self, env_id: str) -> str:
        """
        Lookup an environment by ID to verify it exists.

        Raises:
            EvalsAPIError: If the environment does not exist (404)
        """
        try:
            lookup_data: Dict[str, Any] = {"id": env_id}
            response = await self.client.post("/environmentshub/lookup", json=lookup_data)
            return response["data"]["id"]
        except APIError as e:
            raise EvalsAPIError(
                f"Environment with ID '{env_id}' does not exist in the hub. "
                f"Please verify the environment ID is correct."
            ) from e

    async def _lookup_environment_by_slug(self, owner_slug: str, name: str) -> str:
        """
        Lookup an environment by owner slug and name (lookup only, does not create).

        Raises:
            EvalsAPIError: If the environment does not exist (404)
        """
        try:
            response = await self.client.get(f"/environmentshub/{owner_slug}/{name}/@latest")
            details = response.get("data", response)
            return details["id"]
        except APIError as e:
            raise EvalsAPIError(
                f"Environment '{owner_slug}/{name}' does not exist in the hub. "
                f"Please ensure the environment exists and you have access to it."
            ) from e

    async def _resolve_environment_id(self, env_name: str) -> str:
        """
        Resolve environment ID by name (get-or-create behavior).
        Only used when no owner slug is provided.

        Raises:
            EvalsAPIError: If the environment does not exist (404)
        """
        try:
            resolve_data: Dict[str, Any] = {"name": env_name}

            if self.client.config.team_id:
                resolve_data["team_id"] = self.client.config.team_id

            response = await self.client.post("/environmentshub/resolve", json=resolve_data)
            return response["data"]["id"]

        except APIError as e:
            raise EvalsAPIError(
                f"Environment '{env_name}' does not exist in the hub. "
                f"Please push the environment first with: prime env push"
            ) from e

    async def _resolve_environments(
        self, environments: List[Union[str, Dict[str, str]]]
    ) -> List[Dict[str, str]]:
        """
        Resolve a list of environments from various identifier formats to database IDs.
        """

        async def resolve_env(env: Union[str, Dict[str, str]]) -> Optional[Dict[str, str]]:
            # Handle string inputs (convert to dict format)
            if isinstance(env, str):
                env = {"slug": env} if "/" in env else {"name": env}

            resolved_env = env.copy() if isinstance(env, dict) else {}
            # Handle different identifier types explicitly
            # Check for explicit "slug" or "name" keys first
            try:
                if "slug" in resolved_env:
                    # Owner/name format, lookup (does not create)
                    slug = resolved_env.pop("slug")
                    if "/" not in slug:
                        # Invalid slug format - skip this environment
                        return None
                    owner_slug, name = slug.split("/", 1)
                    resolved_env["id"] = await self._lookup_environment_by_slug(owner_slug, name)
                elif "name" in resolved_env:
                    # Just a name, resolve to database ID (get-or-create)
                    resolved_env["id"] = await self._resolve_environment_id(
                        resolved_env.pop("name")
                    )
                elif "id" in resolved_env:
                    # "id" key exists - validate it exists in the hub via lookup
                    resolved_env["id"] = await self._lookup_environment_id(resolved_env["id"])
                else:
                    # Skip environments without valid identifiers
                    return None
                return resolved_env
            except EvalsAPIError:
                # Skip environments that don't exist in the hub
                # Return None to filter them out
                return None

        resolved_environments_list = await asyncio.gather(
            *[resolve_env(env) for env in environments]
        )
        # Filter out None values (environments without valid identifiers or resolution failures)
        return [env for env in resolved_environments_list if env is not None]

    async def create_evaluation(
        self,
        name: str,
        environments: Optional[List[Dict[str, str]]] = None,
        suite_id: Optional[str] = None,
        run_id: Optional[str] = None,
        model_name: Optional[str] = None,
        dataset: Optional[str] = None,
        framework: Optional[str] = None,
        task_type: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        is_public: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Create a new evaluation

        Either run_id or environments must be provided.
        Environments should be a list of dicts with 'id' and optional 'version_id'.

        Example: [{"id": "simpleqa", "version_id": "v1"}]

        Raises:
            InvalidEvaluationError: If neither run_id nor environments is provided
        """
        if not run_id and not environments:
            raise InvalidEvaluationError(
                "Either 'run_id' or 'environments' must be provided. "
                "For environment evals, provide environments=[{'id': 'env-id', 'version_id': 'v1'}]"
            )

        resolved_environments = None
        if environments:
            resolved_environments = await self._resolve_environments(environments)

            # Validate that we have at least one resolved environment if run_id is not provided
            # This check happens AFTER resolution to catch cases where all environments were invalid
            if not resolved_environments and not run_id:
                raise InvalidEvaluationError(
                    "All provided environments lack valid identifiers (slug, name, or id). "
                    "Either provide valid environment identifiers or provide a 'run_id'. "
                )

        payload = {
            "name": name,
            "environments": resolved_environments,
            "suite_id": suite_id,
            "run_id": run_id,
            "model_name": model_name,
            "dataset": dataset,
            "framework": framework,
            "task_type": task_type,
            "description": description,
            "tags": tags or [],
            "metadata": metadata,
            "metrics": metrics,
        }
        # Include team_id from config if set (for team-owned evaluations)
        if self.client.config.team_id:
            payload["team_id"] = self.client.config.team_id
        # Only include is_public if it's explicitly set (not None)
        if is_public is not None:
            payload["is_public"] = is_public
        payload = {k: v for k, v in payload.items() if v is not None or k in ["tags"]}

        response = await self.client.request("POST", "/evaluations/", json=payload)
        return response

    async def push_samples(
        self,
        evaluation_id: str,
        samples: List[Dict[str, Any]],
        max_payload_bytes: int = 25 * 1024 * 1024,
        max_concurrent: int = 4,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Any]:
        """Push evaluation samples in adaptive batches with concurrent uploads."""
        if not samples:
            return {"samples_pushed": 0, "samples_skipped": 0}
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")

        batches, skipped_count = self._build_batches(samples, max_payload_bytes)
        if skipped_count and progress_callback is not None:
            progress_callback(skipped_count)

        semaphore = asyncio.Semaphore(max_concurrent)
        errors: List[str] = []

        base_url = self.client.base_url
        headers = _samples_upload_headers(self.client.api_key)

        async def upload_batch(
            http_client: httpx.AsyncClient, idx: int, batch: List[Dict[str, Any]]
        ) -> int:
            url = f"{base_url}/api/v1/evaluations/{evaluation_id}/samples"

            @retry(
                retry=retry_if_exception(_is_retryable),
                stop=stop_after_attempt(5),
                wait=wait_exponential(multiplier=1, min=1, max=16),
                reraise=True,
            )
            async def do_upload() -> int:
                response = await http_client.post(url, json={"samples": batch})
                response.raise_for_status()
                return len(batch)

            async with semaphore:
                try:
                    uploaded_count = await do_upload()
                    if progress_callback is not None:
                        progress_callback(uploaded_count)
                    return uploaded_count
                except httpx.HTTPStatusError as e:
                    errors.append(f"Batch {idx + 1}: HTTP {e.response.status_code}")
                    return 0
                except httpx.RequestError as e:
                    errors.append(f"Batch {idx + 1}: {e}")
                    return 0

        async with httpx.AsyncClient(headers=headers, timeout=300.0) as http_client:
            tasks = [
                asyncio.create_task(upload_batch(http_client, i, batch))
                for i, batch in enumerate(batches)
            ]
            try:
                # Own cancellation here: gather would otherwise cancel the uploads
                # before our cleanup loop and interrupt their async finalizers twice.
                results = await asyncio.gather(*(asyncio.shield(task) for task in tasks))
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

        if errors:
            raise EvalsAPIError(f"Failed to push samples: {'; '.join(errors)}")

        return {"samples_pushed": sum(results), "samples_skipped": skipped_count}

    def _build_batches(
        self, samples: List[Dict[str, Any]], max_payload_bytes: int
    ) -> Tuple[List[List[Dict[str, Any]]], int]:
        """Build batches that fit within payload size limit."""
        batches: List[List[Dict[str, Any]]] = []
        current_batch: List[Dict[str, Any]] = []
        current_bytes = 20
        skipped_count = 0

        for idx, sample in enumerate(samples):
            sample_size = len(json.dumps(sample)) + 1

            if sample_size + 20 > max_payload_bytes:
                warnings.warn(
                    f"Sample {idx} exceeds maximum payload size "
                    f"({sample_size} bytes > {max_payload_bytes - 20} bytes limit), skipping",
                    stacklevel=3,
                )
                skipped_count += 1
                continue

            if current_bytes + sample_size > max_payload_bytes and current_batch:
                batches.append(current_batch)
                current_batch = []
                current_bytes = 20

            current_batch.append(sample)
            current_bytes += sample_size

        if current_batch:
            batches.append(current_batch)

        return batches, skipped_count

    async def finalize_evaluation(
        self, evaluation_id: str, metrics: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Finalize an evaluation with final metrics"""
        payload = {"metrics": metrics} if metrics else {}
        response = await self.client.request(
            "POST", f"/evaluations/{evaluation_id}/finalize", json=payload
        )
        return response

    async def list_evaluations(
        self,
        env_name: Optional[str] = None,
        suite_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
        *,
        team_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List evaluations with optional filters"""
        params: Dict[str, Any] = {"skip": skip, "limit": limit}
        if env_name:
            params["environment_name"] = env_name
        if suite_id:
            params["suite_id"] = suite_id
        if team_id:
            params["team_id"] = team_id

        response = await self.client.request("GET", "/evaluations/", params=params)
        return response

    async def get_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        """Get evaluation details by ID"""
        response = await self.client.request("GET", f"/evaluations/{evaluation_id}")
        return response

    async def update_evaluation(
        self,
        evaluation_id: str,
        name: Optional[str] = None,
        model_name: Optional[str] = None,
        dataset: Optional[str] = None,
        framework: Optional[str] = None,
        task_type: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "name": name,
            "model_name": model_name,
            "dataset": dataset,
            "framework": framework,
            "task_type": task_type,
            "description": description,
            "tags": tags if tags is not None else [],
            "metadata": metadata,
            "metrics": metrics,
        }
        payload = {k: v for k, v in payload.items() if v is not None or k in ["tags"]}

        response = await self.client.request("PUT", f"/evaluations/{evaluation_id}", json=payload)
        return response

    async def get_samples(
        self, evaluation_id: str, page: int = 1, limit: int = 100
    ) -> Dict[str, Any]:
        """Get samples for an evaluation"""
        params: Dict[str, Any] = {"page": page, "limit": limit}
        response = await self.client.request(
            "GET", f"/evaluations/{evaluation_id}/samples", params=params
        )
        return response

    async def create_hosted_evaluation(
        self,
        environment_ids: List[str],
        inference_model: str,
        eval_config: Dict[str, Any],
        *,
        name: Optional[str] = None,
        team_id: Optional[str] = None,
        taskset: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start a hosted evaluation on the platform.

        environment_ids must be resolved environment IDs; this method performs
        no environment resolution. To evaluate a stored taskset instead, pass an
        empty list and ``taskset``, as ``owner/name`` or ``owner/name@RELEASE``.

        Single non-idempotent POST: no retry is attempted on transport/server
        failure, so an ambiguous failure never creates duplicate evaluations.

        eval_config is passed through verbatim, so inference credentials
        (api_base_url, api_key_var, custom_secrets, headers) stay caller-owned.

        Returns the raw API response, containing ``evaluation_id`` and/or
        ``evaluation_ids`` for multi-environment runs.
        """
        payload: Dict[str, Any] = {
            "environment_ids": environment_ids,
            "inference_model": inference_model,
            "eval_config": eval_config,
        }
        if name is not None:
            payload["name"] = name
        if team_id is None:
            team_id = self.client.config.team_id
        if team_id:
            payload["team_id"] = team_id
        if taskset is not None:
            payload["taskset"] = taskset

        return await self.client.request("POST", "/hosted-evaluations", json=payload)

    async def cancel_hosted_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        """Cancel a running hosted evaluation. Returns the raw API response."""
        return await self.client.request("PATCH", f"/hosted-evaluations/{evaluation_id}/cancel")

    async def aclose(self) -> None:
        """Close the async client"""
        await self.client.aclose()

    async def __aenter__(self) -> "AsyncEvalsClient":
        """Async context manager entry"""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit"""
        await self.aclose()

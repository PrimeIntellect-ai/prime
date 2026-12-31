from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Iterator, Optional

import httpx

from prime_cli.core import Config


class InferenceAPIError(Exception):
    pass


class InferencePaymentRequiredError(InferenceAPIError):
    pass


def _extract_error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        message = error.get("message") if isinstance(error, dict) else body.get("detail")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return "The inference request failed; try again."


def _http_error(response: httpx.Response) -> InferenceAPIError:
    message = _extract_error_message(response)
    if response.status_code == 402:
        return InferencePaymentRequiredError(f"Payment required. {message}")
    return InferenceAPIError(message)


class InferenceClient:
    """
    Minimal client for the OpenAI-compatible Prime Inference API:
      - GET /v1/models
      - GET /v1/models/{model_id}
      - POST /v1/chat/completions
      - POST /v1/evaluations
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        team_id: Optional[str] = None,
        inference_url: Optional[str] = None,
        timeout: Optional[float | httpx.Timeout] = None,
        require_auth: bool = True,
    ) -> None:
        # Load config
        self.config = Config()

        self.api_key = api_key or self.config.api_key
        self.team_id = team_id if team_id is not None else self.config.team_id
        self.inference_url = (inference_url or self.config.inference_url).rstrip("/")

        if require_auth:
            self._require_api_key()

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.api_key and self.team_id:
            headers["X-Prime-Team-ID"] = self.team_id

        self._client = httpx.Client(
            headers=headers,
            timeout=timeout or httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=60.0),
        )

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise InferenceAPIError(
                "No API key. Run `prime config set-api-key` or set PRIME_API_KEY."
            )

    def list_models(self) -> Dict[str, Any]:
        url = f"{self.inference_url}/models"
        resp = self._client.get(url)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise _http_error(e.response) from e
        return resp.json()

    def retrieve_model(self, model_id: str) -> Dict[str, Any]:
        url = f"{self.inference_url}/models/{model_id}"
        resp = self._client.get(url)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (400, 404, 422):
                raise InferenceAPIError(f"Model '{model_id}' not found or unavailable.") from e
            raise _http_error(e.response) from e
        return resp.json()

    def chat_completion(
        self, payload: Dict[str, Any], stream: bool = False
    ) -> Dict[str, Any] | Iterable[Dict[str, Any]]:
        url = f"{self.inference_url}/chat/completions"

        if not stream:
            resp = self._client.post(url, json=payload)
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as e:
                raise _http_error(e.response) from e
            return resp.json()

        # Streamed (SSE-style: lines prefixed with 'data: ')
        def _stream() -> Iterator[Dict[str, Any]]:
            with self._client.stream("POST", url, json=payload) as r:
                try:
                    r.raise_for_status()
                except httpx.HTTPStatusError as e:
                    e.response.read()
                    raise _http_error(e.response) from e
                for line in r.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data = line[6:].strip()
                    else:
                        # Some servers don't prefix; try parsing anyway
                        data = line.strip()

                    if not data or data == "[DONE]":
                        if data == "[DONE]":
                            return
                        continue
                    try:
                        chunk = json.loads(data)
                        yield chunk
                    except json.JSONDecodeError:
                        # Skip unparsable lines quietly
                        continue

        return _stream()

    def evaluation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /v1/evaluations — Vercel AI SDK v4 evaluation protocol.

        Evaluation models (e.g. typesafe-ai/jev) answer typed questions
        (boolean/choice/score) about a shared state. Chat-completions
        rejects these models by design.
        """
        url = f"{self.inference_url}/evaluations"
        resp = self._client.post(url, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise _http_error(e.response) from e
        return resp.json()

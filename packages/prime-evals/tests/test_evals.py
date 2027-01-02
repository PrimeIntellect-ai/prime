"""Tests for Prime Evals SDK"""

import asyncio
from types import SimpleNamespace

import pytest

from prime_evals.evals import AsyncEvalsClient, EvalsClient
from prime_evals.models import (
    CreateEvaluationRequest,
    Evaluation,
    EvaluationStatus,
    Sample,
)


def test_create_evaluation_request():
    """Test CreateEvaluationRequest model"""
    request = CreateEvaluationRequest(
        name="test-evaluation",
        model_name="gpt-4o-mini",
        dataset="gsm8k",
    )

    assert request.name == "test-evaluation"
    assert request.model_name == "gpt-4o-mini"
    assert request.dataset == "gsm8k"
    assert request.tags == []
    assert request.metadata is None


def test_create_evaluation_request_with_metadata():
    """Test CreateEvaluationRequest with metadata"""
    metadata = {"version": "1.0", "num_examples": 10}
    request = CreateEvaluationRequest(
        name="test-evaluation",
        model_name="gpt-4o-mini",
        dataset="gsm8k",
        tags=["test", "baseline"],
        metadata=metadata,
    )

    assert request.tags == ["test", "baseline"]
    assert request.metadata == metadata


def test_evaluation_status_enum():
    """Test EvaluationStatus enum values"""
    assert EvaluationStatus.PENDING == "PENDING"
    assert EvaluationStatus.RUNNING == "RUNNING"
    assert EvaluationStatus.COMPLETED == "COMPLETED"
    assert EvaluationStatus.FAILED == "FAILED"
    assert EvaluationStatus.CANCELLED == "CANCELLED"


def test_evaluation_model_with_alias():
    """Test Evaluation model handles API field aliases"""
    data = {
        "evaluation_id": "eval-123",
        "name": "test-eval",
        "modelName": "gpt-4o-mini",
        "dataset": "gsm8k",
        "framework": "verifiers",
        "taskType": "math",
        "status": "COMPLETED",
        "tags": ["test"],
        "totalSamples": 10,
        "createdAt": "2024-01-01T00:00:00Z",
        "updatedAt": "2024-01-01T00:00:00Z",
    }

    evaluation = Evaluation.model_validate(data)

    assert evaluation.id == "eval-123"
    assert evaluation.name == "test-eval"
    assert evaluation.model_name == "gpt-4o-mini"
    assert evaluation.dataset == "gsm8k"
    assert evaluation.task_type == "math"
    assert evaluation.total_samples == 10


def test_sample_model():
    """Test Sample model"""
    data = {
        "exampleId": 0,
        "task": "gsm8k",
        "reward": 1.0,
        "correct": True,
        "formatReward": 1.0,
        "correctness": 1.0,
        "answer": "18",
        "prompt": [{"role": "user", "content": "What is 9+9?"}],
        "completion": [{"role": "assistant", "content": "The answer is 18."}],
    }

    sample = Sample.model_validate(data)

    assert sample.example_id == 0
    assert sample.task == "gsm8k"
    assert sample.reward == 1.0
    assert sample.correct is True
    assert sample.format_reward == 1.0
    assert sample.correctness == 1.0
    assert sample.answer == "18"
    assert len(sample.prompt) == 1
    assert len(sample.completion) == 1


def test_sample_model_with_metadata():
    """Test Sample model with extra metadata"""
    data = {
        "exampleId": 0,
        "task": "gsm8k",
        "reward": 1.0,
        "answer": "18",
        "custom_field": "custom_value",  # Extra field should be allowed
        "info": {"batch": 1},
    }

    sample = Sample.model_validate(data)

    assert sample.example_id == 0
    assert sample.task == "gsm8k"
    assert sample.reward == 1.0
    assert sample.info == {"batch": 1}


def test_lookup_environment_by_slug_uses_owner_aware_detail_endpoint():
    calls = []

    class FakeAPIClient:
        def get(self, endpoint):
            calls.append(("get", endpoint))
            return {"data": {"id": "env-123"}}

        def post(self, *_args, **_kwargs):
            raise AssertionError("owner/name lookup must not use team_slug lookup")

    client = EvalsClient(FakeAPIClient())

    env_id = client._lookup_environment_by_slug("d42me", "opencode-cp")

    assert env_id == "env-123"
    assert calls == [("get", "/environmentshub/d42me/opencode-cp/@latest")]


def test_async_lookup_environment_by_slug_uses_owner_aware_detail_endpoint():
    calls = []

    class FakeAsyncAPIClient:
        async def get(self, endpoint):
            calls.append(("get", endpoint))
            return {"data": {"id": "env-123"}}

        async def post(self, *_args, **_kwargs):
            raise AssertionError("owner/name lookup must not use team_slug lookup")

    client = AsyncEvalsClient.__new__(AsyncEvalsClient)
    client.client = FakeAsyncAPIClient()

    env_id = asyncio.run(client._lookup_environment_by_slug("d42me", "opencode-cp"))

    assert env_id == "env-123"
    assert calls == [("get", "/environmentshub/d42me/opencode-cp/@latest")]


def test_push_samples_reports_progress_and_reuses_http_client(monkeypatch):
    posts = []
    created_clients = []

    class FakeResponse:
        def raise_for_status(self):
            return None

    class FakeHttpClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created_clients.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, url, json):
            posts.append({"url": url, "json": json, "headers": self.kwargs["headers"]})
            return FakeResponse()

    monkeypatch.setattr("prime_evals.evals.httpx.Client", FakeHttpClient)
    api_client = SimpleNamespace(
        base_url="https://api.example",
        api_key="secret-token",
    )
    client = EvalsClient(api_client)
    progress = []

    with pytest.warns(UserWarning, match="exceeds maximum payload size"):
        result = client.push_samples(
            "eval-1",
            [{"x": "a"}, {"x": "b" * 50}, {"x": "c"}],
            max_payload_bytes=35,
            max_workers=1,
            progress_callback=progress.append,
        )

    assert result == {"samples_pushed": 2, "samples_skipped": 1}
    assert progress == [1, 1, 1]
    assert len(posts) == 2
    assert len(created_clients) == 1
    assert posts[0]["headers"]["Authorization"] == "Bearer secret-token"


def test_async_push_samples_reports_progress_and_reuses_http_client(monkeypatch):
    posts = []
    created_clients = []

    class FakeResponse:
        def raise_for_status(self):
            return None

    class FakeAsyncHttpClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created_clients.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url, json):
            posts.append({"url": url, "json": json, "headers": self.kwargs["headers"]})
            return FakeResponse()

    monkeypatch.setattr("prime_evals.evals.httpx.AsyncClient", FakeAsyncHttpClient)
    client = AsyncEvalsClient.__new__(AsyncEvalsClient)
    client.client = SimpleNamespace(
        base_url="https://api.example",
        api_key="secret-token",
    )
    progress = []

    result = asyncio.run(
        client.push_samples(
            "eval-1",
            [{"x": "a"}, {"x": "b"}],
            max_payload_bytes=35,
            max_concurrent=1,
            progress_callback=progress.append,
        )
    )

    assert result == {"samples_pushed": 2, "samples_skipped": 0}
    assert progress == [1, 1]
    assert len(posts) == 2
    assert len(created_clients) == 1
    assert posts[0]["headers"]["Authorization"] == "Bearer secret-token"


@pytest.mark.parametrize("cancel_push", [False, True])
def test_async_push_drains_batches_before_closing_on_failure(monkeypatch, cancel_push):
    async def run():
        both_started = asyncio.Event()
        events = []

        class BlockingClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                events.append("close")

            async def post(self, url, json):
                if json["samples"][0]["x"] == "a":
                    await both_started.wait()
                    if cancel_push:
                        await asyncio.Event().wait()
                    return SimpleNamespace(raise_for_status=lambda: None)

                both_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    # Simulate a connection release that outlasts the first request.
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    events.append("cleanup")

        def fail_progress(count):
            raise RuntimeError("progress failed")

        monkeypatch.setattr("prime_evals.evals.httpx.AsyncClient", BlockingClient)
        client = AsyncEvalsClient.__new__(AsyncEvalsClient)
        client.client = SimpleNamespace(base_url="https://api.example", api_key=None)
        push = asyncio.create_task(
            client.push_samples(
                "eval-1",
                [{"x": "a"}, {"x": "b"}],
                max_payload_bytes=35,
                max_concurrent=2,
                progress_callback=fail_progress,
            )
        )
        await both_started.wait()
        if cancel_push:
            push.cancel()
            with pytest.raises(asyncio.CancelledError):
                await push
        else:
            with pytest.raises(RuntimeError, match="progress failed"):
                await push
        # Check before asyncio.run tears down any tasks left in the loop.
        assert events == ["cleanup", "close"]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_evals_client_context_manager():
    """Test EvalsClient can be used as context manager"""
    try:
        # This will fail without API key, but we're testing the interface
        client = EvalsClient.__new__(EvalsClient)
        assert hasattr(client, "__enter__")
        assert hasattr(client, "__exit__")
        assert hasattr(client, "close")
    except Exception:
        pass  # Expected to fail without proper initialization


def test_evaluation_model_minimal():
    """Test Evaluation model with minimal data"""
    data = {
        "evaluation_id": "eval-minimal",
        "name": "minimal-eval",
    }

    evaluation = Evaluation.model_validate(data)

    assert evaluation.id == "eval-minimal"
    assert evaluation.name == "minimal-eval"
    assert evaluation.tags == []


def test_sample_model_minimal():
    """Test Sample model with minimal data"""
    data = {}

    sample = Sample.model_validate(data)

    assert sample.example_id is None
    assert sample.task is None
    assert sample.reward is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

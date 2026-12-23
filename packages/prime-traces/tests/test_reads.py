import httpx
import pytest
from _samples import (
    EMPTY_AGGREGATE,
    ENCODED_EPISODE_PATH,
    ENCODED_RUN_PATH,
    ENCODED_SLASH_RUN_PATH,
    ENCODED_TRACE_PATH,
    EPISODE,
    RESERVED_EPISODE_ID,
    RESERVED_RUN_ID,
    RESERVED_TRACE_ID,
    RUN,
    RUN_STEPS,
    SLASH_RUN_ID,
    SUMMARY,
)

from prime_traces import (
    AmbiguousDeleteError,
    ErrorCode,
    ForbiddenError,
    LineFormatConflictError,
    NotFoundError,
    RetryableAPIError,
    TraceNotIndexedError,
    TracesAPIClient,
    TransportError,
    UnauthorizedError,
)


class TestList:
    def test_filters_encode_as_documented_query_params(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["params"] = dict(request.url.params)
            return httpx.Response(200, json={"items": [SUMMARY], "next_cursor": None})

        client = make_client(handler)
        page = client.list(
            run_id="run_9f3k2m",
            upload_id="a" * 64,
            environment_id="terminal-bench-2",
            reward_min=0.5,
            has_error=False,
            context={"source": "hosted_eval"},
            limit=50,
        )

        assert captured["params"] == {
            "run_id": "run_9f3k2m",
            "upload_id": "a" * 64,
            "environment_id": "terminal-bench-2",
            "reward_min": "0.5",
            "has_error": "false",
            "context.source": "hosted_eval",
            "limit": "50",
        }
        [summary] = page.items
        assert summary.trace_id == "8d3f1a2b"
        assert summary.score.reward == 0.85
        assert summary.model.id == "deepseek-v4-flash"
        assert summary.agent_name == "solver"
        assert summary.total_tokens == 84213
        assert summary.episode_id is None

    def test_unscored_reward_stays_none_not_zero(self, make_client):
        unscored = {**SUMMARY, "score": {"reward": None, "outcome": None}}

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"items": [unscored], "next_cursor": None})

        [summary] = make_client(handler).list().items
        assert summary.score.reward is None

    def test_iter_follows_cursor(self, make_client):
        pages = {
            None: {"items": [{**SUMMARY, "trace_id": "t1"}], "next_cursor": "c1"},
            "c1": {"items": [{**SUMMARY, "trace_id": "t2"}], "next_cursor": None},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            cursor = request.url.params.get("cursor")
            return httpx.Response(200, json=pages[cursor])

        ids = [s.trace_id for s in make_client(handler).iter(run_id="run_9f3k2m")]
        assert ids == ["t1", "t2"]

    def test_tolerates_additive_summary_fields(self, make_client):
        # Fields the SDK has no typed slot for yet — the documented additive
        # growth path — must not break parsing.
        grown = {**SUMMARY, "num_turns": 4, "usage": {"prompt": 61000, "completion": 23213}}

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"items": [grown], "next_cursor": None})

        [summary] = make_client(handler).list().items
        assert summary.trace_id == "8d3f1a2b"


class TestPointReads:
    def test_get_summary(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/traces/8d3f1a2b"
            return httpx.Response(200, json=SUMMARY)

        assert make_client(handler).get("8d3f1a2b").task_id == "tb2-0187"

    def test_get_encodes_trace_id_as_one_path_segment(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_TRACE_PATH
            return httpx.Response(200, json=SUMMARY)

        make_client(handler).get(RESERVED_TRACE_ID)

    def test_get_rejects_trace_id_with_slash_before_request(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            pytest.fail(f"unexpected request: {request.url}")

        with pytest.raises(ValueError, match="cannot contain '/'"):
            make_client(handler).get("trace/child")

    @pytest.mark.parametrize(
        ("trace_id", "encoded"),
        [(".", b"%2E"), ("..", b"%2E%2E")],
    )
    def test_get_preserves_dot_only_trace_id_segment(self, make_client, trace_id, encoded):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == b"/api/v1/traces/" + encoded
            return httpx.Response(200, json={**SUMMARY, "trace_id": trace_id})

        assert make_client(handler).get(trace_id).trace_id == trace_id

    def test_get_raw_streams_document(self, make_client):
        raw = b'{"version":4,"id":"8d3f1a2b","nodes":[]}'

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["raw"] == "true"
            return httpx.Response(200, content=raw)

        assert make_client(handler).get_raw("8d3f1a2b") == raw

    def test_get_raw_encodes_trace_id_before_adding_query(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_TRACE_PATH + b"?raw=true"
            return httpx.Response(200, content=b"{}")

        make_client(handler).get_raw(RESERVED_TRACE_ID)

    def test_download_raw_writes_file(self, make_client, tmp_path):
        raw = b'{"version":4,"id":"8d3f1a2b"}'

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=raw)

        dest = tmp_path / "trace.json"
        written = make_client(handler).download_raw("8d3f1a2b", dest)
        assert written == len(raw)
        assert dest.read_bytes() == raw

    def test_download_raw_encodes_trace_id_as_one_path_segment(self, make_client, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_TRACE_PATH + b"?raw=true"
            return httpx.Response(200, content=b"{}")

        make_client(handler).download_raw(RESERVED_TRACE_ID, tmp_path / "trace.json")

    def test_download_raw_failure_preserves_existing_file(self, make_client, tmp_path):
        dest = tmp_path / "trace.json"
        dest.write_bytes(b"previous download")
        unrelated_partial = tmp_path / "trace.json.partial"
        unrelated_partial.write_bytes(b"unrelated partial data")
        files_before = set(tmp_path.iterdir())

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404, json={"error": {"code": "trace_not_found", "message": "no such trace"}}
            )

        with pytest.raises(NotFoundError):
            make_client(handler).download_raw("missing", dest)
        assert dest.read_bytes() == b"previous download"
        assert unrelated_partial.read_bytes() == b"unrelated partial data"
        assert set(tmp_path.iterdir()) == files_before

    def test_not_found_is_typed(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"error": {"code": None, "message": "no such trace"}})

        with pytest.raises(NotFoundError):
            make_client(handler).get("missing")

    def test_unauthorized_is_typed(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"detail": "bad token"})

        with pytest.raises(UnauthorizedError):
            make_client(handler).get("8d3f1a2b")

    def test_forbidden_is_typed_with_server_message(self, make_client):
        """403 is an expected path, not an edge case: hosted-eval worker
        tokens are write-only, so any read they attempt lands here. The
        server's message names the missing scope and must survive."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                403,
                json={
                    "error": {
                        "code": "forbidden",
                        "message": "Token is missing 'traces:read' scope",
                    }
                },
            )

        with pytest.raises(ForbiddenError) as exc_info:
            make_client(handler).get("8d3f1a2b")
        assert exc_info.value.code == "forbidden"
        assert "traces:read" in str(exc_info.value)

    def test_service_not_enabled_is_a_nameable_403(self, make_client):
        """An account with Prime Traces turned off gets this 403 on every
        public route — and the code has to be nameable, because it is the one
        a caller cannot fix by minting a better token."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                403,
                json={
                    "error": {
                        "code": "service_not_enabled",
                        "message": "Prime Traces is not enabled for this account",
                    }
                },
            )

        with pytest.raises(ForbiddenError) as exc_info:
            make_client(handler).get("8d3f1a2b")
        assert ErrorCode(exc_info.value.code) is ErrorCode.SERVICE_NOT_ENABLED


class TestReadRetries:
    """Reads retry transient failures with a bounded budget; deletes retry
    only when the first request is known not to have taken effect."""

    _UNAVAILABLE = {"error": {"code": "storage_unavailable", "message": "storage is down"}}

    def test_get_retries_transient_503_honoring_retry_after(self, make_client, no_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            if len(attempts) == 1:
                return httpx.Response(503, headers={"Retry-After": "2"}, json=self._UNAVAILABLE)
            return httpx.Response(200, json=SUMMARY)

        summary = make_client(handler).get("8d3f1a2b")
        assert summary.trace_id == "8d3f1a2b"
        assert len(attempts) == 2
        assert no_sleep == [2.0]

    def test_get_gives_up_after_bounded_attempts(self, make_client, no_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            return httpx.Response(503, json=self._UNAVAILABLE)

        with pytest.raises(RetryableAPIError) as exc_info:
            make_client(handler).get("8d3f1a2b")
        assert exc_info.value.code == "storage_unavailable"
        assert len(attempts) == 3
        assert len(no_sleep) == 2  # sleeps between attempts, not after the last

    def test_get_does_not_retry_404(self, make_client, no_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            return httpx.Response(
                404, json={"error": {"code": "trace_not_found", "message": "no such trace"}}
            )

        with pytest.raises(NotFoundError):
            make_client(handler).get("missing")
        assert len(attempts) == 1
        assert no_sleep == []

    def test_get_retries_transport_failures(self, make_client, no_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            if len(attempts) == 1:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json=SUMMARY)

        assert make_client(handler).get("8d3f1a2b").trace_id == "8d3f1a2b"
        assert len(attempts) == 2
        assert len(no_sleep) == 1

    def test_delete_retries_transient_503(self, make_client, no_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.method)
            if len(attempts) == 1:
                return httpx.Response(503, json=self._UNAVAILABLE)
            return httpx.Response(202)

        make_client(handler).delete("8d3f1a2b")
        assert attempts == ["DELETE", "DELETE"]
        assert len(no_sleep) == 1

    def test_stream_retries_before_first_byte(self, make_client, no_sleep, tmp_path):
        raw = b'{"version":4,"id":"8d3f1a2b"}'
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            if len(attempts) == 1:
                return httpx.Response(503, json=self._UNAVAILABLE)
            return httpx.Response(200, content=raw)

        dest = tmp_path / "trace.json"
        written = make_client(handler).download_raw("8d3f1a2b", dest)
        assert written == len(raw)
        assert dest.read_bytes() == raw
        assert len(attempts) == 2

    def test_stream_failure_mid_body_is_not_retried(self, make_client, no_sleep, tmp_path):
        """Once body bytes have flowed, a transparent retry would restart the
        document under the consumer and duplicate its prefix — so it raises,
        and the caller re-runs against a cleaned-up ``.partial``."""
        attempts = []

        def broken_body():
            yield b'{"version":4,'
            raise httpx.ReadError("connection reset mid-body")

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            return httpx.Response(200, content=broken_body())

        dest = tmp_path / "trace.json"
        with pytest.raises(TransportError):
            make_client(handler).download_raw("8d3f1a2b", dest)
        assert len(attempts) == 1
        assert no_sleep == []
        assert not dest.exists()
        assert not (tmp_path / "trace.json.partial").exists()


class TestDelete:
    def test_delete_trace_with_created_at_hint(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["path"] = request.url.path
            captured["params"] = dict(request.url.params)
            return httpx.Response(202)

        make_client(handler).delete("8d3f1a2b", created_at="2026-07-20T18:02:11.482Z")
        assert captured["method"] == "DELETE"
        assert captured["path"] == "/api/v1/traces/8d3f1a2b"
        assert captured["params"] == {"created_at": "2026-07-20T18:02:11.482Z"}

    def test_delete_encodes_trace_id_as_one_path_segment(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_TRACE_PATH
            return httpx.Response(202)

        make_client(handler).delete(RESERVED_TRACE_ID)

    def test_delete_run_sends_run_id_and_expects_no_body(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["path"] = request.url.path
            captured["params"] = dict(request.url.params)
            # The service answers 202 with an empty body: the run delete is one
            # synchronous mutation, so there is no job handle to return.
            return httpx.Response(202)

        assert make_client(handler).delete_run("run_9f3k2m") is None
        assert captured["method"] == "DELETE"
        assert captured["path"] == "/api/v1/traces"
        assert captured["params"] == {"run_id": "run_9f3k2m"}

    def test_absent_trace_raises_not_found(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404,
                json={"error": {"code": "trace_not_found", "message": "No trace 'x'"}},
            )

        with pytest.raises(NotFoundError) as caught:
            make_client(handler).delete("x")
        assert caught.value.code == "trace_not_found"

    def test_ambiguous_transport_failure_is_not_retried(self, make_client, no_sleep):
        """A replay could delete a trace written after the first attempt."""
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            raise httpx.ReadError("connection reset", request=request)

        with pytest.raises(AmbiguousDeleteError) as caught:
            make_client(handler).delete("8d3f1a2b")
        assert caught.value.status_code is None
        assert len(attempts) == 1
        assert no_sleep == []

    @pytest.mark.parametrize(
        "error_type",
        [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout],
    )
    def test_404_after_a_pre_delivery_failure_is_not_absorbed(self, make_client, error_type):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            if len(attempts) == 1:
                raise error_type("request was not sent", request=request)
            return httpx.Response(
                404,
                json={"error": {"code": "trace_not_found", "message": "No trace 'x'"}},
            )

        with pytest.raises(NotFoundError):
            make_client(handler).delete("8d3f1a2b")
        assert len(attempts) == 2

    @pytest.mark.parametrize("status", [502, 503, 504])
    def test_ambiguous_gateway_failure_is_not_retried(self, make_client, no_sleep, status):
        """A gateway may have forwarded the request before losing its response."""
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            return httpx.Response(status, text="upstream response lost")

        with pytest.raises(AmbiguousDeleteError) as caught:
            make_client(handler).delete_run("run_9f3k2m")
        assert caught.value.status_code == status
        assert len(attempts) == 1
        assert no_sleep == []

    def test_unknown_code_503_delete_is_not_retried(self, make_client, no_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            return httpx.Response(
                503,
                json={"error": {"code": "unknown_overload", "message": "try later"}},
            )

        with pytest.raises(AmbiguousDeleteError) as caught:
            make_client(handler).delete("8d3f1a2b")
        assert caught.value.status_code == 503
        assert caught.value.code == "unknown_overload"
        assert len(attempts) == 1
        assert no_sleep == []

    @pytest.mark.parametrize("status", [429, 503])
    def test_404_after_the_service_declined_is_not_absorbed(self, make_client, status):
        """429/503 are the service refusing the work, so nothing can have been
        deleted behind one. A 404 after it is a real "no such trace" and must
        surface — absorbing it would report a delete that never happened as
        accepted."""
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            if len(attempts) == 1:
                return httpx.Response(
                    status,
                    json={"error": {"code": "storage_unavailable", "message": "down"}},
                )
            return httpx.Response(
                404,
                json={"error": {"code": "run_not_found", "message": "No traces in run 'nope'"}},
            )

        with pytest.raises(NotFoundError) as caught:
            make_client(handler).delete_run("nope")
        assert caught.value.code == "run_not_found"
        assert len(attempts) == 2


class TestTeamHeader:
    @staticmethod
    def _client(team_id, handler):
        return TracesAPIClient(
            api_key="test-key",
            base_url="http://testserver",
            team_id=team_id,
            transport=httpx.MockTransport(handler),
        )

    def test_sent_when_team_id_given(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["team"] = request.headers.get("X-Prime-Team-ID")
            return httpx.Response(200, json={})

        self._client("team_123", handler).get_json("/traces")
        assert captured["team"] == "team_123"

    def test_absent_when_team_id_empty(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["team"] = request.headers.get("X-Prime-Team-ID")
            return httpx.Response(200, json={})

        self._client("", handler).get_json("/traces")
        assert captured["team"] is None


class TestStreamToFile:
    """`download_raw` is the only streamed-to-disk read in v0 — exports are
    unimplemented server-side — so it carries the clobber-safety rules.

    The pre-request failure case lives in `TestPointReads`; this is the harder
    one, where bytes have already been written before the failure.
    """

    def test_partial_is_cleaned_up_when_the_stream_breaks_midway(self, make_client, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            def body():
                yield b'{"version":4,'
                raise httpx.ReadError("connection reset")

            return httpx.Response(200, content=body())

        dest = tmp_path / "trace.json"
        with pytest.raises(TransportError):
            make_client(handler).download_raw("8d3f1a2b", dest)
        # A mid-stream failure is never retried under the consumer, so the
        # prefix that did arrive is discarded rather than left as a document.
        assert not dest.exists()
        assert not (tmp_path / "trace.json.partial").exists()


class TestEpisodes:
    def test_list_episodes_filters_and_envelope(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["params"] = dict(request.url.params)
            return httpx.Response(200, json={"items": [EPISODE], "next_cursor": None})

        page = make_client(handler).list_episodes(
            run_id="run_9f3k2m",
            upload_id="a" * 64,
            environment_id="terminal-bench-2",
            outcome="done",
            has_error=False,
        )
        assert captured["params"] == {
            "run_id": "run_9f3k2m",
            "upload_id": "a" * 64,
            "environment_id": "terminal-bench-2",
            "outcome": "done",
            "has_error": "false",
        }
        [episode] = page.items
        assert episode.episode_id == "ep-1"
        assert episode.environment_id == "terminal-bench-2"
        assert episode.error.type is None

    def test_list_episodes_sends_several_upload_ids_and_context(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["params"] = request.url.params.multi_items()
            return httpx.Response(200, json={"items": [EPISODE], "next_cursor": None})

        make_client(handler).list_episodes(
            upload_id=["a" * 64, "b" * 64], context={"bundle": "b-1"}
        )
        assert captured["params"] == [
            ("upload_id", "a" * 64),
            ("upload_id", "b" * 64),
            ("context.bundle", "b-1"),
        ]

    def test_list_treats_an_empty_upload_id_list_as_unset(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["params"] = request.url.params.multi_items()
            return httpx.Response(200, json={"items": [], "next_cursor": None})

        make_client(handler).list(upload_id=[])
        assert captured["params"] == []

    def test_list_episodes_forwards_step_filters(self, make_client):
        # Episodes have no step of their own; the service matches them
        # through their member traces' run_step.
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["params"] = dict(request.url.params)
            return httpx.Response(200, json={"items": [], "next_cursor": None})

        make_client(handler).list_episodes(run_id="run_9f3k2m", run_step=0, step_min=5, step_max=9)
        assert captured["params"] == {
            "run_id": "run_9f3k2m",
            "run_step": "0",
            "step_min": "5",
            "step_max": "9",
        }

    def test_get_episode_nests_member_aggregate(self, make_client):
        # The episode row's own error stays visible alongside the aggregate:
        # an environment-hook failure with every member trace green.
        detail = {
            **EPISODE,
            "has_error": True,
            "error": {"type": "SetupError", "message": "setup hook failed"},
            "traces": {
                "trace_count": 2,
                "total_tokens": 168426,
                "total_duration_ms": 431074,
                "any_trace_error": False,
                "agent_names": ["judge", "solver"],
            },
        }

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/episodes/ep-1"
            return httpx.Response(200, json=detail)

        episode = make_client(handler).get_episode("ep-1")
        assert episode.has_error is True
        assert episode.error.type == "SetupError"
        assert episode.traces.trace_count == 2
        assert episode.traces.any_trace_error is False
        assert episode.traces.agent_names == ["judge", "solver"]

    def test_get_episode_encodes_episode_id_as_one_path_segment(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_EPISODE_PATH
            return httpx.Response(
                200,
                json={
                    **EPISODE,
                    "episode_id": RESERVED_EPISODE_ID,
                    "traces": EMPTY_AGGREGATE,
                },
            )

        assert make_client(handler).get_episode(RESERVED_EPISODE_ID).episode_id == (
            RESERVED_EPISODE_ID
        )

    @pytest.mark.parametrize(
        ("episode_id", "encoded"),
        [(".", b"%2E"), ("..", b"%2E%2E")],
    )
    def test_get_episode_preserves_dot_only_id_segment(self, make_client, episode_id, encoded):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == b"/api/v1/episodes/" + encoded
            return httpx.Response(
                200,
                json={**EPISODE, "episode_id": episode_id, "traces": EMPTY_AGGREGATE},
            )

        assert make_client(handler).get_episode(episode_id).episode_id == episode_id

    def test_get_episode_raw_streams_envelope(self, make_client):
        raw = b'{"id":"ep-1","env":{"id":"gsm8k","name":"gsm8k"},"ok":true,"traces":["8d3f1a2b"]}'

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/episodes/ep-1"
            assert dict(request.url.params) == {"raw": "true"}
            return httpx.Response(200, content=raw)

        assert make_client(handler).get_episode_raw("ep-1") == raw

    def test_get_episode_raw_encodes_episode_id_before_adding_query(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_EPISODE_PATH + b"?raw=true"
            return httpx.Response(200, content=b"{}")

        make_client(handler).get_episode_raw(RESERVED_EPISODE_ID)

    def test_get_episode_raw_not_found_is_typed(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404, json={"error": {"code": "episode_not_found", "message": "no such episode"}}
            )

        with pytest.raises(NotFoundError):
            make_client(handler).get_episode_raw("missing")

    @pytest.mark.parametrize("method", ["get_episode", "get_episode_raw", "list_episode_traces"])
    def test_episode_reads_reject_episode_id_with_slash_before_request(self, make_client, method):
        def handler(request: httpx.Request) -> httpx.Response:
            pytest.fail(f"unexpected request: {request.url}")

        with pytest.raises(ValueError, match="episode_id cannot contain '/'"):
            getattr(make_client(handler), method)("episode/child")

    def test_list_episode_traces_forwards_backend_filters(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/episodes/ep-1/traces"
            captured["params"] = dict(request.url.params)
            return httpx.Response(200, json={"items": [SUMMARY], "next_cursor": None})

        page = make_client(handler).list_episode_traces(
            "ep-1",
            run_id="run_9f3k2m",
            environment_id="terminal-bench-2",
            model_id="deepseek-v4-flash",
            model_provider="prime",
            task_id="tb2-0187",
            reward_min=0.5,
            reward_max=1.0,
            outcome="done",
            has_error=False,
            is_truncated=False,
            created_after="2026-07-01T00:00:00Z",
            created_before="2026-08-01T00:00:00Z",
            context={"source": "hosted_eval"},
            limit=50,
            cursor="next-page",
        )
        assert captured["params"] == {
            "run_id": "run_9f3k2m",
            "environment_id": "terminal-bench-2",
            "model_id": "deepseek-v4-flash",
            "model_provider": "prime",
            "task_id": "tb2-0187",
            "reward_min": "0.5",
            "reward_max": "1.0",
            "outcome": "done",
            "has_error": "false",
            "is_truncated": "false",
            "created_after": "2026-07-01T00:00:00Z",
            "created_before": "2026-08-01T00:00:00Z",
            "limit": "50",
            "cursor": "next-page",
            "context.source": "hosted_eval",
        }
        assert page.items[0].trace_id == "8d3f1a2b"

    def test_list_episode_traces_encodes_episode_id_as_one_path_segment(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.raw_path == ENCODED_EPISODE_PATH + b"/traces"
            return httpx.Response(200, json={"items": [SUMMARY], "next_cursor": None})

        page = make_client(handler).list_episode_traces(RESERVED_EPISODE_ID)
        assert page.items[0].trace_id == "8d3f1a2b"


class TestRuns:
    def test_list_runs_sends_filters_and_repeats_multi_valued_ones(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/runs"
            captured["params"] = request.url.params.multi_items()
            return httpx.Response(200, json={"items": [RUN], "next_cursor": "c1"})

        page = make_client(handler).list_runs(
            run_type=["eval", "train"],
            created_by="u1",
            created_after="2026-07-01T00:00:00Z",
            created_before="2026-08-01T00:00:00Z",
            limit=10,
            cursor="c0",
        )
        assert captured["params"] == [
            ("run_type", "eval"),
            ("run_type", "train"),
            ("created_by", "u1"),
            ("created_after", "2026-07-01T00:00:00Z"),
            ("created_before", "2026-08-01T00:00:00Z"),
            ("limit", "10"),
            ("cursor", "c0"),
        ]
        [run] = page.items
        assert run.run_id == "run_9f3k2m"
        assert run.trace_count == 578
        assert run.avg_reward == 0.14
        assert run.context["run_type"] == "train"
        assert page.next_cursor == "c1"

    def test_list_runs_sends_no_filters_by_default(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params.multi_items() == []
            return httpx.Response(200, json={"items": [], "next_cursor": None})

        assert make_client(handler).list_runs(run_type=[]).items == []

    def test_get_run_reads_the_totals(self, make_client):
        unscored = {**RUN, "avg_reward": None, "step_min": None, "step_max": None, "step_count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/runs/run_9f3k2m"
            return httpx.Response(200, json=unscored)

        run = make_client(handler).get_run("run_9f3k2m")
        assert run.avg_reward is None
        assert run.step_min is None and run.step_count == 0
        assert run.has_error is True

    def test_get_run_not_found_is_typed(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404, json={"error": {"code": "run_not_found", "message": "No run 'x'"}}
            )

        with pytest.raises(NotFoundError) as excinfo:
            make_client(handler).get_run("x")
        assert excinfo.value.code == ErrorCode.RUN_NOT_FOUND

    def test_list_run_steps_reads_every_step(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/runs/run_9f3k2m/steps"
            assert request.url.params.multi_items() == []
            return httpx.Response(200, json=RUN_STEPS)

        steps = make_client(handler).list_run_steps("run_9f3k2m")
        assert steps.step_count == 2
        assert [step.step for step in steps.items] == [0, 1]
        assert steps.items[0].avg_reward is None

    def test_run_reads_encode_run_id_as_one_path_segment(self, make_client):
        paths = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.raw_path)
            if request.url.raw_path.endswith(b"/steps"):
                return httpx.Response(200, json=RUN_STEPS)
            return httpx.Response(200, json={**RUN, "run_id": RESERVED_RUN_ID})

        client = make_client(handler)
        assert client.get_run(RESERVED_RUN_ID).run_id == RESERVED_RUN_ID
        client.list_run_steps(RESERVED_RUN_ID)
        assert paths == [ENCODED_RUN_PATH, ENCODED_RUN_PATH + b"/steps"]

    def test_run_reads_encode_a_slash_in_run_id(self, make_client):
        paths = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.raw_path)
            if request.url.raw_path.endswith(b"/steps"):
                return httpx.Response(200, json=RUN_STEPS)
            return httpx.Response(200, json={**RUN, "run_id": SLASH_RUN_ID})

        client = make_client(handler)
        assert client.get_run(SLASH_RUN_ID).run_id == SLASH_RUN_ID
        client.list_run_steps(SLASH_RUN_ID)
        assert paths == [ENCODED_SLASH_RUN_PATH, ENCODED_SLASH_RUN_PATH + b"/steps"]

    @pytest.mark.parametrize("run_id", ["", "  ", "..", ".", "a/../b", "../x"])
    @pytest.mark.parametrize("method", ["get_run", "list_run_steps"])
    def test_run_reads_reject_unaddressable_run_id_before_request(
        self, make_client, method, run_id
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            pytest.fail(f"unexpected request: {request.url}")

        with pytest.raises(ValueError, match="run_id"):
            getattr(make_client(handler), method)(run_id)


NODE = {
    "node_idx": 3,
    "parent_idx": 2,
    "timestamp": 1790286780.99,
    "sampled": True,
    "message": {
        "role": "assistant",
        "content": None,
        "reasoning_content": "look around first",
        "tool_calls": [{"id": "call_1", "name": "Bash", "arguments": '{"command": "ls"}'}],
        "tool_call_id": None,
        "name": None,
        "tool_name": None,
    },
}

CALL = {
    "call_idx": 0,
    "node_idx": 3,
    "time_start": 1790286775.3,
    "time_end": 1790286780.9,
    "model": "moonshotai/kimi-k3",
    "endpoint": "/v1/messages",
    "finish_reason": "tool_calls",
}


class TestNodeAndCallReads:
    def test_list_nodes_encodes_filters_and_parses_page(self, make_client):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["path"] = request.url.path
            captured["params"] = request.url.params.multi_items()
            return httpx.Response(
                200, json={"items": [NODE], "next_cursor": "c1", "partial_index": False}
            )

        page = make_client(handler).list_nodes(
            "8d3f1a2b", role=["assistant", "tool"], sampled=True, limit=100, cursor="c0"
        )

        assert captured["path"] == "/api/v1/traces/8d3f1a2b/nodes"
        assert captured["params"] == [
            ("role", "assistant"),
            ("role", "tool"),
            ("sampled", "true"),
            ("limit", "100"),
            ("cursor", "c0"),
        ]
        [node] = page.items
        assert node.node_idx == 3
        assert node.message.role == "assistant"
        assert node.message.tool_calls[0]["name"] == "Bash"
        assert page.next_cursor == "c1"
        assert page.partial_index is False

    def test_list_nodes_after_is_sent_as_start(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert dict(request.url.params) == {"after": "30"}
            return httpx.Response(
                200, json={"items": [], "next_cursor": None, "partial_index": True}
            )

        assert make_client(handler).list_nodes("8d3f1a2b", after=30).partial_index is True

    def test_list_calls_parses_page(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/v1/traces/8d3f1a2b/calls"
            assert request.url.params.multi_items() == [("finish_reason", "stop")]
            return httpx.Response(
                200, json={"items": [CALL], "next_cursor": None, "partial_index": False}
            )

        [call] = make_client(handler).list_calls("8d3f1a2b", finish_reason=["stop"]).items
        assert call.node_idx == 3
        assert call.finish_reason == "tool_calls"

    def test_not_indexed_409_raises_trace_not_indexed(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                409,
                json={"error": {"code": "trace_not_indexed", "message": "not indexed yet"}},
            )

        with pytest.raises(TraceNotIndexedError) as excinfo:
            make_client(handler).list_nodes("8d3f1a2b")
        assert excinfo.value.code == ErrorCode.TRACE_NOT_INDEXED
        assert not isinstance(excinfo.value, LineFormatConflictError)

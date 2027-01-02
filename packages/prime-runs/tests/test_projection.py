"""The v0 eval-sample projection, moved here from verifiers."""

import pytest
from _fakes import Reward, make_episode, make_trace

from prime_runs.projection import (
    MAX_SAMPLES_PAYLOAD_BYTES,
    batch_samples,
    build_samples,
    summary_trace_index,
    trace_to_sample,
)


def test_trace_to_sample_carries_the_flat_row():
    trace = make_trace(trace_id="t1", idx=7, reward=0.5, metrics={"tokens": 12.0})

    sample = trace_to_sample(trace, rollout_number=3, episode_id="ep-9")

    assert sample["sample_id"] == "t1"
    assert sample["example_id"] == 7
    assert sample["rollout_number"] == 3
    assert sample["episode_id"] == "ep-9"
    assert sample["agent"] == "solver"
    assert sample["trainable"] is True
    assert sample["reward"] == 0.5
    assert sample["metrics"] == {"tokens": 12.0}
    # No prompt/completion split mid-branch: completion is the final branch.
    assert sample["prompt"] == []
    assert sample["completion"] == [{"role": "assistant", "content": "branch 0"}]


def test_trace_to_sample_flattens_sub_rewards_to_top_level():
    trace = make_trace(rewards={"format": Reward(1.0), "correct": Reward(0.0), "skip": None})

    sample = trace_to_sample(trace)

    assert sample["format"] == 1.0
    assert sample["correct"] == 0.0
    assert "skip" not in sample


def test_trace_to_sample_does_not_let_a_sub_reward_clobber_a_real_field():
    trace = make_trace(reward=0.25, rewards={"reward": Reward(9.0)})

    assert trace_to_sample(trace)["reward"] == 0.25


def test_non_finite_numbers_become_null_rather_than_losing_the_row():
    trace = make_trace(reward=float("nan"), metrics={"kl": float("inf")})
    trace.rewards = {"format": Reward(float("-inf"))}

    sample = trace_to_sample(trace)
    (row,) = build_samples([make_episode("ep-1", [trace])])

    assert sample["reward"] is None
    assert sample["metrics"] == {"kl": None}
    assert sample["format"] is None
    assert row["info"]["native_wrapper"]["traces"][0]["reward"] is None
    assert batch_samples([row])  # encodes: nothing non-finite is left


def test_trajectory_keeps_one_entry_per_branch():
    trace = make_trace(branches=3)

    trajectory = trace_to_sample(trace)["trajectory"]

    assert len(trajectory) == 3
    assert trajectory[1]["messages"] == [{"role": "assistant", "content": "branch 1"}]
    assert trajectory[0]["num_input_tokens"] == 10


def test_build_samples_emits_one_row_per_episode_with_the_native_wrapper():
    episode = make_episode("ep-1", [make_trace(trace_id="t1")])

    samples = build_samples([episode])

    assert len(samples) == 1
    assert samples[0]["sample_id"] == "ep-1"
    assert samples[0]["info"]["native_wrapper"] == episode.to_record()
    assert samples[0]["info"]["native_trace_index"] == 0


def test_summary_trace_is_the_first_trainable_one():
    episode = make_episode(
        "ep-1",
        [
            make_trace(trace_id="judge", agent="judge", trainable=False, reward=0.0),
            make_trace(trace_id="solver", reward=1.0),
        ],
    )

    assert summary_trace_index(episode) == 1
    sample = build_samples([episode])[0]
    assert sample["info"]["native_trace_index"] == 1
    assert sample["reward"] == 1.0


def test_rollout_numbers_continue_across_streaming_calls():
    counters: dict = {}
    first = build_samples([make_episode("ep-1", [make_trace(idx=4)])], counters)
    second = build_samples([make_episode("ep-2", [make_trace(idx=4)])], counters)
    other_example = build_samples([make_episode("ep-3", [make_trace(idx=5)])], counters)

    assert first[0]["rollout_number"] == 1
    assert second[0]["rollout_number"] == 2
    assert other_example[0]["rollout_number"] == 1


def test_episodes_without_traces_are_skipped():
    assert build_samples([make_episode("empty", [])]) == []


def test_batch_samples_splits_on_the_payload_ceiling():
    big = {"sample_id": "x", "blob": "a" * (MAX_SAMPLES_PAYLOAD_BYTES // 3)}
    batches = batch_samples([dict(big, sample_id=str(n)) for n in range(4)])

    assert len(batches) > 1
    assert sum(len(batch) for batch in batches) == 4


def test_batch_samples_refuses_a_sample_that_cannot_be_sent():
    oversized = {"sample_id": "x", "blob": "a" * (MAX_SAMPLES_PAYLOAD_BYTES + 1)}

    with pytest.raises(ValueError, match="too large"):
        batch_samples([oversized])


def test_is_episode_distinguishes_episodes_from_traces_in_either_form():
    from prime_runs.sinks import is_episode

    assert is_episode(make_episode())
    assert not is_episode(make_trace())
    assert is_episode({"id": "e", "traces": []})
    assert not is_episode({"id": "t"})


def test_trace_to_sample_dumps_final_branch_once_and_keeps_copies_independent():
    from _fakes import Branch, Dumpable

    dump_calls = 0

    class CountingDumpable(Dumpable):
        def model_dump(self, mode="python", exclude_none=False):
            nonlocal dump_calls
            dump_calls += 1
            return super().model_dump(mode=mode, exclude_none=exclude_none)

    trace = make_trace(branches=1)
    trace.branches.append(Branch(messages=[CountingDumpable(role="assistant", content="final")]))

    sample = trace_to_sample(trace)

    assert dump_calls == 1
    assert sample["completion"] == [{"role": "assistant", "content": "final"}]
    sample["completion"][0]["content"] = "mutated"
    assert sample["trajectory"][-1]["messages"][0]["content"] == "final"


def test_episodes_to_parquet_bytes_nullifies_non_finite_and_honors_payload_limit(
    monkeypatch, caplog
):
    import io
    import json

    pq = pytest.importorskip("pyarrow.parquet")
    from prime_runs.projection import ENVELOPE_BYTES, episodes_to_parquet_bytes, json_bytes

    t1 = make_trace(trace_id="t1", idx=3, reward=float("nan"), metrics={"kl": float("inf")})
    t1.info = {"advantage": 0.25, "bad": float("-inf")}
    t2 = make_trace(trace_id="t2", idx=3, reward=0.5)
    ep = make_episode("ep-1", [t1, t2])
    empty_traj = make_episode("ep-empty", [make_trace(trace_id="t0", idx=4, branches=0)])
    exact_limit = ENVELOPE_BYTES + json_bytes(build_samples([ep])[0])

    monkeypatch.setattr("prime_runs.projection.MAX_SAMPLES_PAYLOAD_BYTES", exact_limit)
    payload = episodes_to_parquet_bytes([empty_traj, ep], "run-1", 5)
    assert payload is not None
    rows = pq.read_table(io.BytesIO(payload)).to_pylist()
    assert len(rows) == 1
    assert rows[0]["sample_id"] == 1
    assert rows[0]["reward"] is None
    assert rows[0]["advantage"] == 0.25
    assert json.loads(rows[0]["metrics"]) == {"kl": None}
    info = json.loads(rows[0]["info"])
    assert info["bad"] is None
    assert info["native_wrapper"]["traces"][0]["reward"] is None

    monkeypatch.setattr("prime_runs.projection.MAX_SAMPLES_PAYLOAD_BYTES", exact_limit - 1)
    with caplog.at_level("WARNING"):
        fallback = episodes_to_parquet_bytes([ep], "run-1", 5)
    assert fallback is not None
    fallback_rows = pq.read_table(io.BytesIO(fallback)).to_pylist()
    assert len(fallback_rows) == 2
    assert "native_wrapper" not in json.loads(fallback_rows[0]["info"])
    assert any("exceeds the platform sample limit" in r.getMessage() for r in caplog.records)


def test_episodes_to_parquet_bytes_nullifies_non_finite_scalars_on_both_paths(monkeypatch):
    import io
    import json

    pq = pytest.importorskip("pyarrow.parquet")
    from _fakes import Branch

    from prime_runs.projection import ENVELOPE_BYTES, episodes_to_parquet_bytes, json_bytes

    t1 = make_trace(trace_id="t1", idx=float("inf"), reward=float("-inf"))
    t1.branches[0] = Branch(
        messages=t1.branches[0].messages,
        num_input_tokens=float("nan"),
        num_output_tokens=float("inf"),
    )
    t2 = make_trace(trace_id="t2", idx=float("-inf"), reward=float("nan"))
    t2.branches[0] = Branch(
        messages=t2.branches[0].messages,
        num_input_tokens=float("inf"),
        num_output_tokens=float("nan"),
    )
    ep = make_episode("ep-nonfinite-scalars", [t1, t2])
    exact_limit = ENVELOPE_BYTES + json_bytes(build_samples([ep])[0])

    monkeypatch.setattr("prime_runs.projection.MAX_SAMPLES_PAYLOAD_BYTES", exact_limit)
    payload = episodes_to_parquet_bytes([ep], "run-1", 5, sample_id_offset=10)
    assert payload is not None
    rows = pq.read_table(io.BytesIO(payload)).to_pylist()
    assert len(rows) == 1
    assert rows[0]["sample_id"] == 10
    assert rows[0]["problem_id"] == 10
    assert rows[0]["reward"] is None
    assert rows[0]["num_input_tokens"] is None
    assert rows[0]["num_output_tokens"] is None
    traj = json.loads(rows[0]["trajectory"])
    assert traj[-1]["num_input_tokens"] is None
    assert traj[-1]["num_output_tokens"] is None

    monkeypatch.setattr("prime_runs.projection.MAX_SAMPLES_PAYLOAD_BYTES", exact_limit - 1)
    fallback = episodes_to_parquet_bytes([ep], "run-1", 5, sample_id_offset=10)
    assert fallback is not None
    fallback_rows = pq.read_table(io.BytesIO(fallback)).to_pylist()
    assert len(fallback_rows) == 2
    for offset, row in enumerate(fallback_rows):
        assert row["sample_id"] == 10 + offset
        assert row["problem_id"] == 10 + offset
        assert row["reward"] is None
        assert row["num_input_tokens"] is None
        assert row["num_output_tokens"] is None

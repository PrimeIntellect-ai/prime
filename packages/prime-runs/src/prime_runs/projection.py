"""Projections of native episodes onto the platform's sample tables: the v0
eval-sample format (moved here from ``verifiers.v1.utils.platform``) and the
training viewer's Parquet table (moved here from prime-rl). Duck-typed: verifiers
``Trace``/``Episode`` satisfy it structurally and are not imported."""

import logging
import math
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, TypeVar

from ._http import encode_json

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: The platform's per-request ceiling on ``POST /samples``.
MAX_SAMPLES_PAYLOAD_BYTES = 25 * 1024 * 1024
_ENVELOPE_PREFIX = b'{"samples":['
_ENVELOPE_SUFFIX = b"]}"
ENVELOPE_BYTES = len(_ENVELOPE_PREFIX) + len(_ENVELOPE_SUFFIX)
_NULL_JSON_BYTES = len(b"null")


def json_bytes(value: Any) -> int:
    return len(encode_json(value))


def _dump(items: Iterable[Any]) -> List[Dict[str, Any]]:
    return [item.model_dump(mode="json", exclude_none=True) for item in items]


def _nullify_non_finite(value: Any) -> Any:
    """NaN and infinity are not JSON. The tables show them as ``null``
    rather than losing the row (or the batch) they sit in."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _nullify_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nullify_non_finite(item) for item in value]
    return value


def _nullify_scalar(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _json_column(value: Any) -> str:
    return encode_json(value).decode()


def summary_trace_index(episode: Any) -> int:
    """The first trainable trace, else the first trace: the one whose flat
    projection (and ``task.data.idx``) represents the episode."""
    return next(
        (index for index, trace in enumerate(episode.traces) if trace.agent.trainable),
        0,
    )


def _trace_to_sample_raw(
    trace: Any, rollout_number: int = 1, episode_id: Optional[str] = None
) -> Dict[str, Any]:
    """Build a sample row without copying to nullify non-finite floats.

    Callers that pass the row straight to ``encode_json`` skip the Python walk
    because ``encode_json`` emits ``null`` for NaN and infinity. ``completion``
    shares ``trajectory[-1]["messages"]`` to avoid dumping the final branch twice.
    """
    task = trace.task.data.model_dump(mode="json", exclude_none=True)
    trajectory = [
        {
            "messages": _dump(branch.messages),
            "num_input_tokens": branch.num_input_tokens,
            "num_output_tokens": branch.num_output_tokens,
        }
        for branch in trace.branches
    ]
    sample: Dict[str, Any] = {
        "sample_id": trace.id,
        "example_id": trace.task.data.idx,
        "rollout_number": rollout_number,
        "episode_id": episode_id,
        "agent": trace.agent.name,
        "trainable": trace.agent.trainable,
        "task": task,
        "prompt": [],
        "completion": trajectory[-1]["messages"] if trajectory else [],
        "answer": task.get("answer"),
        "tool_defs": _dump(trace.tools) if trace.tools else None,
        "reward": trace.reward,
        "timing": trace.timing.model_dump(mode="json", exclude_none=True),
        "is_completed": trace.is_completed,
        "is_truncated": trace.is_truncated,
        "metrics": trace.metrics,
        "error": trace.last_error.model_dump(mode="json", exclude_none=True)
        if trace.last_error
        else None,
        "stop_condition": trace.stop_condition,
        "trajectory": trajectory,
        "token_usage": trace.usage.model_dump(mode="json", exclude_none=True)
        if trace.usage
        else None,
        "info": dict(trace.info) or None,
    }
    # Sub-rewards are flattened to top-level keys the way v0 did; env metrics stay nested.
    for name, reward in trace.rewards.items():
        if reward is not None:
            sample.setdefault(name, reward.score)
    return sample


def trace_to_sample(
    trace: Any, rollout_number: int = 1, episode_id: Optional[str] = None
) -> Dict[str, Any]:
    """One trace as a v0 sample row. ``completion`` is the final branch's
    messages, ``trajectory`` one message list per branch."""
    return _nullify_non_finite(_trace_to_sample_raw(trace, rollout_number, episode_id))


def _episode_summary_sample(
    episode: Any, rollout_number: int, summary_index: int
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    sample = _trace_to_sample_raw(episode.traces[summary_index], rollout_number, episode.id)
    sample["sample_id"] = episode.id
    info = {
        **(sample["info"] or {}),
        "native_wrapper": episode.to_record(),
        "native_trace_index": summary_index,
    }
    return sample, info


def episode_to_samples(episode: Any, rollout_number: int) -> List[Dict[str, Any]]:
    """Normally one row: the summary trace's projection, with the whole native
    episode in ``info.native_wrapper``. An episode too large for one request
    falls back to one projected row per trace."""
    if not episode.traces:
        return []
    summary_index = summary_trace_index(episode)
    sample = trace_to_sample(episode.traces[summary_index], rollout_number, episode.id)
    sample["sample_id"] = episode.id
    sample["info"] = {
        **(sample["info"] or {}),
        "native_wrapper": _nullify_non_finite(episode.to_record()),
        "native_trace_index": summary_index,
    }
    if ENVELOPE_BYTES + json_bytes(sample) <= MAX_SAMPLES_PAYLOAD_BYTES:
        return [sample]
    logger.warning(
        "Episode %s exceeds the platform sample limit; uploading projected traces", episode.id
    )
    return [trace_to_sample(trace, rollout_number, episode.id) for trace in episode.traces]


def _encode_episode_samples(
    episode: Any, rollout_number: int, *, summary_index: Optional[int] = None
) -> List[bytes]:
    """Project an episode directly to compact JSON sample blobs, encoding once."""
    if not episode.traces:
        return []
    if summary_index is None:
        summary_index = summary_trace_index(episode)
    sample, info = _episode_summary_sample(episode, rollout_number, summary_index)
    sample["info"] = info
    encoded = encode_json(sample)
    if ENVELOPE_BYTES + len(encoded) <= MAX_SAMPLES_PAYLOAD_BYTES:
        return [encoded]
    logger.warning(
        "Episode %s exceeds the platform sample limit; uploading projected traces", episode.id
    )
    return [
        encode_json(_trace_to_sample_raw(trace, rollout_number, episode.id))
        for trace in episode.traces
    ]


def build_samples(
    episodes: Sequence[Any], rollout_numbers: Optional[Dict[Any, int]] = None
) -> List[Dict[str, Any]]:
    """Project episodes to v0 samples. A streaming producer passes the same
    ``rollout_numbers`` dict every call so numbering stays consistent."""
    counts = rollout_numbers if rollout_numbers is not None else {}
    samples: List[Dict[str, Any]] = []
    for episode in episodes:
        if not episode.traces:
            continue
        idx = episode.traces[summary_trace_index(episode)].task.data.idx
        counts[idx] = number = counts.get(idx, 0) + 1
        samples.extend(episode_to_samples(episode, number))
    return samples


def _pack_batches(items: Sequence[_T], size_fn: Callable[[_T], int]) -> List[List[_T]]:
    batches: List[List[_T]] = []
    batch: List[_T] = []
    payload_bytes = ENVELOPE_BYTES
    for index, item in enumerate(items):
        sample_bytes = size_fn(item)
        if ENVELOPE_BYTES + sample_bytes > MAX_SAMPLES_PAYLOAD_BYTES:
            raise ValueError(
                f"sample {index} is too large to upload "
                f"({ENVELOPE_BYTES + sample_bytes} > {MAX_SAMPLES_PAYLOAD_BYTES} bytes)"
            )
        next_bytes = payload_bytes + (1 if batch else 0) + sample_bytes  # +1: the joining comma
        if batch and next_bytes > MAX_SAMPLES_PAYLOAD_BYTES:
            batches.append(batch)
            batch = []
            next_bytes = ENVELOPE_BYTES + sample_bytes
        batch.append(item)
        payload_bytes = next_bytes
    if batch:
        batches.append(batch)
    return batches


def batch_samples(samples: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Split samples into request-sized batches; a sample too large to send
    alone raises rather than being silently dropped."""
    return _pack_batches(samples, json_bytes)


def _batch_encoded_samples(encoded_samples: Sequence[bytes]) -> List[Tuple[int, bytes]]:
    """Split pre-encoded sample blobs into ``{"samples":[...]}`` request bodies."""
    return [
        (len(batch), _ENVELOPE_PREFIX + b",".join(batch) + _ENVELOPE_SUFFIX)
        for batch in _pack_batches(encoded_samples, len)
    ]


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def train_sample_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("run_id", pa.string()),
            ("step", pa.int64()),
            ("tag", pa.string()),
            ("problem_id", pa.int64()),
            ("sample_id", pa.int64()),
            ("prompt", pa.string()),
            ("completion", pa.string()),
            ("trajectory", pa.string()),
            ("answer", pa.string()),
            ("env_name", pa.string()),
            ("task", pa.string()),
            ("info", pa.string()),
            ("reward", pa.float64()),
            ("advantage", pa.float64()),
            ("metrics", pa.string()),
            ("timing", pa.string()),
            ("num_input_tokens", pa.int64()),
            ("num_output_tokens", pa.int64()),
            ("created_at", pa.timestamp("us", tz="UTC")),
        ]
    )


def _iter_parquet_samples(
    episodes: Sequence[Any],
) -> Iterator[Tuple[Dict[str, Any], Optional[bytes], Optional[float], str]]:
    counts: Dict[Any, int] = {}
    for episode in episodes:
        if not episode.traces:
            continue
        summary_index = summary_trace_index(episode)
        summary_trace = episode.traces[summary_index]
        idx = summary_trace.task.data.idx
        counts[idx] = rollout_number = counts.get(idx, 0) + 1
        advantage = (summary_trace.info or {}).get("advantage")
        env = getattr(episode, "env", None)
        env_name = str(getattr(env, "id", None) or "")

        sample, info = _episode_summary_sample(episode, rollout_number, summary_index)
        info_bytes = encode_json(info)
        # Replacing ``info`` with ``None`` swaps ``info_bytes`` for ``null``, giving
        # the exact payload size without serializing ``native_wrapper`` twice.
        sample["info"] = None
        sample_bytes = len(encode_json(sample)) - _NULL_JSON_BYTES + len(info_bytes)
        if ENVELOPE_BYTES + sample_bytes <= MAX_SAMPLES_PAYLOAD_BYTES:
            yield sample, info_bytes, advantage, env_name
            continue
        logger.warning(
            "Episode %s exceeds the platform sample limit; uploading projected traces", episode.id
        )
        for trace in episode.traces:
            yield _trace_to_sample_raw(trace, rollout_number, episode.id), None, advantage, env_name


def episodes_to_parquet_bytes(
    episodes: Sequence[Any], run_id: str, step: int, *, sample_id_offset: int = 0
) -> Optional[bytes]:
    """One training step's episodes as the viewer's Parquet table, one row per
    episode (the v0 projection plus the RFT-only columns), numbered from
    ``sample_id_offset``. ``None`` when no episode has a trajectory."""
    import io
    from datetime import datetime, timezone

    import pyarrow as pa
    import pyarrow.parquet as pq

    now = datetime.now(timezone.utc)
    rows: List[Dict[str, Any]] = []
    for sample_id, (sample, info_bytes, advantage, env_name) in enumerate(
        _iter_parquet_samples(episodes), start=sample_id_offset
    ):
        trajectory = sample["trajectory"]
        if not trajectory:
            continue
        trajectory = [{**branch, "advantage": advantage} for branch in trajectory]
        example_id = _nullify_scalar(sample["example_id"])
        try:
            problem_id = int(example_id) if example_id is not None else sample_id
        except (TypeError, ValueError):
            problem_id = sample_id
        rows.append(
            {
                "run_id": run_id,
                "step": step,
                "tag": "",
                "problem_id": problem_id,
                "sample_id": sample_id,
                "prompt": "",
                "completion": _json_column(sample["completion"]),
                "trajectory": _json_column(trajectory),
                "answer": "",
                "env_name": env_name,
                "task": _json_column(sample["task"]),
                "info": info_bytes.decode()
                if info_bytes is not None
                else _json_column(sample["info"]),
                "reward": _nullify_scalar(sample["reward"]),
                "advantage": advantage,
                "metrics": _json_column(sample["metrics"]),
                "timing": _json_column(sample["timing"]),
                "num_input_tokens": _nullify_scalar(trajectory[-1]["num_input_tokens"]),
                "num_output_tokens": _nullify_scalar(trajectory[-1]["num_output_tokens"]),
                "created_at": now,
            }
        )
    if not rows:
        return None

    table = pa.Table.from_pylist(rows, schema=train_sample_schema())
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="snappy", use_dictionary=True, write_statistics=True)
    return buffer.getvalue()

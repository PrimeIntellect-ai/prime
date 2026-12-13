"""The record encoder's wire contract, held to what orjson used to emit.

orjson is gone (unfixed heap-overflow advisories through 3.13.0), so these
pin the behaviour the call sites relied on through its options:
``OPT_SERIALIZE_NUMPY``, ``OPT_NON_STR_KEYS`` and non-finite floats as null.
"""

import ast
import dataclasses
import enum
import sys
import types
import uuid
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from prime_traces._json import encode, encode_line
from prime_traces.traces import _encode_record

_SRC = Path(__file__).resolve().parents[1] / "src"


class Color(enum.Enum):
    RED = "red"


@dataclasses.dataclass
class Point:
    x: int
    y: str


def test_nothing_imports_orjson() -> None:
    for path in _SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(name.split(".")[0] == "orjson" for name in names), path


def test_compact_with_raw_utf8() -> None:
    assert encode({"a": 1, "b": "x"}) == b'{"a":1,"b":"x"}'
    assert encode({"s": "héllo 世界"}) == '{"s":"héllo 世界"}'.encode()


def test_non_finite_floats_become_null() -> None:
    encoded = encode({"n": float("nan"), "p": float("inf"), "m": float("-inf")})
    assert encoded == b'{"n":null,"p":null,"m":null}'


@pytest.mark.parametrize(
    "key, expected",
    [(7, b'{"7":1}'), (2.5, b'{"2.5":1}'), (True, b'{"true":1}'), (None, b'{"null":1}')],
)
def test_non_string_keys_are_stringified(key: object, expected: bytes) -> None:
    assert encode({key: 1}) == expected


def test_none_and_bools_stay_literals_as_values() -> None:
    assert encode({"a": None, "b": True, "c": False}) == b'{"a":null,"b":true,"c":false}'


def test_datetime_uuid_enum_dataclass() -> None:
    assert encode({"v": datetime(2026, 12, 13, 1, 2, 3)}) == b'{"v":"2026-12-13T01:02:03"}'
    assert encode({"v": date(2026, 12, 13)}) == b'{"v":"2026-12-13"}'
    assert encode({"v": time(1, 2, 3)}) == b'{"v":"01:02:03"}'
    assert encode({"v": uuid.UUID(int=1)}) == b'{"v":"00000000-0000-0000-0000-000000000001"}'
    assert encode({"v": Color.RED}) == b'{"v":"red"}'
    assert encode({"v": Point(1, "a")}) == b'{"v":{"x":1,"y":"a"}}'
    assert encode({"v": (1, 2)}) == b'{"v":[1,2]}'


def test_utc_datetimes_use_z() -> None:
    # orjson spelled this "+00:00". Both are RFC 3339 and parse identically.
    value = datetime(2026, 12, 13, 1, 2, 3, tzinfo=timezone.utc)
    assert encode({"v": value}) == b'{"v":"2026-12-13T01:02:03Z"}'


def test_unsupported_type_raises_type_error() -> None:
    with pytest.raises(TypeError):
        encode({"v": object()})


def test_types_orjson_rejected_now_encode() -> None:
    """Wider than orjson, which raised on all four.

    Set ordering is not stable across processes, so a set in a record no
    longer fails loudly but can vary the content-addressed line.
    """
    assert encode({"v": {1, 2}}) == b'{"v":[1,2]}'
    assert encode({"v": frozenset([1])}) == b'{"v":[1]}'
    assert encode({"v": Decimal("1.5")}) == b'{"v":"1.5"}'
    assert encode({"v": b"ab"}) == b'{"v":"YWI="}'


def test_encode_line_appends_one_newline() -> None:
    assert encode_line({"a": 1}) == b'{"a":1}\n'


def test_encoded_records_are_jsonl_lines() -> None:
    line = _encode_record({"a": 1}, 1)
    assert line.endswith(b"\n")
    assert line.count(b"\n") == 1


def test_already_encoded_records_pass_through() -> None:
    assert _encode_record(b'{"a":1}', 1) == b'{"a":1}\n'
    assert _encode_record(b'{"a":1}\n', 1) == b'{"a":1}\n'


class _Record:
    def to_record(self):
        return {"a": 1}


def test_to_record_matches_a_plain_mapping() -> None:
    assert _encode_record(_Record(), 1) == _encode_record({"a": 1}, 1)


def test_numpy_arrays_and_scalars() -> None:
    numpy = pytest.importorskip("numpy")
    assert encode({"v": numpy.array([1, 2, 3])}) == b'{"v":[1,2,3]}'
    assert encode({"v": numpy.array([1.5, 2.5])}) == b'{"v":[1.5,2.5]}'
    assert encode({"v": numpy.array([[1, 2], [3, 4]])}) == b'{"v":[[1,2],[3,4]]}'
    assert encode({"v": numpy.array([], dtype=numpy.float64)}) == b'{"v":[]}'
    assert encode({"v": numpy.array([True, False])}) == b'{"v":[true,false]}'
    assert encode({"v": numpy.int64(7)}) == b'{"v":7}'
    assert encode({"v": numpy.float64(2.5)}) == b'{"v":2.5}'
    assert encode({"v": numpy.bool_(True)}) == b'{"v":true}'


class _ArrayLike:
    """Stands in for a tensor: a `dtype` and `tolist` but not a numpy type."""

    dtype = object()

    def tolist(self):
        return [1, 2]


def test_array_likes_that_are_not_numpy_raise_type_error() -> None:
    with pytest.raises(TypeError):
        encode({"v": _ArrayLike()})


def test_partially_imported_numpy_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another thread mid-`import numpy` leaves a module without `ndarray` yet."""
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    assert encode({None: 1, True: 2}) == b'{"null":1,"true":2}'
    with pytest.raises(TypeError):
        encode({"v": object()})


def test_pandas_objects_raise_type_error() -> None:
    pandas = pytest.importorskip("pandas")
    with pytest.raises(TypeError):
        encode({"v": pandas.Series([1, 2], index=["a", "b"])})
    with pytest.raises(TypeError):
        encode({"v": pandas.Index([1, 2])})


def test_numpy_non_finite_values_become_null() -> None:
    numpy = pytest.importorskip("numpy")
    value = numpy.array([1.5, numpy.nan, numpy.inf])
    assert encode({"v": value}) == b'{"v":[1.5,null,null]}'


def test_narrow_floats_keep_their_own_width() -> None:
    """A float32 0.1 stays "0.1" rather than widening to its float64 value."""
    numpy = pytest.importorskip("numpy")
    assert encode({"v": numpy.float32(0.1)}) == b'{"v":0.1}'
    assert encode({"v": numpy.array([0.1, 0.2], dtype=numpy.float32)}) == b'{"v":[0.1,0.2]}'
    nested = numpy.array([[0.1, 0.2]], dtype=numpy.float32)
    assert encode({"v": nested}) == b'{"v":[[0.1,0.2]]}'
    assert encode({"v": numpy.float16(0.1)}) == b'{"v":0.099975586}'


def test_numpy_datetimes() -> None:
    numpy = pytest.importorskip("numpy")
    assert encode({"v": numpy.datetime64("2026-12-13")}) == b'{"v":"2026-12-13T00:00:00"}'
    value = numpy.datetime64("2026-12-13T01:02:03.123456789")
    assert encode({"v": value}) == b'{"v":"2026-12-13T01:02:03.123456"}'

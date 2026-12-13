"""Request-body and JSON-column encoding after dropping orjson.

The encoder itself lives in prime-traces; these cover the two prime-runs
entry points and guard against orjson coming back.
"""

import ast
from pathlib import Path

import pytest

from prime_runs._http import encode_json
from prime_runs.projection import _json_column

_SRC = Path(__file__).resolve().parents[1] / "src"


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


def test_encode_json_is_compact_bytes() -> None:
    assert encode_json({"a": 1, "b": "x"}) == b'{"a":1,"b":"x"}'


def test_encode_json_nullifies_non_finite() -> None:
    assert encode_json({"r": float("nan"), "p": float("inf")}) == b'{"r":null,"p":null}'


def test_json_column_is_a_compact_string() -> None:
    assert _json_column({"a": [1, 2]}) == '{"a":[1,2]}'
    assert _json_column({"r": float("nan")}) == '{"r":null}'


def test_encode_json_handles_numpy() -> None:
    numpy = pytest.importorskip("numpy")
    assert encode_json({"v": numpy.array([1, 2])}) == b'{"v":[1,2]}'
    assert encode_json({"v": numpy.float32(0.1)}) == b'{"v":0.1}'


def test_encode_json_stringifies_non_string_keys() -> None:
    assert encode_json({1: "a"}) == b'{"1":"a"}'

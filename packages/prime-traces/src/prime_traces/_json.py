"""Compact JSON encoding for record lines and request bodies.

msgspec rather than orjson: orjson 3.10.6 through 3.13.0 are covered by
unfixed heap-overflow advisories in the compact serializer (CVE-2026-120506,
joined from 3.12.0 by CVE-2026-111186), and upstream has no patched release,
so there is no version to bump to. The platform repo dropped orjson for the
same reason.

``encode`` reproduces what the orjson call sites asked for: numpy support
(``OPT_SERIALIZE_NUMPY``), non-string mapping keys (``OPT_NON_STR_KEYS``) and
non-finite floats as ``null``. msgspec already handles NaN/infinity,
datetimes, UUIDs, enums, dataclasses and integer keys the same way orjson
did; the hook covers what is left. Output is byte-identical to orjson's apart
from two spellings that parse to the same values: tz-aware datetimes end in
``Z`` rather than ``+00:00``, and exponents drop the ``+`` (``1e16``, not
``1e+16``).
"""

import sys
from typing import Any

import msgspec.json

# float16 and float32 print at their own width, so round-trip them through
# numpy's shortest repr rather than widening: a float32 0.1 stays "0.1"
# instead of becoming "0.10000000149011612" on every line of an upload.
_NARROW_FLOATS = ("float16", "float32")


def _numpy_types() -> tuple:
    # Looked up in sys.modules rather than imported: a numpy value cannot exist
    # unless numpy is already loaded, so it stays an optional dependency. The
    # getattr defaults cover a module another thread is still importing.
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return ()
    ndarray = getattr(numpy, "ndarray", None)
    generic = getattr(numpy, "generic", None)
    if ndarray is None or generic is None:
        return ()
    return (ndarray, generic)


def _enc_hook(value: Any) -> Any:
    # Only reachable for mapping keys: msgspec encodes all three natively as
    # values, so a None here is a key, and orjson stringified them this way.
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    # isinstance rather than duck typing on `dtype`/`tolist`, so pandas objects
    # and tensors keep raising TypeError, as orjson did.
    numpy_types = _numpy_types()
    if numpy_types and isinstance(value, numpy_types):
        dtype = value.dtype
        if dtype.kind == "M":
            return value.astype("datetime64[us]").tolist()
        if dtype.name in _NARROW_FLOATS:
            return value.astype("float32").astype(str).astype("float64").tolist()
        return value.tolist()
    raise TypeError(f"Unsupported type: {type(value).__name__}")


# Safe to share: encoding is atomic from the caller's side even though the
# hook re-enters Python, so the thread pool and the async client can both
# use this instance.
_encoder = msgspec.json.Encoder(enc_hook=_enc_hook)


def encode(value: Any) -> bytes:
    """Compact UTF-8 JSON; NaN and infinity go out as ``null``."""
    return _encoder.encode(value)


def encode_line(value: Any) -> bytes:
    """``encode`` plus the trailing newline that terminates a JSONL record."""
    return _encoder.encode(value) + b"\n"

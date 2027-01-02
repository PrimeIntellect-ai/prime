from datetime import datetime, timezone

from prime_cli.utils.time_utils import iso_timestamp, to_utc


def test_iso_timestamp_converts_offsets_across_midnight() -> None:
    assert iso_timestamp("2026-01-01T00:30:00+01:00") == "2025-12-31 23:30:00 UTC"
    assert iso_timestamp("2025-12-31T20:30:00-05:00") == "2026-01-01 01:30:00 UTC"


def test_to_utc_preserves_naive_and_utc_clock_times() -> None:
    naive = datetime(2026, 1, 1, 12, 30)
    utc = naive.replace(tzinfo=timezone.utc)
    assert to_utc(naive) == utc
    assert to_utc(utc) == utc

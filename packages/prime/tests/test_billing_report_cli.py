"""Tests for `prime billing report` — date-range billing export."""

import csv
import io
import json
from typing import Any, Dict, List, Optional

import pytest
from prime_cli.api.billing import BillingClient
from prime_cli.core import APIClient, APIError
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from typer.testing import CliRunner


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.delenv("PRIME_TEAM_ID", raising=False)
    monkeypatch.setattr("prime_cli.core.Config.team_id", None)


def _item(item_id: str, billed: str, **overrides: Any) -> Dict[str, Any]:
    item = {
        "id": item_id,
        "period_start": "2026-12-01T00:00:00",
        "period_end": billed,
        "resource_type": "compute",
        "resource_id": f"pod_{item_id}",
        "resource_name": None,
        "quantity": None,
        "unit": None,
        "amount_usd": 1.25,
        "credits_covered_usd": 0.0,
        "currency": "USD",
    }
    item.update(overrides)
    return item


def _page(items: List[Dict[str, Any]], next_cursor: Optional[str] = None, team_id=None):
    return {
        "wallet_id": "wal_test",
        "team_id": team_id,
        "start": "2026-12-01",
        "end": "2027-01-01",
        "items": items,
        "next_cursor": next_cursor,
    }


def _mock_pages(
    monkeypatch: pytest.MonkeyPatch, pages: Dict[Optional[str], Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Route /billing/report by cursor (None = first page)."""
    calls: List[Dict[str, Any]] = []

    def mock_get(self: Any, endpoint: str, params: Optional[Dict[str, Any]] = None):
        assert endpoint == "/billing/report", endpoint
        calls.append(dict(params or {}))
        return pages[(params or {}).get("cursor")]

    monkeypatch.setattr("prime_cli.core.APIClient.get", mock_get)
    return calls


def _sample_items() -> List[Dict[str, Any]]:
    return [
        _item(
            "b1",
            "2026-12-03T10:00:00",
            resource_type="training",
            resource_id="rft_abc",
            resource_name="demo-run",
            amount_usd=25.0,
            credits_covered_usd=10.0,
        ),
        _item(
            "b2",
            "2026-12-04T11:30:00",
            resource_type="inference",
            resource_id="job_def",
            resource_name="demo-endpoint",
            quantity=2.0,
            unit="gpu_hour",
            amount_usd=4.5,
        ),
    ]


def _invoke(args: List[str]):
    return CliRunner().invoke(app, ["billing", "report", *args], env={"COLUMNS": "200"})


RANGE = ["--start", "2026-12-01", "--end", "2027-01-01"]


# -----------------------------------------------------------------------------
# Date parsing / validation
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--start", "2026/12/01", "--end", "2027-01-01"], "expected YYYY-MM-DD"),
        (["--start", "2026-12-01", "--end", "tomorrow"], "expected YYYY-MM-DD"),
        (["--start", "2026-02-30", "--end", "2026-03-01"], "expected YYYY-MM-DD"),
        (["--start", "2026-12-01", "--end", "2026-12-01"], "must be after --start"),
        (["--start", "2027-01-01", "--end", "2026-12-01"], "must be after --start"),
        (["--start", "2025-01-01", "--end", "2026-01-03"], "cannot exceed 366 days"),
        ([*RANGE, "--csv", "--json"], "only one of --csv or --json"),
    ],
)
def test_report_rejects_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch, args: List[str], message: str
) -> None:
    calls = _mock_pages(monkeypatch, {})

    result = _invoke(args)

    assert result.exit_code == 2
    assert message in strip_ansi(result.stderr)
    assert result.stdout == ""
    assert calls == []


def test_report_requires_start_and_end() -> None:
    result = _invoke(["--start", "2026-12-01"])

    assert result.exit_code == 2
    assert "--end" in strip_ansi(result.stderr)


def test_report_sends_iso_dates_and_configured_team(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prime_cli.core.Config.team_id", "team-cfg")
    calls = _mock_pages(monkeypatch, {None: _page([], team_id="team-cfg")})

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 0, result.output
    assert calls == [
        {"start": "2026-12-01", "end": "2027-01-01", "limit": 500, "teamId": "team-cfg"}
    ]


def test_report_team_flag_overrides_configured_team(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prime_cli.core.Config.team_id", "team-cfg")
    calls = _mock_pages(monkeypatch, {None: _page([], team_id="team-flag")})

    result = _invoke([*RANGE, "--team", "team-flag", "--json"])

    assert result.exit_code == 0, result.output
    assert calls[0]["teamId"] == "team-flag"


def test_report_personal_scope_sends_no_team(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _mock_pages(monkeypatch, {None: _page([])})

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 0, result.output
    assert "teamId" not in calls[0]


# -----------------------------------------------------------------------------
# Output formats
# -----------------------------------------------------------------------------


def test_report_csv_output_is_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: _page(_sample_items())})

    result = _invoke([*RANGE, "--csv"])

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    assert [r["resource_id"] for r in rows] == ["rft_abc", "job_def"]
    assert rows[0] == {
        "period_start": "2026-12-01T00:00:00",
        "period_end": "2026-12-03T10:00:00",
        "resource_type": "training",
        "resource_id": "rft_abc",
        "resource_name": "demo-run",
        "quantity": "",
        "unit": "",
        "amount_usd": "25.0",
        "credits_covered_usd": "10.0",
        "currency": "USD",
        "wallet_id": "wal_test",
        "team_id": "",
    }
    assert rows[1]["quantity"] == "2.0"
    assert rows[1]["unit"] == "gpu_hour"
    # No total row or log lines in machine output.
    assert "Total" not in result.stdout
    assert result.stdout.splitlines()[0].startswith("period_start,period_end,")


def test_report_json_output_is_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: _page(_sample_items(), team_id="team-1")})

    result = _invoke([*RANGE, "--team", "team-1", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert isinstance(data, list)
    assert data[0] == {
        "period_start": "2026-12-01T00:00:00",
        "period_end": "2026-12-03T10:00:00",
        "resource_type": "training",
        "resource_id": "rft_abc",
        "resource_name": "demo-run",
        "quantity": None,
        "unit": None,
        "amount_usd": 25.0,
        "credits_covered_usd": 10.0,
        "currency": "USD",
        "wallet_id": "wal_test",
        "team_id": "team-1",
    }


def test_report_table_shows_line_items_and_total(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: _page(_sample_items())})

    result = _invoke(RANGE)

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.stdout)
    assert "2026-12-01 → 2027-01-01 (personal)" in plain
    assert "demo-run" in plain and "rft_abc" in plain
    assert "demo-endpoint" in plain
    assert "2.00 gpu-hours" in plain
    assert "$25.00" in plain and "$4.50" in plain
    assert "Total" in plain
    assert "$29.50" in plain
    assert "2 line items" in plain


def test_report_table_uses_team_name_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prime_cli.core.Config.team_id", "team-file")
    monkeypatch.setattr("prime_cli.core.Config.team_name", "Acme")
    monkeypatch.setattr("prime_cli.core.Config.team_id_from_env", False)
    _mock_pages(monkeypatch, {None: _page([], team_id="team-file")})

    result = _invoke(RANGE)

    assert result.exit_code == 0, result.output
    assert "(team Acme)" in strip_ansi(result.stdout)


# -----------------------------------------------------------------------------
# Empty range
# -----------------------------------------------------------------------------


def test_report_empty_range_table(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: _page([])})

    result = _invoke(RANGE)

    assert result.exit_code == 0, result.output
    assert "No billing line items in this range" in strip_ansi(result.stdout)


def test_report_empty_range_csv_is_header_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: _page([])})

    result = _invoke([*RANGE, "--csv"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "period_start,period_end,resource_type,resource_id,resource_name,quantity,unit,"
        "amount_usd,credits_covered_usd,currency,wallet_id,team_id"
    ]


def test_report_empty_range_json_is_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: _page([])})

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == []


# -----------------------------------------------------------------------------
# Pagination
# -----------------------------------------------------------------------------


def test_report_follows_next_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _mock_pages(
        monkeypatch,
        {
            None: _page([_item("b1", "2026-12-02T00:00:00")], next_cursor="c1"),
            "c1": _page([_item("b2", "2026-12-03T00:00:00")], next_cursor="c2"),
            "c2": _page([_item("b3", "2026-12-04T00:00:00")]),
        },
    )

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 0, result.output
    assert [row["resource_id"] for row in json.loads(result.stdout)] == [
        "pod_b1",
        "pod_b2",
        "pod_b3",
    ]
    assert [call.get("cursor") for call in calls] == [None, "c1", "c2"]


def test_report_keeps_newest_copy_of_rebilled_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A line billed again mid-export reappears on a later page; keep only
    that newer copy."""
    _mock_pages(
        monkeypatch,
        {
            None: _page(
                [
                    _item("b1", "2026-12-02T00:00:00", amount_usd=1.0),
                    _item("b2", "2026-12-03T00:00:00"),
                ],
                next_cursor="c1",
            ),
            "c1": _page([_item("b1", "2026-12-05T00:00:00", amount_usd=2.0)]),
        },
    )

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert [(r["resource_id"], r["amount_usd"]) for r in rows] == [
        ("pod_b2", 1.25),
        ("pod_b1", 2.0),
    ]


def test_report_sorts_lines_by_period_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lines are listed oldest billing first, whatever order pages arrive in."""
    _mock_pages(
        monkeypatch,
        {
            None: _page(
                [
                    _item("b1", "2026-12-05T00:00:00"),
                    _item("b2", "2026-12-02T00:00:00"),
                ],
                next_cursor="c1",
            ),
            "c1": _page([_item("b3", "2026-12-03T00:00:00")]),
        },
    )

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 0, result.output
    assert [row["resource_id"] for row in json.loads(result.stdout)] == [
        "pod_b2",
        "pod_b3",
        "pod_b1",
    ]


def test_report_stops_when_cursor_does_not_advance(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(
        monkeypatch,
        {
            None: _page([_item("b1", "2026-12-02T00:00:00")], next_cursor="c1"),
            "c1": _page([_item("b2", "2026-12-03T00:00:00")], next_cursor="c1"),
        },
    )

    result = _invoke([*RANGE, "--csv"])

    assert result.exit_code == 1
    assert "did not advance" in strip_ansi(result.stderr)
    assert result.stdout == ""


def test_client_get_report_pages_until_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    calls = _mock_pages(
        monkeypatch,
        {
            None: _page([_item("b1", "2026-12-02T00:00:00")], next_cursor="c1"),
            "c1": _page([]),
        },
    )

    items = BillingClient(APIClient()).get_report(date(2026, 12, 1), date(2027, 1, 1), page_size=1)

    assert [i.id for i in items] == ["b1"]
    assert [c["limit"] for c in calls] == [1, 1]


# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------


def test_report_api_error_goes_to_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_error(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise APIError("No wallet found for the requested scope")

    monkeypatch.setattr("prime_cli.core.APIClient.get", raise_error)

    result = _invoke([*RANGE, "--team", "team-other", "--csv"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "No wallet found" in strip_ansi(result.stderr)


def test_report_wraps_response_shape_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pages(monkeypatch, {None: {"wallet_id": "w"}})

    result = _invoke([*RANGE, "--json"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Unexpected /billing/report response" in strip_ansi(result.stderr)


def test_billing_appears_in_root_help() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0, result.output
    assert "billing" in result.output

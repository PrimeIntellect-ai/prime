"""Billing API client — RFT run usage and date-range billing reports."""

from datetime import date, datetime
from typing import Any, Callable, Dict, Iterator, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from prime_cli.core import APIClient, APIError


class RunUsageBreakdown(BaseModel):
    tokens: int = 0
    input_tokens: int = Field(0, alias="input_tokens")
    output_tokens: int = Field(0, alias="output_tokens")
    cost_usd: float = Field(0.0, alias="cost_usd")

    model_config = ConfigDict(populate_by_name=True)


class RunPricing(BaseModel):
    training_per_mtok: Optional[float] = Field(None, alias="training_per_mtok")
    inference_input_per_mtok: Optional[float] = Field(None, alias="inference_input_per_mtok")
    inference_output_per_mtok: Optional[float] = Field(None, alias="inference_output_per_mtok")

    model_config = ConfigDict(populate_by_name=True)


class RunUsage(BaseModel):
    run_id: str
    run_name: Optional[str] = None
    base_model: Optional[str] = None
    status: Optional[str] = None
    training: RunUsageBreakdown
    inference: RunUsageBreakdown
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    pricing: RunPricing
    record_count: int = 0


class BillingReportItem(BaseModel):
    """One billing line item last billed inside the requested range.

    ``amount_usd`` is the line's running total as of ``period_end``: the
    platform keeps one billing row per resource and adds to it over time.
    """

    id: str
    period_start: datetime
    period_end: datetime
    resource_type: str
    resource_id: Optional[str] = None
    resource_name: Optional[str] = None
    quantity: Optional[float] = None
    unit: Optional[str] = None
    amount_usd: float
    credits_covered_usd: float = 0.0
    currency: str


class BillingReportPage(BaseModel):
    wallet_id: str
    team_id: Optional[str] = None
    start: date
    end: date
    items: List[BillingReportItem] = Field(default_factory=list)
    next_cursor: Optional[str] = None


REPORT_PAGE_SIZE = 500


class BillingClient:
    """Thin client for `/api/v1/billing/*` endpoints."""

    def __init__(self, client: APIClient) -> None:
        self.client = client

    def get_run_usage(self, run_id: str) -> RunUsage:
        """Fetch token + cost totals for a single RFT run."""
        try:
            response = self.client.get(f"/billing/runs/{run_id}/usage")
        except APIError:
            # Let typed APIError subclasses (UnauthorizedError, etc.) propagate
            # — wrapping them strips the type and the caller's ability to
            # branch on auth/payment failures.
            raise
        except Exception as exc:  # noqa: BLE001
            raise APIError(_format_error("Failed to get run usage", exc)) from exc

        try:
            return RunUsage.model_validate(response)
        except ValidationError as exc:
            # Wrap shape drift as APIError so the caller's existing
            # except-APIError branch surfaces it as a clean CLI error
            # instead of an unhandled traceback.
            raise APIError(f"Unexpected /billing/runs/{run_id}/usage response: {exc}") from exc

    def get_report_page(
        self,
        start: date,
        end: date,
        team_id: Optional[str] = None,
        limit: int = REPORT_PAGE_SIZE,
        cursor: Optional[str] = None,
    ) -> BillingReportPage:
        """Fetch one page of line items last billed in [start, end)."""
        params: Dict[str, Any] = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "limit": limit,
        }
        if team_id:
            params["teamId"] = team_id
        if cursor:
            params["cursor"] = cursor
        try:
            response = self.client.get("/billing/report", params=params)
        except APIError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise APIError(_format_error("Failed to get billing report", exc)) from exc

        try:
            return BillingReportPage.model_validate(response)
        except ValidationError as exc:
            raise APIError(f"Unexpected /billing/report response: {exc}") from exc

    def iter_report(
        self,
        start: date,
        end: date,
        team_id: Optional[str] = None,
        page_size: int = REPORT_PAGE_SIZE,
        on_page: Optional[Callable[[BillingReportPage], None]] = None,
    ) -> Iterator[BillingReportPage]:
        """Yield every page of the report, following ``next_cursor``."""
        cursor: Optional[str] = None
        seen_cursors: set[str] = set()
        while True:
            page = self.get_report_page(start, end, team_id=team_id, limit=page_size, cursor=cursor)
            if on_page is not None:
                on_page(page)
            yield page
            if not page.next_cursor:
                return
            if page.next_cursor in seen_cursors:
                raise APIError("Billing report pagination did not advance")
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor

    def get_report(
        self,
        start: date,
        end: date,
        team_id: Optional[str] = None,
        page_size: int = REPORT_PAGE_SIZE,
        on_page: Optional[Callable[[BillingReportPage], None]] = None,
    ) -> List[BillingReportItem]:
        """Fetch every line item in the range, oldest ``period_end`` first.

        A line billed again while the export runs can reappear on a later
        page with its new total; only that later copy is kept.
        """
        items: Dict[str, BillingReportItem] = {}
        for page in self.iter_report(
            start, end, team_id=team_id, page_size=page_size, on_page=on_page
        ):
            for item in page.items:
                items[item.id] = item
        return sorted(items.values(), key=lambda item: (item.period_end, item.id))


def _format_error(prefix: str, exc: Exception) -> str:
    response = getattr(exc, "response", None)
    text = getattr(response, "text", None) if response is not None else None
    return f"{prefix}: {text}" if text else f"{prefix}: {exc}"

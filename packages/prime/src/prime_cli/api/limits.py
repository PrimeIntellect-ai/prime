"""Limits API client — account limits and limit increase requests (`/api/v1/limits`)."""

from typing import Any, Dict, List, Optional, Type, TypeVar, Union
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from prime_cli.core import APIClient, APIError

Number = Union[int, float]
ModelT = TypeVar("ModelT", bound=BaseModel)

LIMIT_CATEGORIES = ("billing", "compute", "on_demand", "sandboxes", "storage", "images", "tunnels")
REQUEST_STATUSES = ("pending", "approved", "rejected", "canceled")
REASON_MIN_LENGTH = 10
REASON_MAX_LENGTH = 2000
MAX_PAGE_SIZE = 100


class LimitIncreaseRequest(BaseModel):
    # extra="allow" keeps fields newer platforms add in `--output json`.
    model_config = ConfigDict(extra="allow")

    id: str
    wallet_id: str
    team_id: Optional[str] = None
    limit_key: str
    label: Optional[str] = None
    unit: Optional[str] = None
    current_value: Number
    requested_value: Number
    approved_value: Optional[Number] = None
    reason: str
    status: str
    reviewer_note: Optional[str] = None
    reviewed_at: Optional[str] = None
    requested_by_user_id: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class Limit(BaseModel):
    model_config = ConfigDict(extra="allow")

    key: str
    label: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None
    unit: Optional[str] = None
    current_value: Number
    default_value: Optional[Number] = None
    current_usage: Optional[Number] = None
    requestable: bool = False
    max_requestable_value: Optional[Number] = None
    pending_request: Optional[LimitIncreaseRequest] = None


class LimitsResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    wallet_id: str
    team_id: Optional[str] = None
    limits: List[Limit] = Field(default_factory=list)


class LimitIncreaseRequestList(BaseModel):
    model_config = ConfigDict(extra="allow")

    data: List[LimitIncreaseRequest] = Field(default_factory=list)
    total_count: int = 0
    offset: int = 0
    limit: int = 50


def _request_path(request_id: str) -> str:
    if (
        not request_id
        or request_id in {".", ".."}
        or "/" in request_id
        or "\\" in request_id
        or any(ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in request_id)
    ):
        raise APIError(f"Invalid request ID: {request_id!r}.")
    return f"/limits/requests/{quote(request_id, safe='')}"


class LimitsClient:
    """Thin client for `/api/v1/limits` endpoints."""

    def __init__(self, client: APIClient) -> None:
        self.client = client

    def list_limits(self, team_id: Optional[str] = None) -> LimitsResponse:
        params = {"team_id": team_id} if team_id else None
        response = self.client.get("/limits", params=params)
        return _parse(LimitsResponse, response, "/limits")

    def create_request(
        self,
        limit_key: str,
        requested_value: int,
        reason: str,
        team_id: Optional[str] = None,
    ) -> LimitIncreaseRequest:
        payload: Dict[str, Any] = {
            "limit_key": limit_key,
            "requested_value": requested_value,
            "reason": reason.strip(),
            "team_id": team_id or None,
        }
        response = self.client.post("/limits/requests", json=payload)
        return _parse(LimitIncreaseRequest, response, "/limits/requests")

    def list_requests(
        self,
        team_id: Optional[str] = None,
        status: Optional[str] = None,
        limit_key: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> LimitIncreaseRequestList:
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if team_id:
            params["team_id"] = team_id
        if status:
            params["status"] = status
        if limit_key:
            params["limit_key"] = limit_key
        response = self.client.get("/limits/requests", params=params)
        return _parse(LimitIncreaseRequestList, response, "/limits/requests")

    def get_request(self, request_id: str) -> LimitIncreaseRequest:
        response = self.client.get(_request_path(request_id))
        return _parse(LimitIncreaseRequest, response, "/limits/requests/{id}")

    def cancel_request(self, request_id: str) -> LimitIncreaseRequest:
        response = self.client.post(f"{_request_path(request_id)}/cancel")
        return _parse(LimitIncreaseRequest, response, "/limits/requests/{id}/cancel")


def _parse(model: Type[ModelT], response: Any, endpoint: str) -> ModelT:
    try:
        return model.model_validate(response)
    except ValidationError as exc:
        # Shape drift surfaces through the callers' except-APIError branch as a
        # clean CLI error instead of a traceback.
        raise APIError(
            f"Unexpected {endpoint} response: {exc.error_count()} invalid field(s)"
        ) from exc

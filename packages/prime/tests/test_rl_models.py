"""Tests for `prime train models`: the model listing and its JSON output."""

import json
from typing import Any

import pytest
from prime_cli.commands.rl import _model_name_sort_key
from prime_cli.core.client import NotFoundError
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from typer.testing import CliRunner


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("PRIME_FRONTEND_URL", "https://frontend.test/")


def _fft_models_payload() -> dict[str, Any]:
    return {
        "models": [
            {
                "name": "meta-llama/Llama-3.1-8B-Instruct",
                "clusters": [
                    {
                        "clusterId": "cluster-a",
                        "clusterName": "athens",
                        "gpuType": "H200_141GB",
                        "cacheSyncedAt": "2026-06-01T10:15:00Z",
                    },
                    {
                        "clusterId": "cluster-b",
                        "clusterName": "berlin",
                        "gpuType": "H100_80GB",
                        "cacheSyncedAt": "2026-06-02T08:00:00Z",
                    },
                ],
            },
            {
                "name": "qwen/qwen3-8b",
                "clusters": [
                    {
                        "clusterId": "cluster-a",
                        "clusterName": "athens",
                        "gpuType": "H200_141GB",
                        "cacheSyncedAt": "2026-06-01T10:15:00Z",
                    }
                ],
            },
        ]
    }


def _mock_get_factory(
    calls: list[str],
    *,
    fft_payload: dict[str, Any] | None = None,
):
    """Mock APIClient.get for the models command. Returns an empty model
    list unless ``fft_payload`` is given; any other endpoint (notably the
    retired shared-LoRA ``/rft/models``) fails the test."""

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        calls.append(endpoint)
        if endpoint == "/training/available-fft-models":
            return fft_payload if fft_payload is not None else {"models": []}
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    return mock_get


def test_model_name_sort_key_orders_parameter_counts_numerically() -> None:
    models = [
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-4B-Thinking-2507",
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-122B-A10B",
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-35B-A3B",
        "Qwen/Qwen3.5-397B-A17B",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]

    assert sorted(models, key=_model_name_sort_key) == [
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-4B-Thinking-2507",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-35B-A3B",
        "Qwen/Qwen3.5-122B-A10B",
        "Qwen/Qwen3.5-397B-A17B",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    ]


def test_model_name_sort_key_handles_active_params_case_insensitively() -> None:
    models = [
        "org/model-30B-A10b",
        "org/model-30b-a3B",
        "org/model-30B",
    ]

    assert sorted(models, key=_model_name_sort_key) == [
        "org/model-30b-a3B",
        "org/model-30B-A10b",
        "org/model-30B",
    ]


def test_models_command_renders_fft_section_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory(calls, fft_payload=_fft_models_payload()),
    )

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "LoRA" not in plain
    assert "pre-cached" in plain
    assert "meta-llama/Llama-3.1-8B-Instruct" in plain
    # Model cached on two clusters → two GPU types collapse into the row.
    assert "H100_80GB" in plain
    assert "H200_141GB" in plain
    # Cluster names are intentionally not rendered in the table; users
    # dispatch by gpu_type, not by cluster.
    assert "athens" not in plain
    assert "berlin" not in plain
    # Only the dedicated discovery endpoint is hit; shared LoRA is retired.
    assert calls == ["/training/available-fft-models"]


def test_models_json_output_includes_available_fft_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory([], fft_payload=_fft_models_payload()),
    )

    result = CliRunner().invoke(app, ["train", "models", "--output", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "models" not in data
    fft = data["available_fft_models"]
    assert [m["name"] for m in fft] == [
        "meta-llama/Llama-3.1-8B-Instruct",
        "qwen/qwen3-8b",
    ]
    first = fft[0]
    assert [c["cluster_name"] for c in first["clusters"]] == ["athens", "berlin"]
    assert first["clusters"][0]["gpu_type"] == "H200_141GB"
    # cache_synced_at is intentionally omitted from CLI output.
    assert "cache_synced_at" not in first["clusters"][0]


def test_models_json_always_includes_fft_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scripts consume `.available_fft_models[]`, so the key is present even
    when the endpoint returned zero models."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _mock_get_factory([]))

    result = CliRunner().invoke(app, ["train", "models", "--output", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"available_fft_models": []}


def test_models_json_fft_only_always_includes_fft_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--fft-only is a deprecated no-op kept so existing scripts keep
    working; its JSON matches the default."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _mock_get_factory([]))

    result = CliRunner().invoke(app, ["train", "models", "--fft-only", "--output", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"available_fft_models": []}


def test_models_json_fft_only_with_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory([], fft_payload=_fft_models_payload()),
    )

    result = CliRunner().invoke(app, ["train", "models", "--fft-only", "--output", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "models" not in data
    assert [m["name"] for m in data["available_fft_models"]] == [
        "meta-llama/Llama-3.1-8B-Instruct",
        "qwen/qwen3-8b",
    ]


def test_models_command_survives_fft_endpoint_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend without the discovery endpoint gets the neutral empty
    state, not a crash."""

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if endpoint == "/training/available-fft-models":
            raise NotFoundError("HTTP 404: available-fft-models not deployed on this backend")
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    monkeypatch.setattr("prime_cli.core.APIClient.get", mock_get)

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert "pre-cached" not in plain


def test_models_fft_only_renders_like_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory(calls, fft_payload=_fft_models_payload()),
    )

    result = CliRunner().invoke(app, ["train", "models", "--fft-only"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "pre-cached" in plain
    assert "meta-llama/Llama-3.1-8B-Instruct" in plain
    assert calls == ["/training/available-fft-models"]


def test_list_available_fft_models_returns_empty_on_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API client method swallows 404 so `prime train models` renders the
    empty state on backends that haven't shipped the endpoint yet."""
    from prime_cli.api.training import HostedTrainingClient
    from prime_cli.core import APIClient

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotFoundError("HTTP 404: not found")

    monkeypatch.setattr("prime_cli.core.APIClient.get", mock_get)
    client = HostedTrainingClient(APIClient())
    assert client.list_available_fft_models(team_id=None) == []


def test_list_available_fft_models_propagates_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auth failures must not be silently converted to an empty list —
    otherwise `prime train models` on an expired key would exit 0 with a
    misleading 'No models available' message."""
    from prime_cli.api.training import HostedTrainingClient
    from prime_cli.core import APIClient
    from prime_cli.core.client import UnauthorizedError

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise UnauthorizedError("API key unauthorized.")

    monkeypatch.setattr("prime_cli.core.APIClient.get", mock_get)
    client = HostedTrainingClient(APIClient())
    with pytest.raises(UnauthorizedError):
        client.list_available_fft_models(team_id=None)


@pytest.mark.parametrize("mode", ["default", "fft-only"])
def test_models_surfaces_auth_error(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """The discovery endpoint is the only source, so an auth failure must
    exit non-zero with the auth error, not print the 'no models' fallback."""
    from prime_cli.core.client import UnauthorizedError

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if endpoint == "/training/available-fft-models":
            raise UnauthorizedError("API key unauthorized.")
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    monkeypatch.setattr("prime_cli.core.APIClient.get", mock_get)

    args = ["train", "models"] + (["--fft-only"] if mode == "fft-only" else [])
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})

    assert result.exit_code != 0
    assert "unauthorized" in result.output.lower()
    assert "No models available" not in result.output


def test_list_available_fft_models_converts_pydantic_error_to_apierror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A schema-drifted backend payload must surface as APIError, not raw
    pydantic ValidationError, so the command's `except APIError` reports
    it cleanly instead of with a traceback."""
    from prime_cli.api.training import HostedTrainingClient
    from prime_cli.core import APIClient, APIError

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        # Missing required "clusters" list, wrong shape on "name".
        return {"models": [{"name": 12345, "clusters": "not-a-list"}]}

    monkeypatch.setattr("prime_cli.core.APIClient.get", mock_get)
    client = HostedTrainingClient(APIClient())
    with pytest.raises(APIError):
        client.list_available_fft_models(team_id=None)


def test_models_command_reports_fft_schema_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: an unparseable discovery payload exits non-zero with an
    error rather than an unhandled traceback."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory([], fft_payload={"models": [{"name": 12345, "clusters": "x"}]}),
    )

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 1
    assert "Error" in result.output
    assert "Traceback" not in result.output


def test_models_command_shows_empty_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing to list: the fallback banner surfaces so the user isn't left
    with a completely blank command output."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _mock_get_factory([]))

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training" in plain
    assert "pre-cached" not in plain


# --- on-demand beta enrollment (three-state) ------------------------------
#
# `onDemandBetaAccess` is tri-state: explicit False is a denial, explicit
# True is enrollment, and absent (older backend, 404, or a failed fetch) is
# *no signal*. Only an explicit False may ask the user to request access —
# an unavailable endpoint is not evidence the account lacks beta access.

_ACCESS_INSTRUCTION = "Contact Prime support to request access."


def _on_demand_entry(
    gpu_type: str = "H100_80GB",
    price: float = 2.0,
    *,
    available_now: bool = True,
    discount_label: str | None = None,
    is_beta: bool = False,
) -> dict[str, Any]:
    """One camelCase backend row of the discovery `onDemand` list."""
    entry: dict[str, Any] = {
        "gpuType": gpu_type,
        "pricePerGpuHour": price,
        "availableNow": available_now,
        "isBeta": is_beta,
    }
    if discount_label is not None:
        entry["discountLabel"] = discount_label
    return entry


def _discovery_mock(fft_payload: dict[str, Any] | Exception):
    """mock_get serving `fft_payload` (a payload or an exception to raise)
    for the discovery endpoint."""

    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if endpoint == "/training/available-fft-models":
            if isinstance(fft_payload, Exception):
                raise fft_payload
            return fft_payload
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    return mock_get


def test_models_default_unknown_enrollment_stays_neutral(monkeypatch: pytest.MonkeyPatch) -> None:
    """Field omitted (older backend): the empty state must not imply a
    beta denial — keep the legacy neutral fallback."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock({"models": []}))

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert _ACCESS_INSTRUCTION not in plain


def test_models_default_explicit_false_directs_to_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _discovery_mock({"models": [], "onDemandBetaAccess": False}),
    )

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert _ACCESS_INSTRUCTION in plain


def test_models_default_explicit_true_reports_missing_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enrolled but empty: no denial, no missing-endpoint blame."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _discovery_mock({"models": [], "onDemandBetaAccess": True}),
    )

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert "No on-demand capacity is currently listed." in plain
    assert _ACCESS_INSTRUCTION not in plain
    assert "endpoint" not in plain


def test_models_fft_only_explicit_false_directs_to_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _discovery_mock({"models": [], "onDemandBetaAccess": False}),
    )

    result = CliRunner().invoke(app, ["train", "models", "--fft-only"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert _ACCESS_INSTRUCTION in plain


def test_models_fft_only_explicit_true_reports_missing_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _discovery_mock({"models": [], "onDemandBetaAccess": True}),
    )

    result = CliRunner().invoke(app, ["train", "models", "--fft-only"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert "No on-demand capacity is currently listed." in plain
    assert _ACCESS_INSTRUCTION not in plain
    assert "endpoint" not in plain


def test_models_fft_only_unknown_keeps_legacy_wording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--fft-only on an older backend: the pre-on-demand neutral wording,
    never a guessed enrollment denial."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock({"models": []}))

    result = CliRunner().invoke(app, ["train", "models", "--fft-only"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert "warm model cache" in plain
    assert _ACCESS_INSTRUCTION not in plain


def test_models_default_404_does_not_imply_missing_beta_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 404 on the discovery endpoint says the endpoint is absent, not
    that the account lacks enrollment."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get", _discovery_mock(NotFoundError("HTTP 404: not found"))
    )

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert _ACCESS_INSTRUCTION not in plain


def test_models_default_schema_drift_does_not_imply_missing_beta_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed success: the payload explicitly says access is true, but
    the missing required price field makes parsing fail. The error must
    not surface as a denial."""
    malformed = {
        "models": [],
        "onDemand": [{"gpuType": "H100_80GB"}],
        "onDemandBetaAccess": True,
    }
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(malformed))

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 1
    assert _ACCESS_INSTRUCTION not in strip_ansi(result.output)


def test_models_fft_only_404_still_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """--fft-only on a backend without the endpoint: the 404 is
    intentionally tolerated (empty response, unknown enrollment), so the
    command exits 0 with the neutral empty message."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get", _discovery_mock(NotFoundError("HTTP 404: not found"))
    )

    result = CliRunner().invoke(app, ["train", "models", "--fft-only"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." in plain
    assert _ACCESS_INSTRUCTION not in plain


@pytest.mark.parametrize("mode", ["default", "fft-only"])
def test_models_server_error_exits_nonzero(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """With no LoRA section to fall back on, a server error must exit
    non-zero instead of printing an empty-table message."""
    from prime_cli.core.client import APIError

    monkeypatch.setattr(
        "prime_cli.core.APIClient.get", _discovery_mock(APIError("HTTP 500: server failure"))
    )

    args = ["train", "models"] + (["--fft-only"] if mode == "fft-only" else [])
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})

    assert result.exit_code != 0
    assert "HTTP 500" in result.output
    assert _ACCESS_INSTRUCTION not in result.output


def test_get_available_fft_404_carries_unknown_enrollment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client's 404 fallback must carry unknown (None) enrollment —
    not a False that reads as a denial downstream."""
    from prime_cli.api.training import HostedTrainingClient
    from prime_cli.core import APIClient

    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(NotFoundError("404")))
    response = HostedTrainingClient(APIClient()).get_available_fft()
    assert response.models == []
    assert response.on_demand == []
    assert response.on_demand_beta_access is None


# --- enrollment flag in JSON output ----------------------------------------


@pytest.mark.parametrize("beta_access", [False, True], ids=["false", "true"])
@pytest.mark.parametrize("mode", ["default", "fft-only"])
def test_models_json_retains_known_enrollment(
    monkeypatch: pytest.MonkeyPatch, mode: str, beta_access: bool
) -> None:
    """Known enrollment values survive in both JSON modes; scripts reading
    the flag get real data, not a dropped field."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _discovery_mock({"models": [], "onDemandBetaAccess": beta_access}),
    )

    args = ["train", "models"]
    if mode == "fft-only":
        args.append("--fft-only")
    result = CliRunner().invoke(app, [*args, "--output", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["on_demand_beta_access"] is beta_access


@pytest.mark.parametrize("mode", ["default", "fft-only"])
def test_models_json_omits_unknown_enrollment(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Unknown enrollment is omitted (not null, not false) so old-backend
    JSON stays byte-compatible."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock({"models": []}))

    args = ["train", "models"]
    if mode == "fft-only":
        args.append("--fft-only")
    result = CliRunner().invoke(app, [*args, "--output", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "on_demand_beta_access" not in data


@pytest.mark.parametrize("mode", ["default", "fft-only"])
def test_models_json_retains_on_demand_rows(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Populated on-demand rows survive both JSON modes with their
    snake_case keys."""
    fft_payload = {
        "models": [],
        "onDemand": [_on_demand_entry(price=2.5, available_now=False)],
        "onDemandBetaAccess": True,
    }
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(fft_payload))

    args = ["train", "models"]
    if mode == "fft-only":
        args.append("--fft-only")
    result = CliRunner().invoke(app, [*args, "--output", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["on_demand"] == [
        {
            "gpu_type": "H100_80GB",
            "price_per_gpu_hour": 2.5,
            "discount_label": None,
            "available_now": False,
            "is_beta": False,
            "at_capacity": False,
        }
    ]


# --- models only: no GPU or cluster tables ---------------------------------

_OWNED_PAYLOAD = {
    **_fft_models_payload(),
    "onDemand": [
        _on_demand_entry("B200_180GB", 5.0),
        {**_on_demand_entry("H200_141GB", 3.0), "ownedType": True},
        {**_on_demand_entry("GB200_186GB", 6.0, available_now=False), "atCapacity": True},
    ],
    "clusters": [
        {"clusterId": "cluster-a", "clusterName": "athens", "gpuType": "H200_141GB"},
        {
            "clusterId": "od-h200",
            "clusterName": "pool-h200",
            "gpuType": "H200_141GB",
            "onDemand": True,
            "ownedType": True,
        },
    ],
}


def test_models_table_lists_models_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rates, availability and clusters belong to `prime train gpus`."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(_OWNED_PAYLOAD))

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "meta-llama/Llama-3.1-8B-Instruct" in plain
    for absent in (
        "On-Demand",
        "$5.00",
        "Clusters",
        "cluster-a",
        "od-h200",
        "--cluster-id",
        "--on-demand",
        "Request dedicated capacity",
        "prime train gpus",
    ):
        assert absent not in plain, absent


def test_models_with_only_on_demand_capacity_says_nothing_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No warm model cache, but on-demand capacity exists: no 'No models
    available' banner, and no on-demand table either."""
    payload = {"models": [], "onDemand": [_on_demand_entry()]}
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(payload))

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No models available for Hosted Training." not in plain
    assert "No models are pre-cached for Hosted Training right now." in plain
    assert "On-demand runs download an uncached model when they start." in plain
    assert "H100_80GB" not in plain


def test_models_table_escapes_model_names(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"models": [{"name": "org/[bold]m[/bold]", "clusters": []}]}
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(payload))

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert "org/[bold]m[/bold]" in strip_ansi(result.output)


def test_models_requests_owned_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """The JSON keeps the owned-type rates it always carried."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get", _recording_discovery_mock({"models": []}, seen)
    )

    result = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert seen and seen[0].get("includeOwnedTypes") == "true"


def _recording_discovery_mock(payload: dict[str, Any], seen: list[dict[str, Any]]):
    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert endpoint == "/training/available-fft-models"
        seen.append(dict(params or {}))
        return payload

    return mock_get


# --- models JSON stays backward compatible ---------------------------------


def test_models_json_carries_at_capacity_sorted_last(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [
        {**_on_demand_entry("B200_180GB", 5.0), "atCapacity": True},
        _on_demand_entry("H100_80GB", 2.0),
    ]
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get", _discovery_mock({"models": [], "onDemand": entries})
    )

    result = CliRunner().invoke(app, ["train", "models", "--output", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [(o["gpu_type"], o["at_capacity"]) for o in data["on_demand"]] == [
        ("H100_80GB", False),
        ("B200_180GB", True),
    ]


def test_models_json_lists_only_dedicated_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    """On-demand pool clusters (older backends) and ID-less entries are
    never offered for pinning; owned_type is dropped with them."""
    payload = {
        "models": [],
        "clusters": [
            {
                "clusterId": "od-1",
                "clusterName": "shared",
                "gpuType": "B200_180GB",
                "onDemand": True,
            },
            {"clusterId": "", "clusterName": "", "gpuType": "H100_80GB"},
            {"clusterId": "cluster-a", "clusterName": "athens", "gpuType": "H200_141GB"},
        ],
    }
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(payload))

    result = CliRunner().invoke(app, ["train", "models", "-o", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["clusters"] == [
        {
            "cluster_id": "cluster-a",
            "cluster_name": "athens",
            "gpu_type": "H200_141GB",
            "on_demand": False,
        }
    ]


@pytest.mark.parametrize("payload", [{"models": []}, {"models": [], "clusters": None}])
def test_models_json_without_clusters_field_keeps_old_output(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    """Older backends omit `clusters`: no key in JSON."""
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(payload))

    result = CliRunner().invoke(app, ["train", "models", "-o", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"available_fft_models": []}


def test_models_json_keeps_an_empty_cluster_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit empty list (nothing pin-able) is data, unlike an omitted field."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get", _discovery_mock({"models": [], "clusters": []})
    )

    result = CliRunner().invoke(app, ["train", "models", "-o", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["clusters"] == []


def test_models_json_carries_owned_type_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(_OWNED_PAYLOAD))

    result = CliRunner().invoke(app, ["train", "models", "-o", "json"])

    assert result.exit_code == 0, result.output
    body = json.loads(result.output)
    assert [o.get("owned_type") for o in body["on_demand"]] == [None, True, None]
    assert all("owned_type" not in c for c in body["clusters"])


# --- anonymous shared-pool entries (ENG-9378) --------------------------------


def test_models_parse_anonymous_pool_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pool cache entries carry empty or null cluster IDs and names plus
    `onDemand`; the table shows their GPU type, the JSON flags them."""
    payload = {
        "models": [
            {
                "name": "qwen/qwen3-8b",
                "clusters": [
                    {"clusterId": "", "clusterName": "", "gpuType": "H100_80GB", "onDemand": True},
                    {"clusterId": None, "gpuType": "B200_180GB", "onDemand": True},
                    {"clusterId": "cluster-a", "clusterName": "athens", "gpuType": "H200_141GB"},
                ],
            }
        ]
    }
    monkeypatch.setattr("prime_cli.core.APIClient.get", _discovery_mock(payload))

    table = CliRunner().invoke(app, ["train", "models"], env={"COLUMNS": "200"})
    as_json = CliRunner().invoke(app, ["train", "models", "-o", "json"])

    assert table.exit_code == 0, table.output
    assert "B200_180GB, H100_80GB, H200_141GB" in strip_ansi(table.output)
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["available_fft_models"][0]["clusters"] == [
        {"cluster_id": "", "cluster_name": "", "gpu_type": "H100_80GB", "on_demand": True},
        {"cluster_id": "", "cluster_name": "", "gpu_type": "B200_180GB", "on_demand": True},
        {"cluster_id": "cluster-a", "cluster_name": "athens", "gpu_type": "H200_141GB"},
    ]


@pytest.mark.parametrize(
    ("entry", "pinnable"),
    [
        ({"clusterId": "cluster-a", "clusterName": "athens", "gpuType": "H200_141GB"}, True),
        ({"clusterId": "cluster-a", "gpuType": "H200_141GB"}, True),
        ({"clusterId": "cluster-a", "clusterName": None, "gpuType": None}, True),
        ({"clusterId": "", "clusterName": "athens"}, False),
        ({"clusterId": None, "clusterName": "athens"}, False),
        ({"clusterName": "athens"}, False),
        ({"clusterId": "od-1", "onDemand": True}, False),
    ],
)
def test_pinnable_cluster_tolerates_missing_fields(entry: dict[str, Any], pinnable: bool) -> None:
    from prime_cli.api.training import PinnableCluster

    assert PinnableCluster.model_validate(entry).is_pinnable is pinnable

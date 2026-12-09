"""Tests for `prime train gpus`.

The list is what a user copies into `--gpu-type`, so it spans both
placement paths the backend dispatches on: reserved capacity for types
the caller owns, the billed shared pool for everything else. It also
carries what is needed to pick one — on-demand rates and availability
from the discovery endpoint — and the team's dedicated clusters
`--cluster-id` can pin, so it never sends the user to another command.
"""

import json
import re
from typing import Any

import pytest
from prime_cli.core.client import APIError, NotFoundError, UnauthorizedError
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from typer.testing import CliRunner

GPU_TYPES_ENDPOINT = "/training/available-gpu-types"
DISCOVERY_ENDPOINT = "/training/available-fft-models"

# The URL follows the configured frontend (PRIME_FRONTEND_URL, set below),
# so staging and dev point at their own Request Compute page.
_QUOTES_URL = "https://frontend.test/dashboard/quotes"
_CAPACITY_HINT = "Need a GPU type that's at capacity? Request dedicated capacity"
_OWNED_NOTE = "Rows marked (--on-demand) are GPU types your team also reserves"
_OSC8 = re.compile(r"\x1b\]8;[^;]*;([^\x1b]*)\x1b\\")
_ITALIC = re.compile(r"\x1b\[(?:[0-9;]*;)?3(?:;[0-9;]*)?m")


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("PRIME_FRONTEND_URL", "https://frontend.test/")


def _on_demand_entry(
    gpu_type: str = "H100_80GB",
    price: float = 2.0,
    *,
    available_now: bool = True,
    discount_label: str | None = None,
    is_beta: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    """One camelCase backend row of the discovery `onDemand` list."""
    entry: dict[str, Any] = {
        "gpuType": gpu_type,
        "pricePerGpuHour": price,
        "availableNow": available_now,
        "isBeta": is_beta,
        **extra,
    }
    if discount_label is not None:
        entry["discountLabel"] = discount_label
    return entry


def _mock_get_factory(
    gpu_types: dict[str, Any] | Exception,
    discovery: dict[str, Any] | Exception | None = None,
    seen: list[tuple[str, dict[str, Any]]] | None = None,
):
    def mock_get(self: Any, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if seen is not None:
            seen.append((endpoint, dict(params or {})))
        payload: Any
        if endpoint == GPU_TYPES_ENDPOINT:
            payload = gpu_types
        elif endpoint == DISCOVERY_ENDPOINT:
            payload = {"models": []} if discovery is None else discovery
        else:
            raise AssertionError(f"Unexpected endpoint: {endpoint}")
        if isinstance(payload, Exception):
            raise payload
        return payload

    return mock_get


def _invoke(
    monkeypatch: pytest.MonkeyPatch,
    gpu_types: dict[str, Any] | Exception,
    discovery: dict[str, Any] | Exception | None = None,
    *args: str,
    columns: str = "200",
):
    monkeypatch.setattr("prime_cli.core.APIClient.get", _mock_get_factory(gpu_types, discovery))
    return CliRunner().invoke(app, ["train", "gpus", *args], env={"COLUMNS": columns})


def _row(plain: str, *needles: str) -> str:
    (match,) = [ln for ln in plain.splitlines() if all(n in ln for n in needles)]
    return match


def _force_color_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """rl.py builds its console at import, before CliRunner's env applies."""
    from prime_cli.utils import get_console

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        "prime_cli.commands.rl.console",
        get_console(force_terminal=True, color_system="standard", width=120),
    )


# --- GPU types table ---------------------------------------------------------


def test_gpus_shows_rates_and_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rates come with the GPU types; no pointer to another command."""
    result = _invoke(
        monkeypatch,
        {
            "gpuTypes": ["H100_80GB", "H200_141GB", "RTX_PRO_6000B_96GB"],
            "onDemandGpuTypes": ["H100_80GB", "RTX_PRO_6000B_96GB"],
        },
        {
            "models": [],
            "onDemand": [
                _on_demand_entry("H100_80GB", 2.0, available_now=True),
                _on_demand_entry("RTX_PRO_6000B_96GB", 1.25, available_now=False),
            ],
        },
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "GPU Types" in plain
    assert all(s in _row(plain, "H100_80GB") for s in ("On-demand", "$2.00", "Available"))
    assert all(s in _row(plain, "RTX_PRO_6000B_96GB") for s in ("On-demand", "$1.25", "Busy"))
    # A reserved type is already paid for and must not read as an hourly charge.
    reserved = _row(plain, "H200_141GB")
    assert "Reserved" in reserved
    assert "$" not in reserved
    assert "prime train models" not in plain
    assert "Rates:" not in plain
    normalized = " ".join(plain.split())
    assert "Choose one with `prime train <config> --gpu-type <type>`." in normalized


def test_gpus_requests_owned_types_for_the_active_team(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setenv("PRIME_TEAM_ID", "team-1")
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory({"gpuTypes": ["H100_80GB"]}, seen=seen),
    )

    result = CliRunner().invoke(app, ["train", "gpus"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    params = dict(seen)
    assert params[GPU_TYPES_ENDPOINT].get("team_id") == "team-1"
    assert params[DISCOVERY_ENDPOINT].get("team_id") == "team-1"
    assert params[DISCOVERY_ENDPOINT].get("includeOwnedTypes") == "true"


def test_reserved_only_listing_mentions_no_billing(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _invoke(monkeypatch, {"gpuTypes": ["H200_141GB"], "onDemandGpuTypes": []})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "Reserved" in _row(plain, "H200_141GB")
    assert "On-demand" not in plain
    assert "$" not in _row(plain, "H200_141GB")
    assert "not billed per GPU-hour" in " ".join(plain.split())


def test_missing_on_demand_field_degrades_to_reserved_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend predating `onDemandGpuTypes` must not break the command."""
    result = _invoke(monkeypatch, {"gpuTypes": ["H200_141GB"]})

    assert result.exit_code == 0, result.output
    assert "H200_141GB" in strip_ansi(result.output)


def test_owned_type_gets_a_reserved_and_an_on_demand_row(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["B200_180GB", "H200_141GB"], "onDemandGpuTypes": ["B200_180GB"]},
        {
            "models": [],
            "onDemand": [
                _on_demand_entry("B200_180GB", 5.0),
                _on_demand_entry("H200_141GB", 3.0, ownedType=True),
            ],
        },
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "Reserved" in _row(plain, "H200_141GB", "Reserved")
    assert "(--on-demand)" in _row(plain, "H200_141GB", "$3.00")
    assert "(--on-demand)" not in _row(plain, "B200_180GB")
    assert sum(_OWNED_NOTE in ln for ln in plain.splitlines()) == 1


def test_without_owned_types_there_is_no_owned_note(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["B200_180GB"], "onDemandGpuTypes": ["B200_180GB"]},
        {"models": [], "onDemand": [_on_demand_entry("B200_180GB", 5.0)]},
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "(--on-demand)" not in plain
    assert _OWNED_NOTE not in plain


def test_empty_listing_keeps_the_support_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _invoke(monkeypatch, {"gpuTypes": [], "onDemandGpuTypes": []})

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "No GPU types available" in plain
    assert "GPU Types" not in plain
    assert "Dedicated Clusters" not in plain


def test_gpu_types_error_exits_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _invoke(monkeypatch, UnauthorizedError("API key unauthorized."))

    assert result.exit_code == 1
    assert "unauthorized" in result.output.lower()


@pytest.mark.parametrize(
    "error",
    [APIError("HTTP 500: server failure"), NotFoundError("HTTP 404: not found")],
    ids=["server-error", "not-deployed"],
)
def test_discovery_failure_still_lists_gpu_types(
    monkeypatch: pytest.MonkeyPatch, error: APIError
) -> None:
    """Without rates the GPU types are still worth listing, with a warning
    that says why the on-demand rows have no rate."""
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H100_80GB", "H200_141GB"], "onDemandGpuTypes": ["H100_80GB"]},
        error,
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    on_demand = _row(plain, "H100_80GB")
    assert "On-demand" in on_demand
    assert "$" not in on_demand
    assert "Reserved" in _row(plain, "H200_141GB")
    assert "could not load on-demand rates" in plain
    assert "Dedicated Clusters" not in plain


# --- on-demand rows: availability, rates, notes ------------------------------


def test_availability_is_a_capacity_hint_not_a_start_promise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Available/Busy with a queue caveat — never a `Starts: now` promise the
    endpoint cannot make: discovery only sees pool headroom, not the run's
    GPU count or topology."""
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H100_80GB", "H200_141GB"], "onDemandGpuTypes": ["H100_80GB", "H200_141GB"]},
        {
            "models": [],
            "onDemand": [
                _on_demand_entry("H100_80GB", 2.0, available_now=True),
                _on_demand_entry("H200_141GB", 3.0, available_now=False),
            ],
        },
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "Starts" not in plain
    assert "queued" not in plain
    normalized = " ".join(plain.split())
    assert "Runs may queue depending on GPU count and topology." in normalized
    assert (
        "On-demand rates are fixed at dispatch and billed per GPU-hour from pod ready, "
        "prorated per second."
    ) in normalized
    assert "fixed when the run starts" not in normalized


def test_on_demand_type_missing_from_gpu_types_is_still_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An at-capacity type is priced but cannot be dispatched to, so the
    GPU types endpoint may leave it out; it is still shown as at capacity."""
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H100_80GB"], "onDemandGpuTypes": ["H100_80GB"]},
        {
            "models": [],
            "onDemand": [
                _on_demand_entry("H100_80GB", 2.0),
                _on_demand_entry("B200_180GB", 5.0, available_now=False, atCapacity=True),
            ],
        },
    )

    assert result.exit_code == 0, result.output
    row = _row(strip_ansi(result.output), "B200_180GB")
    assert "$5.00" in row
    assert "At capacity" in row


def test_rows_are_reserved_then_sellable_then_at_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _invoke(
        monkeypatch,
        {
            "gpuTypes": ["B200_180GB", "GB200_186GB", "H100_80GB", "H200_141GB", "L40S_48GB"],
            "onDemandGpuTypes": ["B200_180GB", "GB200_186GB", "H100_80GB", "H200_141GB"],
        },
        {
            "models": [],
            "onDemand": [
                _on_demand_entry("B200_180GB", 5.0, available_now=False, atCapacity=True),
                _on_demand_entry("H100_80GB", 2.0, available_now=True),
                _on_demand_entry("GB200_186GB", 6.0, available_now=False, atCapacity=True),
                _on_demand_entry("H200_141GB", 3.0, available_now=False),
            ],
        },
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    gpus = ("L40S_48GB", "B200_180GB", "H100_80GB", "GB200_186GB", "H200_141GB")
    order = [gpu for ln in plain.splitlines() for gpu in gpus if gpu in ln]
    assert order == ["L40S_48GB", "H100_80GB", "H200_141GB", "B200_180GB", "GB200_186GB"]
    assert "At capacity" in _row(plain, "B200_180GB")
    assert "At capacity" in _row(plain, "GB200_186GB")
    assert "Available" in _row(plain, "H100_80GB")
    assert "Busy" in _row(plain, "H200_141GB")
    # Priced types keep their rate even with no inventory.
    assert "$5.00" in _row(plain, "B200_180GB")
    assert " ".join(plain.split()).count(_CAPACITY_HINT) == 1
    assert "support@" not in plain


@pytest.mark.parametrize(
    ("flags", "label", "absent"),
    [
        ({"availableNow": False, "atCapacity": True}, "At capacity", ("Available", "Busy")),
        ({"availableNow": False, "atCapacity": False}, "Busy", ("Available", "At capacity")),
        ({"availableNow": True, "atCapacity": False}, "Available", ("Busy", "At capacity")),
    ],
    ids=["at-capacity", "busy", "available"],
)
def test_platform_capacity_states_render_one_label(
    monkeypatch: pytest.MonkeyPatch, flags: dict[str, bool], label: str, absent: tuple[str, ...]
) -> None:
    """The platform contract: atCapacity always pairs with availableNow
    false, and only atCapacity reads as "At capacity"; a busy pool keeps
    the queue label."""
    entry = {"gpuType": "B300_262GB", "pricePerGpuHour": 9.0, "isBeta": False, **flags}
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["B300_262GB"], "onDemandGpuTypes": ["B300_262GB"]},
        {"models": [], "onDemand": [entry]},
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    row = _row(plain, "B300_262GB")
    assert label in row
    assert not any(other in row for other in absent)
    assert (_CAPACITY_HINT in " ".join(plain.split())) is (label == "At capacity")


@pytest.mark.parametrize("is_beta", [False, True], ids=["stable", "beta"])
def test_beta_badge_follows_is_beta(monkeypatch: pytest.MonkeyPatch, is_beta: bool) -> None:
    """The (beta) badge is server-driven so it retires without a CLI release."""
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H100_80GB"], "onDemandGpuTypes": ["H100_80GB"]},
        {"models": [], "onDemand": [_on_demand_entry(is_beta=is_beta)]},
    )

    assert result.exit_code == 0, result.output
    row = _row(strip_ansi(result.output), "H100_80GB")
    assert ("On-demand (beta)" in row) is is_beta


def test_promo_label_markup_renders_literally(monkeypatch: pytest.MonkeyPatch) -> None:
    """A backend-supplied string must never style or inject console markup."""
    label = "[bold magenta]launch deal[/bold magenta]"
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H100_80GB"], "onDemandGpuTypes": ["H100_80GB"]},
        {"models": [], "onDemand": [_on_demand_entry(discount_label=label)]},
        columns="400",
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert " ".join(plain.split()).count(" ".join(label.split())) == 1


def test_footer_notes_are_dim_and_not_wrapped_to_table_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notes print under the table at console width, not as a caption that
    Rich wraps to the (narrower) table width and styles italic."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory(
            {"gpuTypes": ["H100_80GB"], "onDemandGpuTypes": ["H100_80GB"]},
            {
                "models": [],
                "onDemand": [
                    _on_demand_entry("H100_80GB", 2.0),
                    _on_demand_entry("B200_180GB", 5.0, available_now=False, atCapacity=True),
                ],
            },
        ),
    )
    _force_color_console(monkeypatch)

    result = CliRunner().invoke(app, ["train", "gpus"])

    assert result.exit_code == 0, result.output
    raw_lines = _OSC8.sub("", result.output).splitlines()
    lines = [strip_ansi(ln).rstrip() for ln in raw_lines]
    for note in (
        "On-demand rates are fixed at dispatch and billed per GPU-hour from pod ready, "
        "prorated per second.",
        "Runs may queue depending on GPU count and topology.",
        _CAPACITY_HINT,
    ):
        raw = raw_lines[lines.index(note)]
        assert raw.startswith("\x1b[2m"), repr(raw)
        assert not _ITALIC.search(raw), repr(raw)


def test_capacity_hint_links_request_compute_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """The link text is an underlined OSC 8 hyperlink to the configured
    frontend's Request Compute page; no raw URL or support email is printed."""
    monkeypatch.setattr(
        "prime_cli.core.APIClient.get",
        _mock_get_factory(
            {"gpuTypes": [], "onDemandGpuTypes": []},
            {
                "models": [],
                "onDemand": [
                    _on_demand_entry("B200_180GB", 5.0, available_now=False, atCapacity=True)
                ],
            },
        ),
    )
    _force_color_console(monkeypatch)

    result = CliRunner().invoke(app, ["train", "gpus"])

    assert result.exit_code == 0, result.output
    assert [t for t in _OSC8.findall(result.output) if t] == [_QUOTES_URL]
    assert "\x1b[2;4mRequest dedicated capacity" in result.output
    visible = strip_ansi(_OSC8.sub("", result.output))
    assert _QUOTES_URL not in visible
    assert "support@" not in result.output


@pytest.mark.parametrize("key", ["atCapacity", "at_capacity"])
def test_at_capacity_parses_both_casings(key: str) -> None:
    from prime_cli.api.training import OnDemandGpuTypeAvailability

    entry = OnDemandGpuTypeAvailability.model_validate({**_on_demand_entry(), key: True})
    assert entry.at_capacity is True


@pytest.mark.parametrize("payload", [{}, {"atCapacity": None}], ids=["absent", "null"])
def test_missing_at_capacity_means_available(payload: dict[str, Any]) -> None:
    from prime_cli.api.training import OnDemandGpuTypeAvailability

    entry = OnDemandGpuTypeAvailability.model_validate({**_on_demand_entry(), **payload})
    assert entry.at_capacity is False


# --- dedicated clusters ------------------------------------------------------

_CLUSTERS = [
    {"clusterId": "cluster-b", "clusterName": "berlin", "gpuType": "H200_141GB"},
    {"clusterId": "cluster-a", "clusterName": "athens", "gpuType": "B200_180GB", "onDemand": False},
]


def test_dedicated_clusters_are_listed_under_the_gpu_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["B200_180GB", "H200_141GB"], "onDemandGpuTypes": []},
        {"models": [], "clusters": _CLUSTERS},
    )

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert plain.index("GPU Types") < plain.index("Dedicated Clusters")
    rows = [ln for ln in plain.splitlines() if "│ cluster-" in ln]
    assert len(rows) == 2
    assert all(s in rows[0] for s in ("cluster-a", "athens", "B200_180GB"))
    assert all(s in rows[1] for s in ("cluster-b", "berlin", "H200_141GB"))
    normalized = " ".join(plain.split())
    assert "Pin a run to one with `prime train <config> --cluster-id <id>`." in normalized
    assert "Only your team's dedicated clusters can be pinned." in normalized


def test_on_demand_pool_clusters_are_never_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Older backends listed shared pool clusters as pinnable; they can't be
    pinned, so neither the table nor the JSON shows them."""
    clusters = [
        *_CLUSTERS[:1],
        {"clusterId": "od-1", "clusterName": "pool-1", "gpuType": "H100_80GB", "onDemand": True},
        {
            "clusterId": "od-2",
            "clusterName": "pool-2",
            "gpuType": "H200_141GB",
            "onDemand": True,
            "ownedType": True,
        },
    ]
    gpu_types = {"gpuTypes": ["H100_80GB", "H200_141GB"], "onDemandGpuTypes": ["H100_80GB"]}
    discovery = {"models": [], "clusters": clusters}

    table = _invoke(monkeypatch, gpu_types, discovery)
    as_json = _invoke(monkeypatch, gpu_types, discovery, "-o", "json")

    assert table.exit_code == 0, table.output
    plain = strip_ansi(table.output)
    assert "cluster-b" in plain
    assert "od-1" not in plain and "pool-1" not in plain
    assert "od-2" not in plain and "pool-2" not in plain
    assert as_json.exit_code == 0, as_json.output
    assert [c["clusterId"] for c in json.loads(as_json.output)["clusters"]] == ["cluster-b"]


@pytest.mark.parametrize(
    "clusters",
    [None, [], [{"clusterId": "od-1", "clusterName": "pool", "onDemand": True}]],
    ids=["omitted", "empty", "pool-only"],
)
def test_cluster_section_is_hidden_when_nothing_is_pinnable(
    monkeypatch: pytest.MonkeyPatch, clusters: list[dict[str, Any]] | None
) -> None:
    discovery: dict[str, Any] = {"models": []}
    if clusters is not None:
        discovery["clusters"] = clusters

    result = _invoke(monkeypatch, {"gpuTypes": ["H100_80GB"]}, discovery)

    assert result.exit_code == 0, result.output
    plain = strip_ansi(result.output)
    assert "Dedicated Clusters" not in plain
    assert "--cluster-id" not in plain


def test_clusters_without_names_or_ids_degrade(monkeypatch: pytest.MonkeyPatch) -> None:
    """An omitted or null name renders as "-"; an entry without an ID
    cannot be pinned, so it is dropped."""
    clusters = [
        {"clusterId": "cluster-a", "gpuType": "H200_141GB"},
        {"clusterId": "cluster-b", "clusterName": None, "gpuType": None},
        {"clusterId": "", "clusterName": "nameless-id", "gpuType": "H200_141GB"},
        {"clusterName": "no-id", "gpuType": "H200_141GB"},
    ]
    gpu_types = {"gpuTypes": ["H200_141GB"]}

    table = _invoke(monkeypatch, gpu_types, {"models": [], "clusters": clusters})
    as_json = _invoke(monkeypatch, gpu_types, {"models": [], "clusters": clusters}, "-o", "json")

    assert table.exit_code == 0, table.output
    plain = strip_ansi(table.output)
    assert "nameless-id" not in plain and "no-id" not in plain
    row_a = _row(plain, "cluster-a")
    assert "H200_141GB" in row_a and "-" in row_a.replace("cluster-a", "")
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["clusters"] == [
        {"clusterId": "cluster-a", "clusterName": "", "gpuType": "H200_141GB"},
        {"clusterId": "cluster-b", "clusterName": "", "gpuType": None},
    ]


def test_cluster_names_are_escaped(monkeypatch: pytest.MonkeyPatch) -> None:
    clusters = [{"clusterId": "cluster-a", "clusterName": "[red]x[/red]", "gpuType": "H200_141GB"}]

    result = _invoke(
        monkeypatch, {"gpuTypes": ["H200_141GB"]}, {"models": [], "clusters": clusters}
    )

    assert result.exit_code == 0, result.output
    assert "[red]x[/red]" in strip_ansi(result.output)


# --- JSON ----------------------------------------------------------------------


def test_json_output_keeps_both_lists_and_adds_rates_and_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gpuTypes` and `onDemandGpuTypes` are unchanged; rates and the
    pinnable clusters are added alongside."""
    result = _invoke(
        monkeypatch,
        {
            "gpuTypes": ["H200_141GB", "RTX_PRO_6000B_96GB"],
            "onDemandGpuTypes": ["RTX_PRO_6000B_96GB"],
        },
        {
            "models": [],
            "onDemand": [
                _on_demand_entry("B200_180GB", 5.0, available_now=False, atCapacity=True),
                _on_demand_entry("RTX_PRO_6000B_96GB", 1.25, discount_label="20% off"),
                _on_demand_entry("H200_141GB", 3.0, ownedType=True),
            ],
            "clusters": [_CLUSTERS[0]],
        },
        "--output",
        "json",
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(strip_ansi(result.output))
    assert payload == {
        "gpuTypes": ["H200_141GB", "RTX_PRO_6000B_96GB"],
        "onDemandGpuTypes": ["RTX_PRO_6000B_96GB"],
        "onDemand": [
            {
                "gpuType": "RTX_PRO_6000B_96GB",
                "pricePerGpuHour": 1.25,
                "discountLabel": "20% off",
                "availableNow": True,
                "isBeta": False,
                "atCapacity": False,
            },
            {
                "gpuType": "H200_141GB",
                "pricePerGpuHour": 3.0,
                "discountLabel": None,
                "availableNow": True,
                "isBeta": False,
                "atCapacity": False,
                "ownedType": True,
            },
            {
                "gpuType": "B200_180GB",
                "pricePerGpuHour": 5.0,
                "discountLabel": None,
                "availableNow": False,
                "isBeta": False,
                "atCapacity": True,
            },
        ],
        "clusters": [{"clusterId": "cluster-b", "clusterName": "berlin", "gpuType": "H200_141GB"}],
    }


def test_json_omits_clusters_on_backends_without_the_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H200_141GB"], "onDemandGpuTypes": []},
        None,
        "-o",
        "json",
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "gpuTypes": ["H200_141GB"],
        "onDemandGpuTypes": [],
        "onDemand": [],
    }


def test_json_keeps_an_empty_cluster_list(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _invoke(
        monkeypatch, {"gpuTypes": ["H100_80GB"]}, {"models": [], "clusters": []}, "-o", "json"
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["clusters"] == []


@pytest.mark.parametrize(
    "error",
    [APIError("HTTP 500: server failure"), NotFoundError("HTTP 404: not found")],
    ids=["server-error", "not-deployed"],
)
def test_json_without_discovery_keeps_the_original_shape(
    monkeypatch: pytest.MonkeyPatch, error: APIError
) -> None:
    """When rates can't be loaded — including a backend without the
    discovery endpoint — the JSON is exactly what it used to be, never an
    empty rate list that reads as "loaded, none listed". The warning goes
    to stderr so stdout stays parseable."""
    result = _invoke(
        monkeypatch,
        {"gpuTypes": ["H200_141GB"], "onDemandGpuTypes": []},
        error,
        "-o",
        "json",
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"gpuTypes": ["H200_141GB"], "onDemandGpuTypes": []}
    assert "could not load on-demand rates" in result.stderr

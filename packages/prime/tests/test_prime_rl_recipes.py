import json
from typing import Any, Dict

import httpx
import pytest
from prime_cli.api.training import HostedTrainingClient, TrainingValidation
from prime_cli.commands.rl import _load_config_stack
from prime_cli.main import app
from prime_cli.utils import prime_rl_recipes
from prime_cli.utils.prime_rl_recipes import PrimeRLSource
from typer.testing import CliRunner

SHA = "a" * 40

FILES: Dict[str, str] = {
    "recipes/m/rl.toml": 'seq_len = 1024\noutput_dir = "/x"\n[slurm]\n[model]\nname = "org/m"\n',
    "recipes/m/gpu/h200.toml": "[deployment]\nnum_train_nodes = 1\n",
    "recipes/multi/rl.toml": "seq_len = 1\n",
    "recipes/multi/gpu/b300.toml": "",
    "recipes/multi/gpu/gb200.toml": "",
    "recipes/odd/rl.toml": "",
    "recipes/odd/gpu/mi300.toml": "",
    "recipes/m/gpu/experimental/b300.toml": "",
    "recipes/data/swe.toml": '[orchestrator]\nbatch_size = 8\n[env_vars]\nHF_HOME = "/h"\n',
    "recipes/data/math.toml": "",
    "recipes/bad/rl.toml": 'env_files = ["secrets.env"]\n',
    "README.md": "",
}


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []

    def fake_get(url: str, **_: object) -> httpx.Response:
        calls.append(url)
        if url.endswith("/releases/latest"):
            return httpx.Response(200, json={"tag_name": "v0.11.0"})
        if url.endswith("/commits/v0.11.0"):
            return httpx.Response(200, text=SHA)
        if "/commits/" in url:
            return httpx.Response(404)
        if "/git/trees/" in url:
            tree = [{"path": p, "type": "blob"} for p in FILES]
            return httpx.Response(200, json={"tree": tree})
        path = url.split(f"/{SHA}/", 1)[1]
        return httpx.Response(200, text=FILES[path])

    monkeypatch.setattr(prime_rl_recipes.httpx, "get", fake_get)
    return calls


def test_lists_recipes(github: list) -> None:
    recipes = {r.model: r for r in PrimeRLSource().recipes()}
    assert set(recipes) == {"m", "multi", "odd", "bad"}
    # Only direct children of gpu/ are overlays.
    assert recipes["m"].gpus == ["h200"]
    assert recipes["multi"].gpu is None
    assert not recipes["multi"].launchable
    assert recipes["m"].gpu_type == "H200_141GB"
    # An overlay with no known hosted GPU type can't be pinned, so it can't launch.
    assert recipes["odd"].gpu == "mi300" and not recipes["odd"].launchable
    assert recipes["m"].data == ["math", "swe"]


def test_recipe_expands_to_stack_and_drops_self_hosted_keys(github: list) -> None:
    merged, label = _load_config_stack(["recipe:m/swe"])
    assert merged == {
        "seq_len": 1024,
        "model": {"name": "org/m"},
        "deployment": {"num_train_nodes": 1},
        "orchestrator": {"batch_size": 8},
        "gpu_type": "H200_141GB",
    }
    assert label == (
        "prime-rl@v0.11.0:recipes/m/rl.toml + prime-rl@v0.11.0:recipes/m/gpu/h200.toml"
        " + prime-rl@v0.11.0:recipes/data/swe.toml"
    )
    # One release, commit and tree lookup for the whole stack.
    assert sum("/releases/latest" in c for c in github) == 1
    assert sum("/commits/" in c for c in github) == 1
    assert sum("/git/trees/" in c for c in github) == 1


def test_local_file_overrides_recipe(github: list, tmp_path) -> None:
    local = tmp_path / "override.toml"
    local.write_text("seq_len = 2048\n")
    merged, _ = _load_config_stack(["recipe:m", str(local)])
    assert merged["seq_len"] == 2048
    assert "orchestrator" not in merged


@pytest.mark.parametrize(
    ("arg", "message"),
    [
        ("recipe:nope", "Unknown recipe 'nope'"),
        ("recipe:m/nope", "Unknown data overlay 'nope'"),
        ("recipe:multi", "several GPU overlays"),
        ("recipe:odd", "no known Hosted Training GPU type"),
        ("recipe:bad", "env files can't come from the prime-rl repo"),
    ],
)
def test_errors(github: list, arg: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _load_config_stack([arg])


@pytest.mark.parametrize(
    "arg", ["recipe:", "recipe:m/", "recipe:/swe", "recipe:m/swe/x", "recipe:m#x"]
)
def test_malformed_spec_fails_before_any_request(github: list, arg: str) -> None:
    with pytest.raises(ValueError, match="expected recipe:<model>"):
        _load_config_stack([arg])
    assert github == []


def test_no_release(github: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prime_rl_recipes.httpx, "get", lambda url, **_: httpx.Response(404))
    with pytest.raises(ValueError, match="has no published release"):
        _load_config_stack(["recipe:m"])


runner = CliRunner()
TEST_ENV = {"PRIME_DISABLE_VERSION_CHECK": "1"}


@pytest.fixture
def dispatched(monkeypatch: pytest.MonkeyPatch) -> list:
    captured: list[dict[str, Any]] = []

    def fake_create_run(self: object, payload: dict) -> Any:
        from prime_cli.api.training import HostedTrainingRunResponse

        captured.append(payload)
        return HostedTrainingRunResponse(run_id="r1", token_value="t")

    monkeypatch.setattr("prime_cli.api.training.HostedTrainingClient.create_run", fake_create_run)
    return captured


def test_ref_flag_only_picks_runtime_code(github: list, dispatched: list) -> None:
    result = runner.invoke(
        app, ["train", "recipe:m/swe", "--ref", "my-code", "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert github[0].endswith("/releases/latest")
    assert github[1].endswith("/commits/v0.11.0")
    assert dispatched[0]["sourceRef"] == "my-code"


def test_recipe_pins_gpu_type_unless_overridden(github: list, dispatched: list, tmp_path) -> None:
    result = runner.invoke(app, ["train", "recipe:m/swe", "-y", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert dispatched[-1]["gpuType"] == "H200_141GB"

    result = runner.invoke(
        app,
        ["train", "recipe:m/swe", "--gpu-type", "B200_180GB", "-y", "-o", "json"],
        env=TEST_ENV,
    )
    assert result.exit_code == 0, result.output
    assert dispatched[-1]["gpuType"] == "B200_180GB"

    local = tmp_path / "override.toml"
    local.write_text('gpu_type = "B300_288GB"\n')
    result = runner.invoke(
        app, ["train", "recipe:m/swe", str(local), "-y", "-o", "json"], env=TEST_ENV
    )
    assert result.exit_code == 0, result.output
    assert dispatched[-1]["gpuType"] == "B300_288GB"


def test_recipes_command_lists_launchable_recipes(github: list) -> None:
    result = runner.invoke(app, ["train", "recipes", "-o", "json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["version"] == "v0.11.0"
    assert data["commit"] == SHA
    assert [r["model"] for r in data["recipes"]] == ["bad", "m"]
    assert data["recipes"][1]["gpu"] == "h200"


def _mock_github(
    monkeypatch: pytest.MonkeyPatch, files: Dict[str, str], tag: str = "v0.12.0"
) -> list:
    calls: list = []

    def fake_get(url: str, **_: object) -> httpx.Response:
        calls.append(url)
        if url.endswith("/releases/latest"):
            return httpx.Response(200, json={"tag_name": tag})
        if url.endswith(f"/commits/{tag}"):
            return httpx.Response(200, text=SHA)
        if "/git/trees/" in url:
            tree = [{"path": p, "type": "blob"} for p in files]
            return httpx.Response(200, json={"tree": tree})
        path = url.split(f"/{SHA}/", 1)[1]
        return httpx.Response(200, text=files[path])

    monkeypatch.setattr(prime_rl_recipes.httpx, "get", fake_get)
    return calls


FILES_NESTED_RL: Dict[str, str] = {
    "recipes/m/rl.toml": 'seq_len = 1024\noutput_dir = "/x"\n[slurm]\n[model]\nname = "org/m"\n',
    "recipes/m/sft.toml": 'seq_len = 512\n[model]\nname = "org/m"\n',
    "recipes/m/gpu/rl/h200.toml": "[deployment]\nnum_train_nodes = 1\n",
    "recipes/m/gpu/rl/h100.toml": "[deployment]\nnum_train_nodes = 2\n",
    "recipes/m/gpu/sft/h200.toml": "[deployment]\nnum_train_nodes = 99\n",
    "recipes/m/gpu/experimental/b300.toml": "",
    "recipes/sft-only/sft.toml": "seq_len = 512\n",
    "recipes/sft-only/gpu/sft/b300.toml": "",
    "recipes/b300-only/rl.toml": 'seq_len = 2048\n[model]\nname = "org/b"\n',
    "recipes/b300-only/gpu/rl/b300.toml": "[deployment]\nnum_train_nodes = 4\n",
    "recipes/data/rl/fake.toml": (
        'max_steps = 3\ninference = "None"\n[deployment]\nnum_infer_nodes = 0\n'
        "[trainer.data.fake]\nbatch_size = 1\n"
    ),
    "recipes/data/rl/swe.toml": '[orchestrator]\nbatch_size = 8\n[env_vars]\nHF_HOME = "/h"\n',
    "recipes/data/rl/math.toml": "",
    "recipes/data/sft/math.toml": "[orchestrator]\nbatch_size = 999\n",
    "recipes/data/sft/sft-unique.toml": "[orchestrator]\nbatch_size = 777\n",
    "README.md": "",
}


@pytest.fixture
def github_nested_rl(monkeypatch: pytest.MonkeyPatch) -> list:
    return _mock_github(monkeypatch, FILES_NESTED_RL)


def test_nested_rl_layout_lists_and_expands(github_nested_rl: list) -> None:
    recipes = {r.model: r for r in PrimeRLSource().recipes()}
    assert set(recipes) == {"m", "b300-only"}
    assert recipes["m"].gpus == ["h100", "h200"]
    assert recipes["m"].gpu == "h200"
    assert recipes["m"].gpu_type == "H200_141GB"
    assert recipes["m"].data == ["fake", "math", "swe"]
    assert "sft-unique" not in recipes["m"].data
    assert recipes["b300-only"].gpu == "b300"
    assert recipes["b300-only"].gpu_type == "B300_288GB"

    merged, label = _load_config_stack(["recipe:m/swe"])
    assert merged == {
        "seq_len": 1024,
        "model": {"name": "org/m"},
        "deployment": {"num_train_nodes": 1},
        "orchestrator": {"batch_size": 8},
        "gpu_type": "H200_141GB",
    }
    assert label == (
        "prime-rl@v0.12.0:recipes/m/rl.toml + prime-rl@v0.12.0:recipes/m/gpu/rl/h200.toml"
        " + prime-rl@v0.12.0:recipes/data/rl/swe.toml"
    )

    merged_b300, label_b300 = _load_config_stack(["recipe:b300-only"])
    assert merged_b300["gpu_type"] == "B300_288GB"
    assert label_b300 == (
        "prime-rl@v0.12.0:recipes/b300-only/rl.toml"
        " + prime-rl@v0.12.0:recipes/b300-only/gpu/rl/b300.toml"
    )

    # Nested fake overlay stays discoverable & expandable; SFT-only sentinel is rejected.
    merged_fake, fake_label = _load_config_stack(["recipe:m/fake"])
    assert merged_fake["max_steps"] == 3
    assert merged_fake["inference"] == "None"
    assert merged_fake["deployment"] == {"num_train_nodes": 1, "num_infer_nodes": 0}
    assert "recipes/data/rl/fake.toml" in fake_label

    with pytest.raises(ValueError, match="Unknown data overlay 'sft-unique'"):
        _load_config_stack(["recipe:m/sft-unique"])


def test_nested_rl_layout_validate_and_dispatch_pin_gpu(
    github_nested_rl: list, dispatched: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    validated: list[dict[str, Any]] = []

    def validate_run(self: Any, payload: dict[str, Any]) -> TrainingValidation:
        validated.append(payload)
        return TrainingValidation.model_validate(
            {"image": "prime-rl:main", "footprint": {"gpus": 32, "nodes": 4}}
        )

    monkeypatch.setattr(HostedTrainingClient, "validate_run", validate_run)

    val = runner.invoke(
        app, ["train", "validate", "recipe:b300-only/swe", "-o", "json"], env=TEST_ENV
    )
    assert val.exit_code == 0, val.output
    assert len(validated) == 1
    assert validated[0]["gpuType"] == "B300_288GB"
    assert validated[0]["config"]["deployment"] == {"num_train_nodes": 4}
    assert validated[0]["config"]["orchestrator"] == {"batch_size": 8}
    assert "gpu_type" not in validated[0]["config"]

    run = runner.invoke(app, ["train", "recipe:b300-only/swe", "-y", "-o", "json"], env=TEST_ENV)
    assert run.exit_code == 0, run.output
    assert dispatched[-1]["gpuType"] == "B300_288GB"
    assert dispatched[-1]["config"]["deployment"] == {"num_train_nodes": 4}
    assert dispatched[-1]["config"]["orchestrator"] == {"batch_size": 8}


def test_recipes_table_prefers_swe_or_math_over_fake_in_example(github_nested_rl: list) -> None:
    result = runner.invoke(app, ["train", "recipes"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert "recipe:b300-only/swe" in result.output
    assert "recipe:b300-only/fake" not in result.output


def test_overlay_gpu_type_validation() -> None:
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/h200.toml") == "H200_141GB"
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/rl/h200.toml") == "H200_141GB"
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/rl/b300.toml") == "B300_288GB"
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/sft/h200.toml") is None
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/experimental/h200.toml") is None
    # Extensionless and malformed paths must not match.
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/h200") is None
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/rl/h200") is None
    assert prime_rl_recipes.overlay_gpu_type("recipes/m/gpu/rl/b300.yaml") is None
    assert prime_rl_recipes.overlay_gpu_type("recipes//gpu/h200.toml") is None
    assert prime_rl_recipes.overlay_gpu_type("recipes//gpu/rl/h200.toml") is None


def test_mixed_layout_merges_per_stem_and_prefers_rl_subdir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial migration: rl/ overrides flat on collision while preserving flat-only stems,
    and flat data/sft.toml is ignored."""
    mixed = {
        "recipes/m/rl.toml": "seq_len = 1024\n",
        "recipes/m/gpu/h200.toml": "[deployment]\nnum_train_nodes = 1\n",
        "recipes/m/gpu/rl/b300.toml": "[deployment]\nnum_train_nodes = 4\n",
        "recipes/both/rl.toml": "seq_len = 1024\n",
        "recipes/both/gpu/h200.toml": "[deployment]\nnum_train_nodes = 1\n",
        "recipes/both/gpu/rl/h200.toml": "[deployment]\nnum_train_nodes = 2\n",
        "recipes/data/sft.toml": "[orchestrator]\nbatch_size = 999\n",
        "recipes/data/math.toml": "[orchestrator]\nbatch_size = 2\n",
        "recipes/data/swe.toml": "[orchestrator]\nbatch_size = 4\n",
        "recipes/data/rl/swe.toml": "[orchestrator]\nbatch_size = 8\n",
    }
    _mock_github(monkeypatch, mixed)

    recipes = {r.model: r for r in PrimeRLSource().recipes()}
    # Flat h200 must stay visible alongside nested b300 so default hardware stays h200.
    assert recipes["m"].gpus == ["b300", "h200"]
    assert recipes["m"].gpu == "h200"
    assert recipes["m"].data == ["math", "swe"]

    merged_m, label_m = _load_config_stack(["recipe:m/math"])
    assert merged_m["deployment"] == {"num_train_nodes": 1}
    assert merged_m["orchestrator"] == {"batch_size": 2}
    assert merged_m["gpu_type"] == "H200_141GB"
    assert "recipes/m/gpu/h200.toml" in label_m
    assert "recipes/data/math.toml" in label_m

    merged_both, label_both = _load_config_stack(["recipe:both/swe"])
    assert merged_both["deployment"] == {"num_train_nodes": 2}
    assert merged_both["orchestrator"] == {"batch_size": 8}
    assert merged_both["gpu_type"] == "H200_141GB"
    assert "recipes/both/gpu/rl/h200.toml" in label_both
    assert "recipes/data/rl/swe.toml" in label_both


def test_intermediate_4763_layout_flat_gpu_nested_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR #4763 intermediate shape: flat gpu/<hw>.toml with nested data/rl/<domain>.toml."""
    files = {
        "recipes/m/rl.toml": 'seq_len = 1024\n[model]\nname = "org/m"\n',
        "recipes/m/sft.toml": 'seq_len = 512\n[model]\nname = "org/m"\n',
        "recipes/m/gpu/h200.toml": "[deployment]\nnum_train_nodes = 1\n",
        "recipes/data/rl/swe.toml": "[orchestrator]\nbatch_size = 8\n",
        "recipes/data/sft/math.toml": "[orchestrator]\nbatch_size = 999\n",
    }
    _mock_github(monkeypatch, files)

    merged, label = _load_config_stack(["recipe:m/swe"])
    assert merged["deployment"] == {"num_train_nodes": 1}
    assert merged["orchestrator"] == {"batch_size": 8}
    assert merged["gpu_type"] == "H200_141GB"
    assert label == (
        "prime-rl@v0.12.0:recipes/m/rl.toml + prime-rl@v0.12.0:recipes/m/gpu/h200.toml"
        " + prime-rl@v0.12.0:recipes/data/rl/swe.toml"
    )

"""Tests for Pydantic models"""

import pytest
from pydantic import ValidationError

from prime_sandboxes.models import (
    CreateSandboxRequest,
    Sandbox,
    SandboxStatus,
    StartCommand,
)


def test_create_sandbox_request_defaults():
    """Test default values for CreateSandboxRequest"""
    request = CreateSandboxRequest(
        name="test-sandbox",
        docker_image="python:3.11-slim",
    )

    assert request.name == "test-sandbox"
    assert request.docker_image == "python:3.11-slim"
    assert request.arch is None
    assert request.cpu_cores == 1
    assert request.memory_gb == 1
    assert request.disk_size_gb == 5
    assert request.gpu_count == 0
    assert request.gpu_type is None
    assert request.timeout_minutes == 60
    assert request.labels == []
    assert request.start_command is None


def test_create_sandbox_request_serializes_arm_architecture():
    request = CreateSandboxRequest(
        name="arm-sandbox", docker_image="prime/user/app:arm", arch="arm64"
    )
    assert request.model_dump()["arch"] == "arm64"


def test_create_sandbox_request_checkpoint_restore_omits_arch():
    request = CreateSandboxRequest(name="restore", checkpoint_id="ckpt-1")
    assert "arch" not in request.model_dump(exclude_none=True)


def test_vm_is_not_a_model_field():
    """The runtime is VM-only; SandboxClient.create() sends vm=true itself."""
    assert "vm" not in CreateSandboxRequest.model_fields
    request = CreateSandboxRequest(
        name="test-sandbox",
        docker_image="python:3.11-slim",
    )

    assert "vm" not in request.model_dump(exclude_none=True)


def test_unset_vm_omits_start_command_from_payload():
    """With no boot command set, start_command stays off the wire entirely."""
    request = CreateSandboxRequest(
        name="test-sandbox",
        docker_image="python:3.11-slim",
    )

    payload = request.model_dump(exclude_none=True)
    assert "start_command" not in payload
    assert "vm" not in payload


def test_legacy_vm_kwarg_is_ignored():
    """Deployed callers still pass vm=; extra kwargs are ignored, not errors."""
    request = CreateSandboxRequest(
        name="test-sandbox",
        docker_image="python:3.11-slim",
        vm=False,
    )

    assert "vm" not in request.model_dump(exclude_none=True)


def test_string_start_command_is_rejected():
    """Only the structured StartCommand form exists; strings are a type error."""
    with pytest.raises(ValidationError):
        CreateSandboxRequest(
            name="test-sandbox",
            docker_image="python:3.11-slim",
            start_command="sleep infinity",
        )


def test_vm_start_command_preserves_argv():
    request = CreateSandboxRequest(
        name="vm-workload",
        docker_image="team/image:v1",
        start_command=StartCommand(
            executable="/worker",
            args=["--platform", "linux/amd64", "value with spaces"],
        ),
    )

    assert request.model_dump(exclude_none=True)["start_command"] == {
        "executable": "/worker",
        "args": ["--platform", "linux/amd64", "value with spaces"],
    }


def test_vm_without_start_command_does_not_inherit_container_default():
    request = CreateSandboxRequest(
        name="interactive-vm",
        docker_image="team/image:v1",
    )

    assert request.start_command is None


def test_vm_rejects_legacy_string_start_command():
    with pytest.raises(ValidationError):
        CreateSandboxRequest(
            name="vm-workload",
            docker_image="team/image:v1",
            start_command="/worker --platform linux/amd64",
        )


def test_create_sandbox_request_requires_gpu_type_for_gpu_count():
    """Test gpu_type is required when gpu_count > 0"""
    with pytest.raises(ValidationError):
        CreateSandboxRequest(
            name="gpu-sandbox",
            docker_image="python:3.11-slim",
            gpu_count=1,
        )


def test_create_sandbox_request_accepts_gpu_type_for_gpu_count():
    """Test gpu_type is accepted for GPU sandbox requests"""
    request = CreateSandboxRequest(
        name="gpu-sandbox",
        docker_image="python:3.11-slim",
        gpu_count=1,
        gpu_type="H100_80GB",
    )

    assert request.gpu_count == 1
    assert request.gpu_type == "H100_80GB"


def test_create_sandbox_request_rejects_gpu_type_without_gpu_count():
    """Test gpu_type is rejected when gpu_count is zero"""
    with pytest.raises(ValidationError):
        CreateSandboxRequest(
            name="cpu-sandbox",
            docker_image="python:3.11-slim",
            gpu_type="H100_80GB",
        )


def test_create_sandbox_request_gpu_type_none_matches_default():
    """Test explicit gpu_type=None behaves like omitting gpu_type"""
    request_default = CreateSandboxRequest(
        name="cpu-sandbox-default",
        docker_image="python:3.11-slim",
    )
    request_none = CreateSandboxRequest(
        name="cpu-sandbox-none",
        docker_image="python:3.11-slim",
        gpu_type=None,
    )

    assert request_default.gpu_type is None
    assert request_none.gpu_type is None


def test_idle_timeout_is_supported():
    """idle_timeout_minutes is accepted for the VM runtime."""
    request = CreateSandboxRequest(
        name="idle-sandbox",
        docker_image="python:3.11-slim",
        idle_timeout_minutes=10,
    )
    assert request.idle_timeout_minutes == 10


def test_restart_policy_fields():
    """restart_policy='always' needs an interval; the checkpoint fields need 'always'."""
    request = CreateSandboxRequest(
        name="restartable",
        docker_image="python:3.11-slim",
        restart_policy="always",
        checkpoint_interval_minutes=15,
        checkpoint_retention=3,
    )
    payload = request.model_dump(exclude_none=True)
    assert payload["restart_policy"] == "always"
    assert payload["checkpoint_interval_minutes"] == 15
    assert payload["checkpoint_retention"] == 3
    assert "restart_policy" not in CreateSandboxRequest(
        name="plain", docker_image="python:3.11-slim"
    ).model_dump(exclude_none=True)
    for bad in (
        {"restart_policy": "always"},
        {"checkpoint_interval_minutes": 15},
        {"restart_policy": "never", "checkpoint_retention": 2},
        {"restart_policy": "always", "checkpoint_interval_minutes": 1},
    ):
        with pytest.raises(ValidationError):
            CreateSandboxRequest(name="bad", docker_image="python:3.11-slim", **bad)


def test_sandbox_status_enum():
    """Test SandboxStatus enum values"""
    assert SandboxStatus.PENDING == "PENDING"
    assert SandboxStatus.RUNNING == "RUNNING"
    assert SandboxStatus.TERMINATED == "TERMINATED"


def test_sandbox_model_with_alias():
    """Test Sandbox model handles API field aliases"""
    data = {
        "id": "test-123",
        "name": "test-sandbox",
        "dockerImage": "python:3.11-slim",
        "cpuCores": 2,
        "memoryGB": 4,
        "diskSizeGB": 10,
        "diskMountPath": "/workspace",
        "gpuCount": 1,
        "gpuType": "H100_80GB",
        "vm": True,
        "status": "RUNNING",
        "timeoutMinutes": 120,
        "labels": ["test"],
        "createdAt": "2024-01-01T00:00:00Z",
        "updatedAt": "2024-01-01T00:00:00Z",
    }

    sandbox = Sandbox.model_validate(data)

    assert sandbox.id == "test-123"
    assert sandbox.name == "test-sandbox"
    assert sandbox.cpu_cores == 2
    assert sandbox.memory_gb == 4
    assert sandbox.status == "RUNNING"
    assert sandbox.gpu_type == "H100_80GB"
    assert sandbox.vm is True


def test_image_update_source_forms_are_mutually_exclusive():
    import pytest

    from prime_sandboxes import ImageUpdateSource, PersonalImageOwner

    with pytest.raises(ValueError):
        ImageUpdateSource(owner=PersonalImageOwner(), name="app", tag="v1", reference="app:v1")
    with pytest.raises(ValueError):
        ImageUpdateSource(owner=PersonalImageOwner(), name="app")
    assert ImageUpdateSource(reference="prime/alice/app:v1").reference


def test_image_update_patch_requires_a_change():
    import pytest

    from prime_sandboxes import ImageUpdatePatch

    with pytest.raises(ValueError):
        ImageUpdatePatch()


def test_image_update_patch_rejects_private_platform():
    import pytest

    from prime_sandboxes import ImageUpdatePatch, ImageVisibility, PlatformImageOwner

    with pytest.raises(ValueError):
        ImageUpdatePatch(owner=PlatformImageOwner(), visibility=ImageVisibility.PRIVATE)


def test_update_images_request_serializes_camel_case_aliases():
    from prime_sandboxes import (
        ImageUpdateItem,
        ImageUpdatePatch,
        ImageUpdateSource,
        TeamImageOwner,
        UpdateImagesRequest,
    )

    request = UpdateImagesRequest(
        dry_run=True,
        updates=[
            ImageUpdateItem(
                source=ImageUpdateSource(
                    owner=TeamImageOwner(team_id="team1"), name="app", tag="v1"
                ),
                set=ImageUpdatePatch(name="renamed"),
            )
        ],
    )
    payload = request.model_dump(by_alias=True, exclude_none=True)
    assert payload["dryRun"] is True
    assert payload["updates"][0]["source"]["owner"] == {
        "type": "team",
        "teamId": "team1",
    }


def test_update_images_response_parses_owner_union():
    from prime_sandboxes import PlatformImageOwner, UpdateImagesResponse

    response = UpdateImagesResponse.model_validate(
        {
            "success": True,
            "dryRun": False,
            "results": [
                {
                    "source": {"owner": {"type": "personal"}, "name": "a", "tag": "b"},
                    "success": True,
                    "after": {
                        "owner": {"type": "platform"},
                        "name": "a",
                        "tag": "b",
                        "visibility": "PUBLIC",
                    },
                }
            ],
        }
    )
    assert isinstance(response.results[0].after.owner, PlatformImageOwner)


def test_spot_requires_gpus_and_is_omitted_by_default() -> None:
    """spot is sent only when set, and only for GPU sandboxes."""
    on_demand = CreateSandboxRequest(name="a", docker_image="python:3.11-slim")
    assert "spot" not in on_demand.model_dump(exclude_none=True)

    spot = CreateSandboxRequest(
        name="b", docker_image="python:3.11-slim", gpu_count=1, gpu_type="RTX_PRO_6000", spot=True
    )
    assert spot.model_dump(exclude_none=True)["spot"] is True

    with pytest.raises(ValueError, match="spot requires gpu_count"):
        CreateSandboxRequest(name="c", docker_image="python:3.11-slim", spot=True)


def test_advanced_monitoring_strict_bool_and_omitted_by_default() -> None:
    """advanced_monitoring is a strict bool and omitted unless explicitly set."""
    from prime_sandboxes import AdvancedConfigs

    default_req = CreateSandboxRequest(name="a", docker_image="python:3.11-slim")
    assert "advanced_configs" not in default_req.model_dump(exclude_none=True)

    empty_cfg = CreateSandboxRequest(
        name="b", docker_image="python:3.11-slim", advanced_configs=AdvancedConfigs()
    )
    assert empty_cfg.model_dump(exclude_none=True)["advanced_configs"] == {}

    opted_out = CreateSandboxRequest(
        name="c",
        docker_image="python:3.11-slim",
        advanced_configs=AdvancedConfigs(advanced_monitoring=False),
    )
    assert opted_out.model_dump(exclude_none=True)["advanced_configs"] == {
        "advanced_monitoring": False
    }

    opted_in = CreateSandboxRequest(
        name="d",
        docker_image="python:3.11-slim",
        advanced_configs=AdvancedConfigs(advanced_monitoring=True),
    )
    assert opted_in.model_dump(exclude_none=True)["advanced_configs"] == {
        "advanced_monitoring": True
    }

    with pytest.raises(ValueError):
        AdvancedConfigs(advanced_monitoring="false")  # type: ignore[arg-type]

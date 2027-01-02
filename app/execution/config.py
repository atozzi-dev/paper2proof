"""Execution-plane settings: image digests and subnets (filled from infra outputs, A-03/H-04)."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

DIGEST_REF = r"^[a-z0-9.\-/:]+@sha256:[0-9a-f]{64}$"  # invariant 8: images by digest only
EXEC_PLATFORM, EXEC_PRESET = "gpu-l40s-a", "1gpu-8vcpu-32gb"  # execution-contracts §8
# Where the exec job goes when gpu-l40s-a has no capacity (execution-contracts §8).
EXEC_FALLBACK = ("gpu-l40s-d", "1gpu-16vcpu-96gb")


def _listed(path: Path, key: str, image: str) -> bool:
    """Whether this runner image's digest is in config/runner_images.yaml's `key` list. A
    missing file lists nothing."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return False
    listed = data.get(key) if isinstance(data, dict) else None
    return isinstance(listed, list) and image.rsplit("@", 1)[-1] in listed


def has_time_target(path: Path, image: str) -> bool:
    """Whether this runner image's digest is listed as built with the exec manifest's time
    target (config/runner_images.yaml, A-46)."""
    return _listed(path, "time_target", image)


def has_smoke_folder(path: Path, image: str) -> bool:
    """Whether this runner-cpu image's digest is listed as built from A-50 or later: its smoke
    runner extracts the subset into its dataset's folder (config/runner_images.yaml)."""
    return _listed(path, "smoke_folder", image)


def has_several_datasets(path: Path, provisioner: str, runner_cpu: str) -> bool:
    """Whether both images put every planned dataset in a smoke run (A-101): the provisioner cuts
    a subset of each, runner-cpu gives each its folder (config/runner_images.yaml). Until both do,
    a run uses one dataset."""
    return all(_listed(path, "several_datasets", image) for image in (provisioner, runner_cpu))


def has_seed_deadline(path: Path, image: str) -> bool:
    """Whether this runner-cpu image's digest is listed as built from A-65 or later: it accepts
    the manifest's seed_seconds (config/runner_images.yaml)."""
    return _listed(path, "seed_deadline", image)


def has_long_target(path: Path, image: str) -> bool:
    """Whether this runner image's digest is listed as built from A-105 or later: it accepts a
    target_seconds over 1800 (config/runner_images.yaml)."""
    return _listed(path, "long_target", image)


class ExecutionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provisioner_image: str = Field(pattern=DIGEST_REF)
    runner_image: str = Field(pattern=DIGEST_REF)
    runner_cpu_image: str = Field(pattern=DIGEST_REF)
    subnet_provision: str = Field(min_length=1)
    subnet_exec: str = Field(min_length=1)
    preemptible_gpu: bool  # P2P_GPU_PREEMPTIBLE: explicit, never defaulted (no for demos)
    # where smoke jobs run: a CPU platform, or the GPU one in the hybrid deploy (no CPU quota)
    smoke_platform: str = Field(default="cpu-d3", min_length=1)
    smoke_preset: str = Field(default="4vcpu-16gb", min_length=1)
    # where the exec job runs: the GPU platform with its fallback, or Sandboxes (hybrid deploy
    # without GPU capacity: no fallback, docs/specs/hybrid-deploy.md)
    exec_platform: str = Field(default=EXEC_PLATFORM, min_length=1)
    exec_preset: str = Field(default=EXEC_PRESET, min_length=1)
    exec_fallback: tuple[str, str] | None = EXEC_FALLBACK
    # GPU when needed (A-47, P2P_EXEC_BACKEND=auto): where a run whose target is CPU runs
    # its exec job (Sandboxes); the exec_* fields above are then the GPU target's
    cpu_exec: tuple[str, str] | None = None

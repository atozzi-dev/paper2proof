"""Discovery result: produced by DISCOVERING (A-17), consumed by the planner (A-18)."""

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.domain.models import DatasetReq

GITHUB_REPO = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
# The provisioner (images/provisioner/provision.py) enforces the same patterns and caps.
HF_DATASET_ID = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})?$"
)
HF_SPLIT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")  # a folder's name too (A-75)
DEFAULT_SPLIT = "train"  # what the provisioner fetches when the plan names no split
MAX_DATASETS = 3
MAX_SPLITS = 2  # of one dataset, each fetched into its own folder (A-75)
MAX_DATASETS_BYTES = 20 * 2**30
MAX_SPLITS_BYTES = 11 * 2**30  # two splits in one archive: a Sandbox takes inputs up to 12 GiB


def planned_splits(datasets: Sequence[DatasetReq]) -> dict[str, list[str]]:
    """The planned splits of each dataset, by its id, in the plan's order."""
    splits: dict[str, list[str]] = {}
    for dataset in datasets:
        splits.setdefault(dataset.id, []).append(dataset.split or DEFAULT_SPLIT)
    return splits


def dataset_folder(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def data_folders(datasets: Sequence[DatasetReq]) -> list[str]:
    """Where each planned dataset is under $P2P_DATA_DIR, as the provisioner packs it: a folder
    named after its id and, when two of its splits are planned, one in it for each split."""
    splits = planned_splits(datasets)
    return [
        dataset_folder(d.id) + (f"/{d.split or DEFAULT_SPLIT}" if len(splits[d.id]) > 1 else "")
        for d in datasets
    ]


class RepoRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str  # canonical https://github.com/<owner>/<repo>
    source: Literal["paper", "hf", "tavily"]  # where the link came from
    official: bool  # linked by the authors (paper text / HF summary)

    @field_validator("url")
    @classmethod
    def _github_only(cls, url: str) -> str:
        if not GITHUB_REPO.fullmatch(url):
            raise ValueError(f"not a canonical GitHub repository URL: {url!r}")
        return url


class Discovery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: RepoRef | None
    datasets: list[DatasetReq] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

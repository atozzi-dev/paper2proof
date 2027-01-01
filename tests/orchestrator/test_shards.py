"""A-67: how one attempt's seeds are split over parallel jobs."""

import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.domain.contracts import ExecManifest
from app.orchestrator.shards import seed_share, shard_manifests

ROOT = Path(__file__).resolve().parents[2]


def _manifest(seeds: list[int], min_seeds: int = 3, budget: int = 1500) -> ExecManifest:
    path = ROOT / "tests" / "fixtures" / "contracts" / "manifest_valid.json"
    data: dict[str, Any] = json.loads(path.read_text())
    data.update(
        seeds=seeds, min_seeds=min_seeds, target_seconds=600, budget_seconds=budget,
        seed_seconds=seed_share(budget, min_seeds),
    )  # fmt: skip
    return ExecManifest.model_validate(data)


def test_three_jobs_start_the_three_needed_seeds_at_once() -> None:
    whole = _manifest(list(range(10)))
    shards = shard_manifests(whole, 3)
    assert [s.seeds for s in shards] == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    assert [s.min_seeds for s in shards] == [1, 1, 1]
    # nearly the whole budget for its one needed seed, and still a deadline before the stop
    assert [s.seed_seconds for s in shards] == [1400] * 3
    results = [f"/mnt/run/results/1/shard-{k}" for k in (1, 2, 3)]
    assert [s.paths.results for s in shards] == results
    same = {"seeds", "min_seeds", "seed_seconds", "paths"}
    for shard in shards:
        assert shard.model_dump(exclude=same) == whole.model_dump(exclude=same)
        assert shard.budget_seconds == 1500


def test_two_jobs_share_the_minimum() -> None:
    shards = shard_manifests(_manifest([0, 1, 2]), 2)
    assert [(s.seeds, s.min_seeds) for s in shards] == [([0, 2], 2), ([1], 1)]
    assert [s.seed_seconds for s in shards] == [680, 1400]


def test_never_more_jobs_than_seeds_and_one_job_is_not_a_split() -> None:
    assert len(shard_manifests(_manifest([0, 1], min_seeds=2), 5)) == 2
    assert shard_manifests(_manifest([0, 1, 2]), 1) == []
    assert shard_manifests(_manifest([7], min_seeds=1), 3) == []


@pytest.mark.parametrize(
    ("budget", "share"), [(1500, 440), (400, 73), (360, 60), (359, 60), (60, 60)]
)
def test_every_budget_gives_a_seed_a_deadline(budget: int, share: int) -> None:
    """A-70: without one the runner never read a schedule reported as shortened."""
    assert seed_share(budget, 3) == share


@given(
    seeds=st.lists(st.integers(0, 1000), min_size=1, max_size=20, unique=True),
    minimum=st.integers(1, 20),
    n=st.integers(1, 9),
)
def test_a_split_loses_and_repeats_no_seed(seeds: list[int], minimum: int, n: int) -> None:
    whole = _manifest(seeds, min_seeds=min(minimum, len(seeds)))
    shards = shard_manifests(whole, n)
    if shards:
        assert sorted(s for shard in shards for s in shard.seeds) == sorted(seeds)
        assert whole.min_seeds is not None
        assert sum(shard.min_seeds or 0 for shard in shards) >= whole.min_seeds

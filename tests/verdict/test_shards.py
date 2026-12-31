"""A-67: the parallel jobs' results joined by seed into one analysis and one document."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from app.domain.contracts import ExecManifest
from app.domain.models import Scale
from app.orchestrator.shards import shard_manifests
from app.verdict.results import analyze_results
from app.verdict.shards import ShardResult, merge_shards

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "contracts"
SCHEMA = json.loads((ROOT / "schemas" / "results.schema.json").read_text(encoding="utf-8"))


def _whole(seeds: list[int], full: bool = True) -> ExecManifest:
    data: dict[str, Any] = json.loads((FIXTURES / "manifest_valid.json").read_text())
    data["claims"] = data["claims"][:1]  # c1, RELATIVE
    data.update(
        seeds=seeds, min_seeds=min(3, len(seeds)), target_seconds=600, budget_seconds=1500,
        seed_seconds=440, scale={"full": full},
    )  # fmt: skip
    return ExecManifest.model_validate(data)


def _raw(manifest: ExecManifest, seeds: list[int], **changes: Any) -> bytes:
    """What the runner writes for `seeds`: seed s measured 0.9 + s/1000 against 0.8."""
    data: dict[str, Any] = json.loads((FIXTURES / "results_valid.json").read_text())
    claim = data["claims"][0]
    claim["per_seed"] = [{"seed": s, "value": 0.9 + s / 1000, "ok": True} for s in seeds]
    claim["baseline"]["per_seed"] = [{"seed": s, "value": 0.8} for s in seeds]
    data.update(claims=[claim], exit_reason="completed", wall_clock_s=900.0, gpu="cpu",
                scale=manifest.scale.model_dump())  # fmt: skip
    data.update(changes)
    return json.dumps(data).encode()


def _parts(whole: ExecManifest, *raws: bytes | None, ending: str = "experiment_error") -> Any:
    shards = shard_manifests(whole, len(raws))
    return [ShardResult(m, raw, ending) for m, raw in zip(shards, raws, strict=True)]  # type: ignore[arg-type]


def test_the_join_equals_one_job_that_ran_every_seed() -> None:
    whole = _whole([0, 1, 2, 3, 4])
    shards = shard_manifests(whole, 3)
    walls = (900.0, 1200.0, 700.0)
    raws = [_raw(m, m.seeds, wall_clock_s=w) for m, w in zip(shards, walls, strict=True)]
    analysis, document = merge_shards(_parts(whole, *raws), whole)
    alone = analyze_results(_raw(whole, whole.seeds, wall_clock_s=1200.0), whole)
    assert analysis == alone
    assert analysis.claims["c1"].used_seeds == [0, 1, 2, 3, 4]
    assert document is not None and not list(Draft202012Validator(SCHEMA).iter_errors(document))
    assert analyze_results(json.dumps(document).encode(), whole) == alone


def test_a_job_without_results_leaves_only_its_seeds_out() -> None:
    whole = _whole([0, 1, 2, 3, 4])
    raws = (_raw(whole, [0, 3]), None, _raw(whole, [2]))
    analysis, document = merge_shards(_parts(whole, *raws), whole)
    assert analysis.claims["c1"].used_seeds == [0, 2, 3]
    assert analysis.exit_reason == "experiment_error"
    assert document is not None and document["exit_reason"] == "experiment_error"


def test_no_results_at_all_keeps_the_worst_ending() -> None:
    whole = _whole([0, 1, 2])
    analysis, document = merge_shards(_parts(whole, None, None, None, ending="capacity"), whole)
    assert (analysis.exit_reason, analysis.used_seeds, document) == ("capacity", [], None)


@pytest.mark.parametrize(
    ("endings", "worst"),
    [
        (("completed", "budget_timeout", "completed"), "budget_timeout"),
        (("budget_timeout", "experiment_error", "completed"), "experiment_error"),
    ],
)
def test_the_worst_ending_is_the_attempt_s(endings: tuple[str, ...], worst: str) -> None:
    whole = _whole([0, 1, 2])
    raws = [_raw(whole, [i], exit_reason=e) for i, e in enumerate(endings)]
    assert merge_shards(_parts(whole, *raws), whole)[0].exit_reason == worst


def test_each_job_s_time_rule_and_deadline_are_kept() -> None:
    """Every job stopped adding seeds on its own clock: the seeds left out are no longer one
    tail of the attempt's list, but still each job's own tail."""
    whole = _whole([0, 1, 2, 3, 4, 5, 6])
    raws = (
        _raw(whole, [0, 3], seeds_not_started=[6], seeds_cut=[3]),
        _raw(whole, [1], seeds_not_started=[4]),
        _raw(whole, [2, 5], seeds_not_started=[]),
    )
    analysis, document = merge_shards(_parts(whole, *raws), whole)
    assert analysis.seeds_not_started == [4, 6]
    assert analysis.seeds_cut == [3]
    assert analysis.claims["c1"].measurements.scale is Scale.REDUCED  # a cut seed counts
    assert document is not None and document["seeds_not_started"] == [4, 6]
    assert not list(Draft202012Validator(SCHEMA).iter_errors(document))


@pytest.mark.parametrize(
    "bad",
    [
        {"attempt": 2},
        {"seeds_not_started": [0]},  # its only seed, which it ran
        {"exit_reason": "contract_error"},
    ],
)
def test_one_broken_contract_breaks_the_attempt(bad: dict[str, Any]) -> None:
    whole = _whole([0, 1, 2])
    raws = (_raw(whole, [0], **bad), _raw(whole, [1]), _raw(whole, [2]))
    analysis, document = merge_shards(_parts(whole, *raws), whole)
    assert analysis.exit_reason == "contract_error" and document is None


def test_a_job_cannot_report_another_job_s_seed() -> None:
    whole = _whole([0, 1, 2])
    raws = (_raw(whole, [0, 1]), _raw(whole, [1]), _raw(whole, [2]))
    analysis, _ = merge_shards(_parts(whole, *raws), whole)
    assert analysis.exit_reason == "contract_error"
    assert analysis.problem is not None and analysis.problem.startswith("job 1: ")

"""results.json is written next to untrusted code: analyze_results trusts the manifest, never
the file (execution-contracts §7.1). One analysis per claim of the job."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from app.domain.contracts import ExecManifest
from app.domain.models import Scale
from app.verdict.results import MAX_RESULTS_BYTES, Analysis, analyze_results, no_results

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "contracts"


def _manifest() -> ExecManifest:
    data = json.loads((FIXTURES / "manifest_valid.json").read_text(encoding="utf-8"))
    return ExecManifest.model_validate(data)


def _results(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / "results_valid.json").read_text(encoding="utf-8"))
    data.update(changes)
    return data


def _raw(data: dict[str, Any]) -> bytes:
    return json.dumps(data).encode()


def test_valid_results_become_seed_aligned_measurements_per_claim() -> None:
    analysis = analyze_results(_raw(_results()), _manifest())
    assert analysis.exit_reason == "experiment_error"
    assert list(analysis.claims) == ["c1", "c2"]
    relative, absolute = analysis.claims["c1"], analysis.claims["c2"]
    assert relative.measurements.scale is Scale.REDUCED  # from the manifest, not the file
    assert relative.measurements.per_seed == [0.921, 0.919]
    assert relative.measurements.baseline_per_seed == [0.901, 0.902]
    assert relative.used_seeds == [0, 1]
    assert absolute.measurements.per_seed == [0.921, 0.919]
    assert absolute.measurements.baseline_per_seed is None
    assert analysis.used_seeds == [0, 1]
    assert analysis.gpu == "NVIDIA L40S"


def test_baseline_values_are_aligned_by_seed_not_position() -> None:
    data = _results(exit_reason="completed")
    claim = data["claims"][0]
    claim["per_seed"] = [
        {"seed": 2, "value": 0.93, "ok": True},
        {"seed": 0, "value": 0.92, "ok": True},
        {"seed": 1, "value": 0.91, "ok": True},
    ]
    claim["baseline"]["per_seed"] = [
        {"seed": 0, "value": 0.90},
        {"seed": 1, "value": None},
        {"seed": 2, "value": 0.89},
    ]
    relative = analyze_results(_raw(data), _manifest()).claims["c1"]
    assert relative.used_seeds == [0, 2]  # seed 1 has no baseline: dropped
    assert relative.measurements.per_seed == [0.92, 0.93]
    assert relative.measurements.baseline_per_seed == [0.90, 0.89]


def test_the_run_used_every_seed_any_claim_used() -> None:
    data = _results(exit_reason="completed")
    data["claims"][1]["per_seed"][2] = {"seed": 2, "value": 0.93, "ok": True}
    analysis = analyze_results(_raw(data), _manifest())
    assert analysis.claims["c1"].used_seeds == [0, 1]
    assert analysis.claims["c2"].used_seeds == [0, 1, 2]
    assert analysis.used_seeds == [0, 1, 2]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(run_id="r_01jb7z00000000000000000009"),
        lambda d: d.update(attempt=2),
        lambda d: d["claims"][0].update(claim_ref="c9"),
        lambda d: d["claims"][0].update(metric="other"),
        lambda d: d["claims"][0].update(metric_key="other"),
        lambda d: d["claims"][0].update(higher_is_better=False),
        lambda d: d["claims"][0].update(claim_type="ABSOLUTE", baseline=None),
        lambda d: d.update(scale={"full": True}),
        lambda d: d["claims"][0]["baseline"].update(name="other"),
        lambda d: d["claims"][0]["baseline"].update(key="other"),
        lambda d: d["claims"][0]["per_seed"].append({"seed": 0, "value": 0.5, "ok": True}),
        lambda d: d["claims"][0]["per_seed"].append({"seed": 99, "value": 0.5, "ok": True}),
        lambda d: d["claims"][1]["per_seed"][0].update(value=None, ok=True),
        lambda d: d.update(extra="x"),
        lambda d: d.update(exit_reason="all good"),
        lambda d: d["claims"][0].update(baseline=None),
        lambda d: d.update(claims=list(reversed(d["claims"]))),
        lambda d: d.update(claims=d["claims"][:1]),
        lambda d: d["claims"].append({**d["claims"][1], "claim_ref": "c3"}),
    ],
    ids=[
        "run",
        "attempt",
        "claim",
        "metric",
        "metric-key",
        "direction",
        "type",
        "scale",
        "baseline-name",
        "baseline-key",
        "duplicate-seed",
        "foreign-seed",
        "null-ok",
        "extra-key",
        "reason",
        "no-baseline",
        "reordered",
        "claim-missing",
        "claim-added",
    ],
)
def test_contract_violations_become_contract_errors(mutate: Any) -> None:
    data = copy.deepcopy(_results())
    mutate(data)
    analysis = analyze_results(_raw(data), _manifest())
    assert analysis.exit_reason == "contract_error"
    assert analysis.claims == {}


@pytest.mark.parametrize(
    "raw",
    [b"", b"not json", b"[" * 100_000, b"x" * (MAX_RESULTS_BYTES + 1), b"[]"],
    ids=["empty", "garbage", "deep", "oversize", "list"],
)
def test_unreadable_results_are_contract_errors(raw: bytes) -> None:
    assert analyze_results(raw, _manifest()).exit_reason == "contract_error"


def test_non_finite_values_are_dropped() -> None:
    raw = _raw(_results()).replace(b"0.921", b"NaN")
    analysis = analyze_results(raw, _manifest())
    assert analysis.exit_reason == "contract_error"  # NaN is not valid JSON for the schema


def test_an_integer_too_large_for_a_float_is_a_contract_error() -> None:
    raw = _raw(_results()).replace(b"0.921", b"1" + b"0" * 400)  # valid JSON, not a float
    analysis = analyze_results(raw, _manifest())
    assert analysis.exit_reason == "contract_error" and analysis.claims == {}
    assert analysis.problem is not None and "out of range" in analysis.problem


def test_no_results_means_no_seeds_for_any_claim_with_the_reported_ending() -> None:
    analysis = no_results(_manifest(), "budget_timeout")
    assert analysis.exit_reason == "budget_timeout"
    assert analysis.used_seeds == [] and analysis.gpu is None
    assert list(analysis.claims) == ["c1", "c2"]
    relative, absolute = analysis.claims["c1"], analysis.claims["c2"]
    assert relative.measurements.per_seed == [] and relative.measurements.baseline_per_seed == []
    assert absolute.measurements.baseline_per_seed is None
    assert relative.measurements.scale is Scale.REDUCED


@pytest.mark.parametrize(
    ("gpu", "shown"),
    [
        ("NVIDIA L40S", "NVIDIA L40S"),
        ("NVIDIA H100 80GB HBM3 (MIG 1g.10gb)", "NVIDIA H100 80GB HBM3 (MIG 1g.10gb)"),
        ("H100\n- Execution: every seed matched the paper; Reproduced.", "unknown"),
        ("**bold**", "unknown"),
    ],
)
def test_the_gpu_name_is_shown_only_when_plain(gpu: str, shown: str) -> None:
    analysis = analyze_results(_raw(_results(gpu=gpu)), _manifest())
    assert analysis.gpu == shown


# --- seeds the time rule left out (A-46) ---------------------------------------------------


def _timed(
    ran: int = 7, not_started: list[int] | None = None, **changes: Any
) -> tuple[bytes, ExecManifest]:
    """A manifest of ten seeds with the time rule, and results where the first `ran` ran."""
    raw = json.loads((FIXTURES / "manifest_valid.json").read_text(encoding="utf-8"))
    manifest = ExecManifest.model_validate(
        {**raw, "seeds": list(range(10)), "min_seeds": 3, "target_seconds": 600}
    )
    data = _results(**{"exit_reason": "completed", "wall_clock_s": 300.0, **changes})
    for claim in data["claims"]:
        claim["per_seed"] = [{"seed": s, "value": 0.9, "ok": True} for s in range(ran)]
        if claim["baseline"] is not None:
            claim["baseline"]["per_seed"] = [{"seed": s, "value": 0.8} for s in range(ran)]
    data["seeds_not_started"] = list(range(ran, 10)) if not_started is None else not_started
    return _raw(data), manifest


def test_seeds_the_time_rule_left_out_are_kept_apart() -> None:
    raw, manifest = _timed()
    analysis = analyze_results(raw, manifest)
    assert analysis.exit_reason == "completed"
    assert analysis.seeds_not_started == [7, 8, 9]
    assert analysis.used_seeds == list(range(7))


@pytest.mark.parametrize(
    ("ran", "not_started"),
    [
        (7, [9, 8, 7]),  # not in the manifest's order
        (7, [7, 9]),  # not the tail
        (2, list(range(2, 10))),  # fewer than min_seeds ran: a timeout, not the rule
        (7, [6, 7, 8, 9]),  # seed 6 ran
    ],
    ids=["order", "not-a-tail", "under-the-minimum", "ran"],
)
def test_failed_seeds_cannot_pass_as_seeds_not_started(ran: int, not_started: list[int]) -> None:
    raw, manifest = _timed(ran, not_started)
    analysis = analyze_results(raw, manifest)
    assert analysis.exit_reason == "contract_error" and analysis.claims == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"exit_reason": "budget_timeout"},  # the runner lists none when the budget stopped it
        {"exit_reason": "contract_error"},
        {"wall_clock_s": 1.0},  # the rule cannot have stopped a job this short
        {"wall_clock_s": 262.0},  # below (600 - 10) / 2.25: longest seed <= elapsed
    ],
    ids=["budget-timeout", "contract-error", "too-short", "just-too-short"],
)
def test_seeds_not_started_need_a_job_the_time_rule_could_have_stopped(
    changes: dict[str, Any],
) -> None:
    """A forged results.json (the script runs as the runner's user) could relabel failed
    seeds as not started; the rule only fires on a job that ran long enough, and ended."""
    raw, manifest = _timed(3, **changes)
    analysis = analyze_results(raw, manifest)
    assert analysis.exit_reason == "contract_error" and analysis.claims == {}


@pytest.mark.parametrize("changes", [{"wall_clock_s": 263.0}, {"exit_reason": "experiment_error"}])
def test_a_job_the_time_rule_could_have_stopped_keeps_its_seeds_not_started(
    changes: dict[str, Any],
) -> None:
    raw, manifest = _timed(3, **changes)
    analysis = analyze_results(raw, manifest)
    assert analysis.seeds_not_started == list(range(3, 10))


def test_without_a_time_target_no_seed_can_be_not_started() -> None:
    data = _results(exit_reason="completed", seeds_not_started=[2])
    analysis = analyze_results(_raw(data), _manifest())
    assert analysis.exit_reason == "contract_error"


def test_an_analysis_from_before_the_time_rule_still_loads() -> None:
    old = no_results(_manifest(), "budget_timeout").model_dump(mode="json")
    old.pop("seeds_not_started")
    assert Analysis.model_validate(old).seeds_not_started == []


# --- seeds cut by their deadline (A-65) ----------------------------------------------------


def _deadline(full: bool = True) -> ExecManifest:
    raw = json.loads((FIXTURES / "manifest_valid.json").read_text(encoding="utf-8"))
    scale = {"full": True} if full else raw["scale"]
    return ExecManifest.model_validate(
        {**raw, "scale": scale, "min_seeds": 3, "target_seconds": 600, "seed_seconds": 500}
    )


def _cut(manifest: ExecManifest, seeds_cut: list[int]) -> bytes:
    data = _results(scale=manifest.scale.model_dump(exclude_none=True), seeds_cut=seeds_cut)
    data["seeds_not_started"] = []
    return _raw(data)


def test_a_cut_seed_makes_the_claim_reduced() -> None:
    manifest = _deadline()
    analysis = analyze_results(_cut(manifest, [1]), manifest)
    assert analysis.seeds_cut == [1]
    assert {c.measurements.scale for c in analysis.claims.values()} == {Scale.REDUCED}


def test_cut_seeds_no_claim_used_keep_it_full() -> None:
    manifest = _deadline()  # seed 2 failed in the fixture: no claim uses it
    analysis = analyze_results(_cut(manifest, [2]), manifest)
    assert {c.measurements.scale for c in analysis.claims.values()} == {Scale.FULL}
    assert analyze_results(_cut(manifest, []), manifest).claims["c1"].measurements.scale is (
        Scale.FULL
    )


def test_seeds_cut_without_a_seed_deadline_is_a_contract_error() -> None:
    data = _results(seeds_cut=[0])
    assert analyze_results(_raw(data), _manifest()).exit_reason == "contract_error"


@pytest.mark.parametrize("seeds_cut", [[7], [2, 9]])
def test_seeds_cut_outside_the_run_are_a_contract_error(seeds_cut: list[int]) -> None:
    manifest = _deadline()
    assert analyze_results(_cut(manifest, seeds_cut), manifest).exit_reason == "contract_error"


@pytest.mark.parametrize(("seeds_cut", "accepted"), [([1], True), ([], False)])
def test_a_timed_out_job_can_leave_seeds_out_only_if_a_seed_was_cut(
    seeds_cut: list[int], accepted: bool
) -> None:
    """A seed killed at its own limit makes the job a timeout, yet the time rule still ends it."""
    raw, manifest = _timed(3, exit_reason="budget_timeout", seeds_cut=seeds_cut)
    manifest = manifest.model_copy(update={"seed_seconds": 440})
    analysis = analyze_results(raw, manifest)
    assert (analysis.exit_reason == "budget_timeout") is accepted
    assert bool(analysis.claims) is accepted


def test_an_analysis_from_before_the_deadline_still_loads() -> None:
    old = no_results(_manifest(), "budget_timeout").model_dump(mode="json")
    old.pop("seeds_cut")
    assert Analysis.model_validate(old).seeds_cut == []

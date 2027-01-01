"""A run whose training schedule the paper does not state (A-85). Production, 2027-01-01,
Distillation (1503.02531): SGD at a learning rate nobody gave, 1342 errors against 74, labelled
full scale. A little better trained, it would have accused a correct paper."""

from typing import Any

import pytest

from app.domain.models import (
    Claim,
    Measurements,
    ReasonCode,
    Scale,
    VerdictConfig,
    VerdictKind,
)
from app.verdict.calibration import decide_as_judged, judge_schedule, read_unstated
from app.verdict.engine import decide
from app.verdict.results import Analysis, ClaimAnalysis

CFG = VerdictConfig(tol_rel=0.02, calibration_factor=2.0)
RAW = {"c1": "raw", "c2": "raw", "c3": "raw"}
GUESSED = ["training length", "learning rate"]


def _claim(id_: str = "c2", **changes: Any) -> Claim:
    return Claim.model_validate(
        {
            "id": id_, "text": "t", "claim_type": "RELATIVE", "metric": "test_errors",
            "higher_is_better": False, "dataset": "MNIST", "setting": "s", "reported_value": 74,
            "baseline_name": "alone", "claimed_delta": -72, "source_ref": "Sec. 3", **changes,
        }
    )  # fmt: skip


ALONE = _claim("c1", claim_type="ABSOLUTE", baseline_name=None, claimed_delta=None)


def _analysis(method: float, baseline: float, seeds: int = 3) -> Analysis:
    per_seed = [method + i for i in range(seeds)]
    base = [baseline + i for i in range(seeds)]

    def claim(b: list[float] | None) -> ClaimAnalysis:
        m = Measurements(scale=Scale.FULL, per_seed=per_seed, baseline_per_seed=b)
        return ClaimAnalysis(measurements=m, used_seeds=list(range(seeds)))

    return Analysis(exit_reason="completed", claims={"c1": claim(None), "c2": claim(base)})


def _judged(analysis: Analysis, claims: list[Claim], unstated: list[str] = GUESSED) -> Analysis:
    return judge_schedule(analysis, claims, RAW, unstated, CFG)


def _scales(analysis: Analysis) -> set[Scale]:
    return {c.measurements.scale for c in analysis.claims.values()}


def test_an_under_trained_run_never_accuses_the_paper() -> None:
    """140 errors against 74: within a factor of two, so no other rule stops it."""
    raw = _analysis(140, 300)
    assert decide(ALONE, raw.claims["c1"].measurements, CFG).kind is VerdictKind.NOT_REPRODUCED
    judged = _judged(raw, [ALONE, _claim()])
    assert judged.schedule == "below" and _scales(judged) == {Scale.REDUCED}
    assert decide(ALONE, judged.claims["c1"].measurements, CFG).kind is VerdictKind.INCONCLUSIVE


@pytest.mark.parametrize("baseline", [144, 120])  # the paper's is 146; better is no worse
def test_a_comparison_model_at_the_paper_s_level_keeps_full_scale(baseline: float) -> None:
    judged = _judged(_analysis(140, baseline), [ALONE, _claim()])
    assert judged.schedule == "reached" and _scales(judged) == {Scale.FULL}


@pytest.mark.parametrize(
    "claims", [[ALONE], [ALONE, _claim(claimed_delta=None)], [ALONE, _claim(reported_value=None)]]
)
def test_without_a_value_of_the_paper_to_reach_the_run_is_reduced(claims: list[Claim]) -> None:
    judged = _judged(_analysis(74, 146), claims)
    assert judged.schedule == "unknown" and _scales(judged) == {Scale.REDUCED}


def test_a_lowered_scale_never_makes_a_verdict_more_favourable() -> None:
    """A KAN measured 36 times off the paper's value: inconclusive at full scale, and a trend
    "reproduced at reduced scale" without this (found on the stored runs)."""
    claims = [ALONE, _claim()]
    far = _judged(_analysis(1000, 1400), claims)
    assert far.schedule == "below"
    verdict = decide_as_judged(claims[1], far.claims["c2"].measurements, CFG, far.schedule)
    assert verdict.reason is ReasonCode.IMPLAUSIBLE_GAP
    near = _judged(_analysis(140, 300), claims)
    measured = near.claims["c2"].measurements
    kind = decide_as_judged(claims[1], measured, CFG, near.schedule).kind
    assert kind is VerdictKind.REPRODUCED_AT_REDUCED_SCALE
    # planned smaller than the paper: its values may be far off, and the trend still counts
    planned = decide_as_judged(claims[1], far.claims["c2"].measurements, CFG, None)
    assert planned.kind is VerdictKind.REPRODUCED_AT_REDUCED_SCALE


def test_every_comparison_model_has_to_reach_the_paper() -> None:
    other = _claim("c3", claimed_delta=-10)  # its baseline is 84 in the paper, 144 here
    raw = _analysis(74, 144)
    raw = raw.model_copy(update={"claims": {**raw.claims, "c3": raw.claims["c2"]}})
    assert _judged(raw, [ALONE, _claim(), other]).schedule == "below"


def test_a_schedule_the_paper_states_changes_nothing() -> None:
    raw = _analysis(140, 300)
    assert _judged(raw, [ALONE, _claim()], []) is raw


def test_a_comparison_model_with_no_value_shows_nothing() -> None:
    assert _judged(_analysis(74, 146, seeds=0), [ALONE, _claim()]).schedule == "unknown"


def test_a_fraction_is_read_as_the_percent_the_paper_gives() -> None:
    claim = _claim(
        metric="top1_accuracy", higher_is_better=True, reported_value=94.0, claimed_delta=2.0,
        text="94.0% against 92.0%",
    )  # fmt: skip
    good, bad = _analysis(0, 0), _analysis(0, 0)
    for analysis, value in ((good, 0.92), (bad, 0.70)):
        m = Measurements(scale=Scale.FULL, per_seed=[0.94] * 3, baseline_per_seed=[value] * 3)
        analysis.claims["c2"] = ClaimAnalysis(measurements=m, used_seeds=[0, 1, 2])
    units = {"c2": "fraction"}
    assert judge_schedule(good, [claim], units, GUESSED, CFG).schedule == "reached"
    assert judge_schedule(bad, [claim], units, GUESSED, CFG).schedule == "below"


@pytest.mark.parametrize(
    ("text", "higher", "paper", "delta", "unit", "ours", "schedule"),
    [
        ("8.0% error against 9.5%", False, 8.0, -1.5, "fraction", 0.30, "below"),
        ("8.0% error against 9.5%", False, 8.0, -1.5, "fraction", 0.095, "reached"),
        ("8.0% error against 9.5%", False, 8.0, -1.5, "percent", 9.0, "reached"),
        ("8.0% error against 9.5%", False, 8.0, -1.5, "fraction", 0.0, "unknown"),
        ("8.0% error against 9.5%", False, 8.0, -1.5, "raw", 0.30, "unknown"),
        ("8.0 error against 9.5", False, 8.0, -1.5, "nonsense", 0.30, "unknown"),
        # a small percentage: no ratio can tell the unit, the declared one does
        ("1.4% error against 1.6%", False, 1.4, -0.2, "fraction", 0.90, "below"),
        ("0.4% error against 0.5%", False, 0.4, -0.1, "fraction", 0.30, "below"),
        ("0.4% error against 0.5%", False, 0.4, -0.1, "fraction", 0.50, "below"),
        ("0.4% error against 0.5%", False, 0.4, -0.1, "fraction", 0.0045, "reached"),
        ("error 0.4 against 0.5", False, 0.4, -0.1, "fraction", 0.30, "unknown"),  # 0.5 or 0.5%?
        ("error 0.4 against 0.5", False, 0.4, -0.1, "fraction", 0.50, "reached"),
        ("accuracy 0.94 against 0.92", True, 0.94, 0.02, "percent", 70.0, "below"),
        ("accuracy 0.94 against 0.92", True, 0.94, 0.02, "percent", 92.0, "reached"),
        ("accuracy 0.94 against 0.92", True, 0.94, 0.02, "fraction", 0.95, "reached"),
        ("accuracy 0.94 against 0.92", True, 0.94, 0.02, "fraction", 0.70, "below"),
        ("74 errors against 146", False, 74, -72, "raw", 20, "unknown"),
        # a rate declared raw, and a percent sign that belongs to another number
        ("error 1.4 against 1.6", False, 1.4, -0.2, "raw", 0.90, "unknown"),
        ("error 1.4 against 1.6", False, 1.4, -0.2, "raw", 1.5, "reached"),
        (
            "with 10% of the labels, 0.70 against 0.68",
            True,
            0.70,
            0.02,
            "fraction",
            0.01,
            "unknown",
        ),
        ("0.4% error against 0.5%", False, 0.4, -0.1, "fraction", 0.003, "reached"),
    ],
)
def test_a_value_in_another_unit_is_no_proof_of_training(
    text: str, higher: bool, paper: float, delta: float, unit: str, ours: float, schedule: str
) -> None:
    """The review found it twice: 0.30 (30% error) looked better than 9.5, then than 0.5."""
    claim = _claim(text=text, higher_is_better=higher, reported_value=paper, claimed_delta=delta)
    raw = _analysis(0, 0)
    m = Measurements(scale=Scale.FULL, per_seed=[ours] * 3, baseline_per_seed=[ours] * 3)
    raw.claims["c2"] = ClaimAnalysis(measurements=m, used_seeds=[0, 1, 2])
    assert judge_schedule(raw, [claim], {"c2": unit}, GUESSED, CFG).schedule == schedule


def test_a_fraction_metric_declared_raw_is_read_by_its_size() -> None:
    cfg = CFG.model_copy(update={"fraction_metrics": ["auroc"]})
    claim = _claim(metric="auroc", higher_is_better=True, reported_value=0.94, claimed_delta=0.02)
    for ours, schedule in ((0.93, "reached"), (0.7, "below"), (93.0, "reached")):
        raw = _analysis(ours, ours)
        raw.claims["c2"] = raw.claims["c2"].model_copy(
            update={
                "measurements": Measurements(
                    scale=Scale.FULL, per_seed=[ours] * 3, baseline_per_seed=[ours] * 3
                )
            }
        )
        assert judge_schedule(raw, [claim], {"c2": "raw"}, GUESSED, cfg).schedule == schedule


def test_a_comparison_model_that_failed_is_not_covered_by_one_that_passed() -> None:
    """Diverged on two seeds of three: the learning rate we chose is bad."""
    raw = _analysis(140, 144)
    raw = raw.model_copy(
        update={"claims": {**raw.claims, "c3": _analysis(140, 400, seeds=1).claims["c2"]}}
    )
    assert _judged(raw, [ALONE, _claim(), _claim("c3")]).schedule == "unknown"
    assert _judged(raw, [ALONE, _claim(), _claim("c3", claimed_delta=None)]).schedule == "reached"


def test_a_baseline_that_survived_on_too_few_seeds_shows_nothing() -> None:
    assert _judged(_analysis(140, 144, seeds=2), [ALONE, _claim()]).schedule == "unknown"


def test_with_the_calibration_off_nothing_shows_the_training_is_enough() -> None:
    for rule in ("calibration_factor", "implausible_ratio"):
        off = CFG.model_copy(update={rule: None})
        judged = judge_schedule(_analysis(74, 146), [_claim()], RAW, GUESSED, off)
        assert judged.schedule == "unknown"


@pytest.mark.parametrize(
    ("smoke", "unstated"),
    [
        ({}, []),  # a run from before the rule
        ({"unstated_schedule": []}, []),
        ({"unstated_schedule": ["learning rate"]}, ["learning rate"]),
        ({"unstated_schedule": None}, GUESSED),
        ({"unstated_schedule": ["x"]}, GUESSED),
        ([], GUESSED),
    ],
)
def test_what_cannot_be_read_counts_as_not_stated(smoke: Any, unstated: list[str]) -> None:
    assert read_unstated(smoke) == unstated


@pytest.mark.parametrize("huge", [1e200, -1e200])
def test_a_baseline_out_of_any_range_shows_nothing(huge: float) -> None:
    judged = _judged(_analysis(140, huge), [ALONE, _claim()])
    assert judged.schedule == "unknown" and _scales(judged) == {Scale.REDUCED}

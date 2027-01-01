"""A run whose training schedule the paper does not state (A-85). Production, 2027-01-01,
Distillation (1503.02531): SGD at a learning rate nobody gave, 1342 errors against 74, labelled
full scale. A little better trained, it would have accused a correct paper."""

from typing import Any

import pytest

from app.domain.models import Claim, Measurements, Scale, VerdictConfig, VerdictKind
from app.verdict.calibration import judge_schedule
from app.verdict.engine import decide
from app.verdict.results import Analysis, ClaimAnalysis

CFG = VerdictConfig(tol_rel=0.02, calibration_factor=2.0)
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
    return judge_schedule(analysis, claims, {}, unstated, CFG)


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


def test_with_the_calibration_off_nothing_shows_the_training_is_enough() -> None:
    off = CFG.model_copy(update={"calibration_factor": None})
    judged = judge_schedule(_analysis(74, 146), [_claim()], {}, GUESSED, off)
    assert judged.schedule == "unknown"

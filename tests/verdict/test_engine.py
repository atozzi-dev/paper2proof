"""Table-driven cases from docs/specs/verdict-engine.md (cases 1-18) plus edge cases."""

import hashlib
import math
from pathlib import Path

import pytest

from app.domain.models import (
    Claim,
    ClaimType,
    Measurements,
    ReasonCode,
    Scale,
    VerdictConfig,
    VerdictKind,
)
from app.verdict.config import config_sha256, load_verdict_config
from app.verdict.engine import MAX_METRIC_ABS, decide

ROOT = Path(__file__).resolve().parents[2]
CFG = VerdictConfig()
NAN = float("nan")


def absolute(v: float | None, *, metric: str = "accuracy", hib: bool = True) -> Claim:
    return Claim(
        id="c1",
        text="claim",
        claim_type=ClaimType.ABSOLUTE,
        metric=metric,
        higher_is_better=hib,
        dataset="d",
        setting="s",
        reported_value=v,
        source_ref="Table 1",
    )


def relative(delta: float | None) -> Claim:
    return Claim(
        id="c2",
        text="claim",
        claim_type=ClaimType.RELATIVE,
        metric="accuracy",
        higher_is_better=True,
        dataset="d",
        setting="s",
        reported_value=None,
        baseline_name="resnet18",
        claimed_delta=delta,
        source_ref="Table 2",
    )


def m(scale: Scale, values: list[float], base: list[float] | None = None) -> Measurements:
    return Measurements(scale=scale, per_seed=values, baseline_per_seed=base)


METHOD = [0.92, 0.921, 0.919]
BASE = [0.90, 0.901, 0.902]
WORSE = [b - 0.01 for b in BASE]

CASES = [
    # 1
    (
        absolute(0.941, metric="top1_accuracy"),
        m(Scale.FULL, [0.940, 0.942, 0.939]),
        VerdictConfig(tol_abs={"top1_accuracy": 0.005}),
        VerdictKind.REPRODUCED,
        None,
    ),
    # 2 better than the paper
    (absolute(0.941), m(Scale.FULL, [0.95, 0.96, 0.955]), CFG, VerdictKind.REPRODUCED, None),
    # 3
    (absolute(0.941), m(Scale.FULL, [0.85, 0.851, 0.849]), CFG, VerdictKind.NOT_REPRODUCED, None),
    # 4
    (
        absolute(0.941),
        m(Scale.FULL, [0.80, 0.95, 0.88]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.HIGH_VARIANCE,
    ),
    # 5
    (
        absolute(0.941),
        m(Scale.REDUCED, [0.85, 0.85, 0.85]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.REDUCED_SCALE_ABSOLUTE,
    ),
    # 6
    (relative(0.017), m(Scale.FULL, METHOD, BASE), CFG, VerdictKind.REPRODUCED, None),
    # 7
    (
        relative(0.017),
        m(Scale.REDUCED, METHOD, BASE),
        CFG,
        VerdictKind.REPRODUCED_AT_REDUCED_SCALE,
        None,
    ),
    # 8
    (relative(0.017), m(Scale.FULL, WORSE, BASE), CFG, VerdictKind.NOT_REPRODUCED, None),
    # 9
    (
        relative(0.017),
        m(Scale.REDUCED, WORSE, BASE),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.REDUCED_SCALE_CONTRADICTS,
    ),
    # 10 loss, lower is better
    (
        absolute(0.30, metric="loss", hib=False),
        m(Scale.FULL, [0.29, 0.30, 0.31]),
        CFG,
        VerdictKind.REPRODUCED,
        None,
    ),
    # 11
    (
        absolute(0.941),
        m(Scale.FULL, [0.94, 0.94]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.INSUFFICIENT_SEEDS,
    ),
    # 12
    (
        absolute(None),
        m(Scale.FULL, [0.94, 0.94, 0.94]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.UNDERSPECIFIED_CLAIM,
    ),
    # 13
    (
        absolute(0.941),
        m(Scale.FULL, [0.94, NAN, 0.94]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.RUNTIME_ERROR,
    ),
    # 14 a percent claim measured as a fraction: 100 times off
    (
        absolute(94.1),
        m(Scale.FULL, [0.940, 0.941, 0.939]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.IMPLAUSIBLE_GAP,
    ),
    # 15 mean 0.277 with a wide CI: the gap, not the variance
    (
        absolute(0.9),
        m(Scale.FULL, [0.01, 0.02, 0.8]),
        CFG,
        VerdictKind.INCONCLUSIVE,
        ReasonCode.IMPLAUSIBLE_GAP,
    ),
    # 16 a falsified claim, 0.90 of the paper's value
    (absolute(0.990), m(Scale.FULL, [0.894, 0.895, 0.896]), CFG, VerdictKind.NOT_REPRODUCED, None),
    # 17 exactly k = 2 times off: inside the band
    (
        absolute(2.0, metric="score"),
        m(Scale.FULL, [1.0, 1.0, 1.0]),
        CFG,
        VerdictKind.NOT_REPRODUCED,
        None,
    ),
    # 18 opposite signs: no ratio
    (absolute(0.5), m(Scale.FULL, [-2.0, -2.1, -1.9]), CFG, VerdictKind.NOT_REPRODUCED, None),
]


@pytest.mark.parametrize(
    ("claim", "meas", "cfg", "kind", "reason"),
    CASES,
    ids=[f"case{i}" for i in range(1, len(CASES) + 1)],
)
def test_spec_cases(
    claim: Claim,
    meas: Measurements,
    cfg: VerdictConfig,
    kind: VerdictKind,
    reason: ReasonCode | None,
) -> None:
    verdict = decide(claim, meas, cfg)
    assert verdict.kind is kind
    assert verdict.reason is reason


def test_relative_without_baseline_is_underspecified() -> None:
    verdict = decide(relative(0.017), m(Scale.FULL, METHOD), CFG)
    assert verdict.reason is ReasonCode.UNDERSPECIFIED_CLAIM


def test_relative_without_delta_means_just_better() -> None:
    assert decide(relative(None), m(Scale.FULL, METHOD, BASE), CFG).kind is VerdictKind.REPRODUCED


def test_relative_positive_but_below_rho_delta_is_high_variance() -> None:
    # Improvement ~0.019 is clearly > 0 but far below rho * 0.1 = 0.05.
    verdict = decide(relative(0.1), m(Scale.FULL, METHOD, BASE), CFG)
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.HIGH_VARIANCE)


def test_infinite_baseline_is_a_runtime_error() -> None:
    meas = m(Scale.FULL, METHOD, [0.9, math.inf, 0.9])
    assert decide(relative(0.017), meas, CFG).reason is ReasonCode.RUNTIME_ERROR


def test_values_too_large_to_be_a_metric_are_a_runtime_error() -> None:
    """Finite but absurd: 1e200 would overflow the variance; no real metric gets near it."""
    meas = m(Scale.FULL, [1e200, -1e200, 1e200])
    assert decide(absolute(0.941), meas, CFG).reason is ReasonCode.RUNTIME_ERROR
    assert decide(absolute(0.941), m(Scale.FULL, [MAX_METRIC_ABS] * 3), CFG).reason is not (
        ReasonCode.RUNTIME_ERROR
    )


def test_numbers_are_reported_in_the_original_direction() -> None:
    verdict = decide(
        absolute(0.30, metric="loss", hib=False), m(Scale.FULL, [0.29, 0.30, 0.31]), CFG
    )
    assert verdict.mean == pytest.approx(0.30)
    assert verdict.ci_low is not None and verdict.ci_high is not None
    assert verdict.ci_low < 0.30 < verdict.ci_high
    assert verdict.tolerance == {"w": pytest.approx(0.006), "v": 0.30}


def test_deterministic_runs_have_a_zero_width_interval() -> None:
    verdict = decide(absolute(0.85), m(Scale.FULL, [0.85, 0.85, 0.85]), CFG)
    assert verdict.kind is VerdictKind.REPRODUCED
    assert verdict.std == 0
    assert verdict.ci_low == verdict.ci_high == pytest.approx(0.85)


def test_reduced_absolute_still_reports_numbers() -> None:
    verdict = decide(absolute(0.941), m(Scale.REDUCED, [0.85, 0.86, 0.84]), CFG)
    assert verdict.mean == pytest.approx(0.85)
    assert verdict.n_seeds == 3


def test_relative_tolerance_reports_rho_and_delta() -> None:
    verdict = decide(relative(0.017), m(Scale.FULL, METHOD, BASE), CFG)
    assert verdict.tolerance == {"rho": 0.5, "delta": 0.017}
    assert verdict.mean == pytest.approx(0.019)


def test_reported_std_widens_the_absolute_tolerance() -> None:
    claim = absolute(0.941).model_copy(update={"reported_std": 0.05})
    verdict = decide(claim, m(Scale.FULL, [0.85, 0.851, 0.849]), CFG)
    assert verdict.kind is VerdictKind.REPRODUCED  # w = 2 * 0.05 = 0.1 covers the gap
    assert verdict.tolerance["w"] == pytest.approx(0.1)


NO_GAP_RULE = VerdictConfig(
    implausible_ratio=None, calibration_factor=None
)  # what the verdict was before the rule
PLANTED = [  # the canary set's falsified claims (production eval, 2026-10-29): wrong, not broken
    (absolute(0.990), [0.894, 0.895, 0.896]),
    (absolute(0.920), [0.845, 0.846, 0.847]),
    (absolute(1.300, metric="rmse", hib=False), [1.428, 1.429, 1.430]),
    (absolute(0.900), [0.79, 0.80, 0.81]),
    (absolute(0.910), [0.82, 0.83, 0.84]),
]


@pytest.mark.parametrize(("claim", "values"), PLANTED)
def test_a_claim_off_by_tens_of_percent_is_still_not_reproduced(
    claim: Claim, values: list[float]
) -> None:
    assert decide(claim, m(Scale.FULL, values), CFG).kind is VerdictKind.NOT_REPRODUCED


@pytest.mark.parametrize(
    ("claim", "values"),
    [
        (absolute(94.1), [0.940, 0.941, 0.939]),  # percent claim, fraction measured: ratio 0.01
        (absolute(94.1), [10.0, 10.0, 10.0]),  # a diverged run (chance on 10 classes), scaled
        (absolute(0.30, metric="loss", hib=False), [1.2, 1.25, 1.3]),  # 4 times the paper's loss
        (absolute(-0.5, metric="log_lik"), [-3.0, -3.1, -2.9]),  # both negative, 6 times off
    ],
)
def test_a_measured_value_more_than_k_times_off_is_an_implausible_gap(
    claim: Claim, values: list[float]
) -> None:
    """Broken training or a unit mismatch, not evidence against the paper: never an accusation."""
    assert decide(claim, m(Scale.FULL, values), NO_GAP_RULE).kind is VerdictKind.NOT_REPRODUCED
    verdict = decide(claim, m(Scale.FULL, values), CFG)
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP)
    assert verdict.mean == pytest.approx(sum(values) / 3)  # the numbers are still reported
    assert verdict.ci_low is not None and verdict.ci_high is not None
    assert verdict.tolerance["v"] == claim.reported_value


def test_a_wide_interval_far_off_the_paper_names_the_gap_not_the_variance() -> None:
    claim, values = absolute(0.9), [0.01, 0.02, 0.8]  # mean 0.277: more than twice lower
    assert decide(claim, m(Scale.FULL, values), NO_GAP_RULE).reason is ReasonCode.HIGH_VARIANCE
    assert decide(claim, m(Scale.FULL, values), CFG).reason is ReasonCode.IMPLAUSIBLE_GAP


@pytest.mark.parametrize(
    ("claim", "values"),
    [
        (absolute(0.5), [-2.0, -2.1, -1.9]),  # opposite signs: no ratio to speak of
        (absolute(0.9), [0.0, 0.1, -0.1]),  # a zero mean, and not every seed at zero
        (absolute(0.0), [-1.0, -1.1, -0.9]),  # a zero paper value
        (absolute(2.0, metric="score"), [1.0, 1.0, 1.0]),  # exactly k times: inside the band
    ],
)
def test_no_gap_rule_without_a_same_sign_ratio_beyond_k(claim: Claim, values: list[float]) -> None:
    assert decide(claim, m(Scale.FULL, values), CFG).kind is VerdictKind.NOT_REPRODUCED


@pytest.mark.parametrize(
    "claim",
    [
        absolute(74.0, metric="test_errors", hib=False),
        absolute(1.6, metric="error_rate", hib=False),
        absolute(-0.5, metric="log_lik"),
        absolute(94.1),
        absolute(0.9),
    ],
)
def test_exactly_zero_at_every_seed_is_no_evidence_either_way(claim: Claim) -> None:
    """A-89: a script that measures nothing reports zero errors, better than any paper, or an
    accuracy of zero, worse than any."""
    zeros = m(Scale.FULL, [0.0, 0.0, -0.0])
    before = VerdictKind.NOT_REPRODUCED if claim.higher_is_better else VerdictKind.REPRODUCED
    if claim.metric != "log_lik":
        assert decide(claim, zeros, NO_GAP_RULE).kind is before
    verdict = decide(claim, zeros, CFG)
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP)
    assert verdict.mean == 0 and verdict.tolerance["v"] == claim.reported_value


@pytest.mark.parametrize(
    ("claim", "values"),
    [
        (absolute(74.0, metric="test_errors", hib=False), [0.0, 0.0, 1.0]),  # it counts something
        (absolute(0.0, metric="test_errors", hib=False), [0.0, 0.0, 0.0]),  # the paper's own zero
        (  # within the paper's own spread
            absolute(0.5, metric="error", hib=False).model_copy(update={"reported_std": 0.3}),
            [0.0, 0.0, 0.0],
        ),
    ],
)
def test_a_zero_that_can_be_real_is_still_a_reproduction(claim: Claim, values: list[float]) -> None:
    assert decide(claim, m(Scale.FULL, values), CFG).kind is VerdictKind.REPRODUCED


def test_a_relative_claim_whose_method_measures_exactly_zero_at_every_seed() -> None:
    claim = relative_with_value(74.0, -72.0, metric="test_errors")
    meas = m(Scale.FULL, [0.0, 0.0, 0.0], [80.0, 81.0, 82.0])
    assert decide(claim, meas, NO_GAP_RULE).kind is VerdictKind.REPRODUCED
    verdict = decide(claim, meas, CFG)
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP)
    assert verdict.tolerance["method_mean"] == 0


def test_the_gap_rule_leaves_other_outcomes_alone() -> None:
    """REPRODUCED (far better than the paper: P3) and reduced scale keep their verdict."""
    assert decide(absolute(0.25), m(Scale.FULL, [0.9, 0.91, 0.89]), CFG).kind is (
        VerdictKind.REPRODUCED
    )
    reduced = decide(absolute(94.1), m(Scale.REDUCED, [0.940, 0.941, 0.939]), CFG)
    assert reduced.reason is ReasonCode.REDUCED_SCALE_ABSOLUTE
    relative_reversal = decide(relative(0.017), m(Scale.FULL, [0.5, 0.51, 0.49], BASE), CFG)
    assert relative_reversal.kind is VerdictKind.NOT_REPRODUCED  # RELATIVE: no ratio rule


def relative_with_value(
    v: float, delta: float, *, metric: str = "rmse", hib: bool = False
) -> Claim:
    return relative(delta).model_copy(
        update={"reported_value": v, "metric": metric, "higher_is_better": hib}
    )


# production, 2026-10-30: KAN against an MLP on a stand-in function, not the Jacobian elliptic
# functions the claim is about: the direction held, the method's own RMSE was 36 times the paper's
KAN = relative_with_value(0.000133, -0.000515)
KAN_RMSE = [0.005386560185047304, 0.004936504655575021, 0.004095082553245369]
MLP_RMSE = [0.18271744410400606, 0.1246651639379085, 0.13689873141162687]


def test_a_relative_claim_whose_method_value_is_k_times_off_is_an_implausible_gap() -> None:
    """The direction alone cannot reproduce a claim on an experiment that is not the paper's."""
    measured = m(Scale.FULL, KAN_RMSE, MLP_RMSE)
    assert decide(KAN, measured, NO_GAP_RULE).kind is VerdictKind.REPRODUCED
    verdict = decide(KAN, measured, CFG)
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP)
    diffs = [x - b for x, b in zip(KAN_RMSE, MLP_RMSE, strict=True)]
    assert verdict.mean == pytest.approx(sum(diffs) / 3)  # still the difference
    assert verdict.tolerance["method_mean"] == pytest.approx(sum(KAN_RMSE) / 3)
    assert verdict.tolerance["rho"] == CFG.rho


def test_a_relative_gap_also_replaces_an_accusation() -> None:
    reversed_far_off = m(Scale.FULL, MLP_RMSE, KAN_RMSE)  # the method worse, 1000 times off
    assert decide(KAN, reversed_far_off, NO_GAP_RULE).kind is VerdictKind.NOT_REPRODUCED
    assert decide(KAN, reversed_far_off, CFG).reason is ReasonCode.IMPLAUSIBLE_GAP


@pytest.mark.parametrize(
    ("claim", "method", "base", "kind"),
    [  # the method's value close to the paper's: the rule never fires
        (relative_with_value(0.972, 0.126, metric="accuracy", hib=True), [0.97, 0.971, 0.969],
         [0.845, 0.846, 0.844], VerdictKind.REPRODUCED),
        (relative_with_value(0.966, 0.02, metric="accuracy", hib=True), [0.94, 0.941, 0.939],
         [0.967, 0.968, 0.966], VerdictKind.NOT_REPRODUCED),
        # 94.1% against a fraction: a unit mismatch (100 times), not another experiment
        (relative_with_value(94.1, 1.7, metric="accuracy", hib=True), [0.90, 0.901, 0.899],
         [0.93, 0.931, 0.929], VerdictKind.NOT_REPRODUCED),
    ],
)  # fmt: skip
def test_no_relative_gap_near_the_papers_value_or_off_by_a_percent_factor(
    claim: Claim, method: list[float], base: list[float], kind: VerdictKind
) -> None:
    assert decide(claim, m(Scale.FULL, method, base), CFG).kind is kind


def test_no_relative_gap_without_a_method_value_or_at_reduced_scale() -> None:
    """A reduced run is expected to land elsewhere; without the paper's value there is no ratio."""
    reduced = decide(KAN, m(Scale.REDUCED, KAN_RMSE, MLP_RMSE), CFG)
    assert reduced.kind is VerdictKind.REPRODUCED_AT_REDUCED_SCALE
    no_value = KAN.model_copy(update={"reported_value": None})
    assert decide(no_value, m(Scale.FULL, KAN_RMSE, MLP_RMSE), CFG).kind is VerdictKind.REPRODUCED
    assert decide(KAN, m(Scale.FULL, KAN_RMSE, MLP_RMSE), NO_GAP_RULE).reason is None


def test_the_implausible_ratio_is_configured() -> None:
    assert VerdictConfig().implausible_ratio == 2.0  # configs written before the rule still load
    assert decide(absolute(0.9), m(Scale.FULL, [0.5, 0.5, 0.5]), CFG).kind is (
        VerdictKind.NOT_REPRODUCED
    )
    narrow = VerdictConfig(implausible_ratio=1.5)  # 0.9 / 0.5 = 1.8 is outside [1/1.5, 1.5]
    assert decide(absolute(0.9), m(Scale.FULL, [0.5, 0.5, 0.5]), narrow).reason is (
        ReasonCode.IMPLAUSIBLE_GAP
    )
    # production, 2026-10-29: NMU's 98% success measured at 34% by a reimplementation trained far
    # less than the paper (ratio 2.9) was an accusation under k = 3
    assert decide(
        absolute(98.0, metric="success_rate"), m(Scale.FULL, [30.0, 34.0, 38.0]), CFG
    ).reason is (ReasonCode.IMPLAUSIBLE_GAP)
    for bad in (1.0, 0.5, -3.0):
        with pytest.raises(ValueError, match="implausible_ratio"):
            VerdictConfig(implausible_ratio=bad)


def test_the_calibration_factor_is_configured() -> None:
    assert VerdictConfig().calibration_factor == 2.0  # configs written before the rule still load
    assert load_verdict_config(ROOT / "config" / "verdict.yaml").calibration_factor == 2.0
    assert VerdictConfig(calibration_factor=None).calibration_factor is None  # disabled
    for bad in (0.0, 0.5, -1.0, math.inf, math.nan):  # below 1 is inside the tolerance
        with pytest.raises(ValueError, match="calibration_factor"):
            VerdictConfig(calibration_factor=bad)


def test_load_verdict_config_reads_the_repo_file() -> None:
    cfg = load_verdict_config()
    assert cfg.tol_abs["top1_accuracy"] == 0.005
    assert cfg.implausible_ratio == 2.0
    assert cfg == load_verdict_config(ROOT / "config" / "verdict.yaml")


def test_config_sha256_hashes_the_file_bytes() -> None:
    expected = hashlib.sha256((ROOT / "config" / "verdict.yaml").read_bytes()).hexdigest()
    assert config_sha256() == expected
    assert config_sha256(ROOT / "config" / "verdict.yaml") == expected


@pytest.mark.parametrize("ratio", [math.inf, -math.inf, math.nan, 1.0, 0.5])
def test_the_gap_ratio_must_be_finite_and_above_one(ratio: float) -> None:
    """None disables the rule; inf would write Infinity (not JSON) into verdict.json."""
    with pytest.raises(ValueError):
        VerdictConfig(implausible_ratio=ratio)


def test_a_disabled_gap_rule_round_trips_as_json() -> None:
    import json

    dumped = json.dumps(
        VerdictConfig(implausible_ratio=None).model_dump(mode="json"), allow_nan=False
    )
    assert json.loads(dumped)["implausible_ratio"] is None


@pytest.mark.parametrize("field", ["reported_value", "reported_std", "claimed_delta"])
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, 1e300])
def test_a_claim_with_a_non_finite_number_is_underspecified(field: str, bad: float) -> None:
    """The Reader's JSON is untrusted: reported_std 1e999 made the tolerance infinite and
    gave REPRODUCED for any measurement (security review, 2026-10-29)."""
    claim = absolute(0.9).model_copy(update={"reported_std": 0.01})
    if field == "claimed_delta":
        claim = claim.model_copy(
            update={"claim_type": ClaimType.RELATIVE, "baseline_name": "b", "claimed_delta": 0.1}
        )
    claim = claim.model_copy(update={field: bad})
    base = [0.0, 0.0, 0.0] if claim.claim_type is ClaimType.RELATIVE else None
    measured = Measurements(scale=Scale.FULL, per_seed=[0.0, 0.0, 0.0], baseline_per_seed=base)
    verdict = decide(claim, measured, CFG)
    assert verdict.kind is VerdictKind.INCONCLUSIVE
    assert verdict.reason is ReasonCode.UNDERSPECIFIED_CLAIM


# --- baseline calibration (spec: Baseline calibration, cases 19-24) -----------------------


def relative_valued(delta: float, reported: float, *, hib: bool = True) -> Claim:
    """A RELATIVE claim whose paper also gives the method's own value: its baseline is known."""
    return relative(delta).model_copy(update={"reported_value": reported, "higher_is_better": hib})


PAPER = relative_valued(0.017, 0.941)  # the paper's baseline: 0.924, band 2 * 0.02 * 0.924
LOW_BASE = [0.80, 0.801, 0.802]
NO_CALIBRATION = VerdictConfig(calibration_factor=None)


def test_19_a_baseline_below_the_paper_s_takes_no_reproduced_verdict_away() -> None:
    """Set A, 2026-11-13: two true RELATIVE claims lost their REPRODUCED because the paper's own
    method value was the planted false number, which moved the derived baseline. The anchor is
    too weak to take a verdict away: it only stops an accusation."""
    verdict = decide(PAPER, m(Scale.FULL, [0.82, 0.821, 0.819], LOW_BASE), CFG)
    assert (verdict.kind, verdict.reason) == (VerdictKind.REPRODUCED, None)
    assert "baseline_mean" not in verdict.tolerance


def test_20_a_baseline_below_the_paper_s_never_accuses() -> None:
    verdict = decide(PAPER, m(Scale.FULL, [b - 0.01 for b in LOW_BASE], LOW_BASE), CFG)
    assert (verdict.kind, verdict.reason) == (
        VerdictKind.INCONCLUSIVE,
        ReasonCode.BASELINE_MISMATCH,
    )
    assert verdict.tolerance["baseline_paper"] == pytest.approx(0.924)
    assert verdict.tolerance["baseline_mean"] == pytest.approx(0.801)


def test_21_a_baseline_above_the_paper_s_changes_nothing() -> None:
    base = [0.95, 0.951, 0.952]
    verdict = decide(PAPER, m(Scale.FULL, [b - 0.01 for b in base], base), CFG)
    assert verdict.kind is VerdictKind.NOT_REPRODUCED
    assert "baseline_mean" not in verdict.tolerance


def test_22_a_baseline_inside_the_band_is_full_scale() -> None:
    verdict = decide(PAPER, m(Scale.FULL, [0.94, 0.941, 0.939], [0.92, 0.921, 0.922]), CFG)
    assert verdict.kind is VerdictKind.REPRODUCED
    assert "baseline_mean" not in verdict.tolerance


def test_23_a_fraction_against_a_percent_is_not_a_baseline_mismatch() -> None:
    claim = relative_valued(1.7, 94.1)
    verdict = decide(claim, m(Scale.FULL, [0.941, 0.942, 0.940], [0.924, 0.925, 0.923]), CFG)
    assert "baseline_mean" not in verdict.tolerance


def test_24_the_calibration_can_be_disabled() -> None:
    low = m(Scale.FULL, [b - 0.01 for b in LOW_BASE], LOW_BASE)
    assert decide(PAPER, low, NO_CALIBRATION).kind is VerdictKind.NOT_REPRODUCED


def test_calibration_follows_the_metric_direction() -> None:
    """RMSE, lower is better, with the KAN paper's numbers (2026-10-30): an MLP baseline at
    0.020 against the paper's 0.000648 is worse, and a method that loses to it must not
    accuse the paper. The method gap rule comes first when it applies."""
    claim = relative_valued(-0.000515, 0.000133, hib=False)
    meas = m(Scale.FULL, [0.030, 0.031, 0.029], [0.021, 0.020, 0.020])
    assert decide(claim, meas, CFG).reason is ReasonCode.IMPLAUSIBLE_GAP
    verdict = decide(claim, meas, VerdictConfig(implausible_ratio=None))
    assert verdict.reason is ReasonCode.BASELINE_MISMATCH
    assert verdict.tolerance["baseline_paper"] == pytest.approx(0.000648)
    better = m(Scale.FULL, [0.030, 0.031, 0.029], [0.0005, 0.0006, 0.0004])  # below the paper's
    assert decide(claim, better, VerdictConfig(implausible_ratio=None)).kind is (
        VerdictKind.NOT_REPRODUCED
    )


def test_calibration_needs_the_paper_s_method_value_and_its_delta() -> None:
    low = m(Scale.FULL, [b - 0.01 for b in LOW_BASE], LOW_BASE)
    assert decide(relative(0.017), low, CFG).kind is VerdictKind.NOT_REPRODUCED  # no value
    no_delta = PAPER.model_copy(update={"claimed_delta": None})
    assert decide(no_delta, low, CFG).kind is VerdictKind.NOT_REPRODUCED


def test_calibration_leaves_a_reduced_run_and_high_variance_alone() -> None:
    reduced = decide(PAPER, m(Scale.REDUCED, [0.82, 0.821, 0.819], LOW_BASE), CFG)
    assert reduced.kind is VerdictKind.REPRODUCED_AT_REDUCED_SCALE
    assert "baseline_mean" not in reduced.tolerance
    noisy = decide(PAPER, m(Scale.FULL, [0.70, 0.90, 0.80], LOW_BASE), CFG)
    assert noisy.reason is ReasonCode.HIGH_VARIANCE


def test_25_a_fraction_against_a_percent_keeps_its_accusation() -> None:
    """The unit excuse at work: the paper's baseline is 92.4 (percent), ours 0.924 (a
    fraction). Without the excuse this NOT_REPRODUCED would become a BASELINE_MISMATCH."""
    claim = relative_valued(1.7, 94.1)
    verdict = decide(claim, m(Scale.FULL, [0.90, 0.901, 0.899], [0.924, 0.925, 0.923]), CFG)
    assert verdict.kind is VerdictKind.NOT_REPRODUCED
    assert "baseline_mean" not in verdict.tolerance


# --- a claimed tie (spec: A claimed tie, cases 25-32) ---------------------------------------

REPO_CFG = load_verdict_config(ROOT / "config" / "verdict.yaml")
TIE_BASE = [0.990, 0.991, 0.992]


def tie(reported: float | None, *, metric: str = "auc", hib: bool = True) -> Claim:
    return relative(0.0).model_copy(
        update={"reported_value": reported, "metric": metric, "higher_is_better": hib}
    )


def shifted(by: float, base: list[float] = TIE_BASE, scale: Scale = Scale.FULL) -> Measurements:
    return m(scale, [b + by for b in base], base)


@pytest.mark.parametrize(
    ("measured", "kind", "reason"),
    [
        (shifted(-0.001), VerdictKind.REPRODUCED, None),  # 25
        (shifted(0.0), VerdictKind.REPRODUCED, None),
        (shifted(0.001), VerdictKind.REPRODUCED, None),
        (shifted(-0.01), VerdictKind.NOT_REPRODUCED, None),  # 26
        (shifted(0.01, [0.98, 0.981, 0.982]), VerdictKind.INCONCLUSIVE, ReasonCode.TIE_EXCEEDED),
        (  # 28: the mean is inside the band, the interval is not
            m(Scale.FULL, [0.986, 0.990, 0.985], TIE_BASE),
            VerdictKind.INCONCLUSIVE,
            ReasonCode.HIGH_VARIANCE,
        ),
        (shifted(-0.001, scale=Scale.REDUCED), VerdictKind.REPRODUCED_AT_REDUCED_SCALE, None),
        (
            shifted(-0.01, scale=Scale.REDUCED),
            VerdictKind.INCONCLUSIVE,
            ReasonCode.REDUCED_SCALE_CONTRADICTS,
        ),
    ],
)
def test_25_to_29_a_claimed_tie(
    measured: Measurements, kind: VerdictKind, reason: ReasonCode | None
) -> None:
    verdict = decide(tie(0.995), measured, REPO_CFG)
    assert (verdict.kind, verdict.reason) == (kind, reason)
    assert verdict.tolerance == {"tie": 0.005, "delta": 0.0}


def test_the_production_ties_do_not_accuse_the_paper() -> None:
    """2026-12-29: EBM against two models at 0.995 AUROC, both NOT_REPRODUCED for gaps of 0.0042
    and 0.0012. These are ten seeds with the same mean and standard deviation."""
    for mean, kind in (
        (-0.0041667, VerdictKind.INCONCLUSIVE),
        (-0.0011905, VerdictKind.REPRODUCED),
    ):
        std = 0.0012195164626048716
        step = std * math.sqrt(9 / 10)
        diffs = [mean + step, mean - step] * 5
        verdict = decide(
            tie(0.995), m(Scale.FULL, [0.99 + d for d in diffs], [0.99] * 10), REPO_CFG
        )
        assert verdict.std == pytest.approx(std)
        assert verdict.kind is kind


def test_a_tie_follows_the_metric_direction() -> None:
    claim = tie(0.10, metric="rmse", hib=False)  # no tol_abs: 2% of the paper's value
    base = [0.100, 0.101, 0.099]
    assert decide(claim, shifted(0.001, base), REPO_CFG).kind is VerdictKind.REPRODUCED
    worse = decide(claim, shifted(0.01, base), REPO_CFG)
    assert worse.kind is VerdictKind.NOT_REPRODUCED
    assert worse.mean == pytest.approx(0.01)
    assert worse.tolerance["tie"] == pytest.approx(0.002)
    assert decide(claim, shifted(-0.01, base), REPO_CFG).reason is ReasonCode.TIE_EXCEEDED


@pytest.mark.parametrize("scale", list(Scale))
def test_30_two_undertrained_models_do_not_show_the_paper_s_tie(scale: Scale) -> None:
    base = [0.60, 0.601, 0.602]
    for by in (0.0, -0.05):
        verdict = decide(tie(0.995), shifted(by, base, scale), REPO_CFG)
        if scale is Scale.REDUCED and by < 0:
            assert verdict.reason is ReasonCode.REDUCED_SCALE_CONTRADICTS
            continue
        assert verdict.reason is ReasonCode.BASELINE_MISMATCH
        assert verdict.tolerance["baseline_paper"] == 0.995


@pytest.mark.parametrize("scale", list(Scale))
def test_31_a_tie_in_percent(scale: Scale) -> None:
    claim = tie(99.5)
    points = [99.0, 99.1, 99.2]
    inside = decide(claim, shifted(-0.4, points, scale), REPO_CFG)
    assert inside.reason is None and inside.tolerance["tie"] == pytest.approx(0.5)
    # fractions the scale alignment did not convert: the band is in points, so it means nothing
    assert decide(claim, shifted(-0.2, scale=scale), REPO_CFG).reason is ReasonCode.IMPLAUSIBLE_GAP
    assert decide(claim, shifted(0.0, scale=scale), REPO_CFG).reason is ReasonCode.IMPLAUSIBLE_GAP


def test_a_metric_in_points_keeps_its_own_tolerance() -> None:
    verdict = decide(tie(30.0, metric="bleu"), shifted(-0.2, [30.0, 30.1, 29.9]), REPO_CFG)
    assert (verdict.kind, verdict.tolerance["tie"]) == (VerdictKind.REPRODUCED, 0.5)


@pytest.mark.parametrize("claim", [tie(None), tie(0.0, metric="rmse")])
def test_32_a_tie_without_a_band_is_underspecified(claim: Claim) -> None:
    verdict = decide(claim, shifted(-0.01), REPO_CFG)
    assert verdict.reason is ReasonCode.UNDERSPECIFIED_CLAIM


def test_a_missing_delta_is_still_just_better() -> None:
    claim = tie(0.995).model_copy(update={"claimed_delta": None})
    assert decide(claim, shifted(-0.001), REPO_CFG).kind is VerdictKind.NOT_REPRODUCED
    assert decide(claim, shifted(0.001), REPO_CFG).kind is VerdictKind.REPRODUCED


@pytest.mark.parametrize("scale", [Scale.FULL, Scale.REDUCED])
@pytest.mark.parametrize("value", [0.0, 1.0, 0.91])
def test_a_method_equal_to_its_baseline_at_every_seed_is_inconclusive(
    scale: Scale, value: float
) -> None:
    """A-74. Distillation (production, 2026-12-29): an empty test set gave 0 errors to both
    models. Two trained models never agree to the last bit at every seed: the script compares a
    model with itself, or measures nothing."""
    verdict = decide(relative(0.017), m(scale, [value] * 3, [value] * 3), CFG)
    assert (verdict.kind, verdict.reason) == (
        VerdictKind.INCONCLUSIVE,
        ReasonCode.IDENTICAL_VALUES,
    )
    assert (verdict.mean, verdict.std) == (0.0, 0.0)  # the numbers are still reported


def test_identical_values_that_differ_between_seeds_are_inconclusive_too() -> None:
    verdict = decide(relative(0.017), m(Scale.FULL, BASE, BASE), CFG)
    assert verdict.reason is ReasonCode.IDENTICAL_VALUES


def test_one_seed_apart_is_judged_as_before() -> None:
    method = [BASE[0] - 0.001, *BASE[1:]]
    assert decide(relative(0.017), m(Scale.FULL, method, BASE), CFG).reason is not (
        ReasonCode.IDENTICAL_VALUES
    )


def test_a_claimed_tie_may_measure_the_same_value() -> None:
    tie = relative(0.0).model_copy(update={"reported_value": 0.91})
    verdict = decide(tie, m(Scale.FULL, [0.91] * 3, [0.91] * 3), CFG)
    assert verdict.reason is not ReasonCode.IDENTICAL_VALUES


# --- the paper says the method is worse (spec: A claimed loss, cases 33-37, A-79) -------------

# NAU, production 2026-12-31: "NMU reaches a 98% success rate vs 100%, 2 points lower".
LOSS = relative(-2.0).model_copy(update={"metric": "success_rate", "reported_value": 98.0})
LOSS_BASE = [99.0, 99.5, 100.0]


@pytest.mark.parametrize("scale", list(Scale))
@pytest.mark.parametrize(
    ("by", "reason"),
    [
        (-2.0, None),  # 33: as the paper says
        (1.0, ReasonCode.BETTER_THAN_CLAIMED),  # 34: the opposite, as measured in production
        (-0.5, ReasonCode.HIGH_VARIANCE),  # 35: worse, by less than half of the claimed loss
    ],
)
def test_33_to_35_a_claimed_loss(scale: Scale, by: float, reason: ReasonCode | None) -> None:
    verdict = decide(LOSS, shifted(by, LOSS_BASE, scale), REPO_CFG)
    shown = (
        VerdictKind.REPRODUCED if scale is Scale.FULL else VerdictKind.REPRODUCED_AT_REDUCED_SCALE
    )
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE if reason else shown, reason)
    assert verdict.mean == pytest.approx(by)  # in the claim's own direction
    assert verdict.tolerance == {"rho": 0.5, "delta": -2.0}


def test_36_a_claimed_loss_on_a_lower_is_better_metric() -> None:
    """Distillation: the student makes 74 test errors, its teacher 67."""
    claim = relative(7.0).model_copy(
        update={"metric": "errors", "higher_is_better": False, "reported_value": 74.0}
    )
    base = [66.0, 67.0, 68.0]
    more = decide(claim, m(Scale.FULL, [73.0, 75.0, 74.0], base), REPO_CFG)
    assert more.kind is VerdictKind.REPRODUCED
    assert more.ci_low is not None and more.ci_high is not None
    assert 0 < more.ci_low < 7 < more.ci_high
    fewer = decide(claim, m(Scale.FULL, [60.0, 62.0, 61.0], base), REPO_CFG)
    assert fewer.reason is ReasonCode.BETTER_THAN_CLAIMED


def test_37_a_claimed_loss_keeps_the_other_guards() -> None:
    same = decide(LOSS, m(Scale.FULL, LOSS_BASE, LOSS_BASE), REPO_CFG)
    assert same.reason is ReasonCode.IDENTICAL_VALUES
    broken = decide(LOSS, m(Scale.FULL, [10.0, 11.0, 12.0], LOSS_BASE), REPO_CFG)
    assert broken.reason is ReasonCode.IMPLAUSIBLE_GAP


def test_a_delta_extracted_with_the_wrong_sign_accuses_nobody() -> None:
    """Production: "reduce the test RMSE by 1.164" came out as +1.164 on a lower-is-better metric.
    The method did reduce it: no evidence against the paper."""
    claim = relative(1.164).model_copy(update={"metric": "rmse", "higher_is_better": False})
    verdict = decide(claim, m(Scale.FULL, [1.8, 1.9, 1.85], [3.0, 3.1, 3.0]), REPO_CFG)
    assert (verdict.kind, verdict.reason) == (
        VerdictKind.INCONCLUSIVE,
        ReasonCode.BETTER_THAN_CLAIMED,
    )

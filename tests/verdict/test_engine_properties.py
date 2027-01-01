"""Properties P1-P13 from docs/specs/verdict-engine.md (Hypothesis, 500 examples each)."""

import math

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from app.domain.models import (
    Claim,
    ClaimType,
    Measurements,
    ReasonCode,
    Scale,
    VerdictConfig,
    VerdictKind,
)
from app.verdict.engine import decide, is_tie
from app.verdict.explanation import template_explanation
from app.verdict.facts import judge_facts

CFG = VerdictConfig()
NO_GAP_RULE = VerdictConfig(implausible_ratio=None, calibration_factor=None)
GAP_ONLY = VerdictConfig(
    calibration_factor=None
)  # P8 isolates the gap rule  # the verdict before the gap rule
K = CFG.implausible_ratio
EXAMPLES = settings(max_examples=500, deadline=None)

value = st.floats(min_value=-100, max_value=100, allow_nan=False, allow_subnormal=False)
# Metric values with a realistic resolution (1e-4). Used where the test itself transforms the
# data: with arbitrary floats, spreading [0.25, 0.25 + 1e-93] rounds the tiny difference away and
# the "spread" data is no longer the same data (a rounding artefact of the test, not the engine).
grid_value = st.integers(min_value=-1_000_000, max_value=1_000_000).map(lambda i: i / 10_000)
small_pos = st.floats(min_value=1e-3, max_value=10, allow_nan=False)


@st.composite
def claims(draw: st.DrawFn, claim_type: ClaimType | None = None) -> Claim:
    kind = claim_type or draw(st.sampled_from(list(ClaimType)))
    return Claim(
        id="c",
        text="t",
        claim_type=kind,
        metric=draw(st.sampled_from(["accuracy", "loss", "f1", "bleu"])),
        higher_is_better=draw(st.booleans()),
        dataset="d",
        setting="s",
        reported_value=draw(value) if kind is ClaimType.ABSOLUTE else draw(st.none() | value),
        reported_std=draw(st.none() | st.floats(min_value=0, max_value=5)),
        baseline_name="b" if kind is ClaimType.RELATIVE else None,
        claimed_delta=draw(st.none() | value) if kind is ClaimType.RELATIVE else None,
        source_ref="Table 1",
    )


@st.composite
def cases(
    draw: st.DrawFn, scale: Scale | None = None, values: st.SearchStrategy[float] = value
) -> tuple[Claim, Measurements]:
    claim = draw(claims())
    k = draw(st.integers(min_value=3, max_value=8))
    per_seed = draw(st.lists(values, min_size=k, max_size=k))
    base = (
        draw(st.lists(values, min_size=k, max_size=k))
        if claim.claim_type is ClaimType.RELATIVE
        else None
    )
    meas = Measurements(
        scale=scale or draw(st.sampled_from(list(Scale))), per_seed=per_seed, baseline_per_seed=base
    )
    return claim, meas


@EXAMPLES
@given(cases(scale=Scale.REDUCED))
def test_p1_no_false_accusation_at_reduced_scale(case: tuple[Claim, Measurements]) -> None:
    claim, meas = case
    assert decide(claim, meas, CFG).kind is not VerdictKind.NOT_REPRODUCED


def _spread(values: list[float], factor: float) -> list[float]:
    centre = sum(values) / len(values)
    return [centre + factor * (v - centre) for v in values]


@EXAMPLES
@given(cases(scale=Scale.FULL, values=grid_value), st.floats(min_value=1.5, max_value=10))
def test_p2_more_variance_never_turns_into_not_reproduced(
    case: tuple[Claim, Measurements], factor: float
) -> None:
    claim, meas = case
    verdict = decide(claim, meas, CFG)
    if verdict.reason is not ReasonCode.HIGH_VARIANCE:
        return
    base = meas.baseline_per_seed
    spread = Measurements(
        scale=meas.scale,
        per_seed=_spread(meas.per_seed, factor),
        baseline_per_seed=_spread(base, factor) if base is not None else None,
    )
    assert decide(claim, spread, CFG).kind is not VerdictKind.NOT_REPRODUCED


@EXAMPLES
@given(st.data(), st.floats(min_value=1e-3, max_value=10))
def test_p3_better_is_never_worse(data: st.DataObject, eps: float) -> None:
    claim = data.draw(claims(ClaimType.ABSOLUTE)).model_copy(update={"higher_is_better": True})
    k = data.draw(st.integers(min_value=3, max_value=8))
    per_seed = data.draw(st.lists(value, min_size=k, max_size=k))
    meas = Measurements(scale=Scale.FULL, per_seed=per_seed)
    if decide(claim, meas, CFG).kind is not VerdictKind.REPRODUCED:
        return
    better = Measurements(scale=Scale.FULL, per_seed=[v + eps for v in per_seed])
    assume(any(better.per_seed) or not _measured_nothing(claim, better))  # its own rule (A-89)
    assert decide(claim, better, CFG).kind is VerdictKind.REPRODUCED


def _measured_nothing(claim: Claim, meas: Measurements) -> bool:
    """A-89's premise, from the inputs: 0 at every seed, and a paper value that is not 0 within
    the tolerance."""
    v = claim.reported_value
    if v is None or any(meas.per_seed):
        return False
    w = max(CFG.tol_rel * abs(v), CFG.tol_abs.get(claim.metric, CFG.default_tol_abs))
    if claim.claim_type is ClaimType.ABSOLUTE:
        w = max(w, 2 * (claim.reported_std or 0.0))
    return abs(v) > w


@st.composite
def zero_cases(draw: st.DrawFn) -> tuple[Claim, Measurements]:
    claim = draw(claims(draw(st.sampled_from(list(ClaimType)))))
    k = draw(st.integers(min_value=3, max_value=8))
    base = draw(st.lists(value, min_size=k, max_size=k))
    relative = claim.claim_type is ClaimType.RELATIVE
    return claim, Measurements(
        scale=Scale.FULL, per_seed=[0.0] * k, baseline_per_seed=base if relative else None
    )


@EXAMPLES
@given(zero_cases())
def test_p16_exactly_zero_at_every_seed_is_no_evidence(case: tuple[Claim, Measurements]) -> None:
    claim, meas = case
    assume(_measured_nothing(claim, meas))
    verdict = decide(claim, meas, CFG)
    assert verdict.kind is VerdictKind.INCONCLUSIVE
    assert judge_facts(claim, verdict) and template_explanation(verdict, claim)  # no ratio


def _negate(x: float | None) -> float | None:
    return None if x is None else -x


@EXAMPLES
@given(cases())
def test_p4_direction_symmetry(case: tuple[Claim, Measurements]) -> None:
    claim, meas = case
    flipped_claim = claim.model_copy(
        update={
            "higher_is_better": not claim.higher_is_better,
            "reported_value": _negate(claim.reported_value),
            "claimed_delta": _negate(claim.claimed_delta),
        }
    )
    base = meas.baseline_per_seed
    flipped = Measurements(
        scale=meas.scale,
        per_seed=[-v for v in meas.per_seed],
        baseline_per_seed=[-b for b in base] if base is not None else None,
    )
    assert decide(flipped_claim, flipped, CFG).kind is decide(claim, meas, CFG).kind


@EXAMPLES
@given(cases())
def test_p5_purity(case: tuple[Claim, Measurements]) -> None:
    claim, meas = case
    before = (claim.model_dump(), meas.model_dump())
    assert decide(claim, meas, CFG) == decide(claim, meas, CFG)
    assert (claim.model_dump(), meas.model_dump()) == before


@EXAMPLES
@given(cases(), st.integers(min_value=0, max_value=2))
def test_p6_reason_iff_inconclusive(case: tuple[Claim, Measurements], drop: int) -> None:
    claim, meas = case
    # Also exercise the early exits: fewer seeds than min_seeds.
    short = Measurements(
        scale=meas.scale,
        per_seed=meas.per_seed[: len(meas.per_seed) - drop],
        baseline_per_seed=(
            meas.baseline_per_seed[: len(meas.per_seed) - drop]
            if meas.baseline_per_seed is not None
            else None
        ),
    )
    verdict = decide(claim, short, CFG)
    assert (verdict.reason is not None) == (verdict.kind is VerdictKind.INCONCLUSIVE)


def _far_off(claim: Claim, meas: Measurements) -> bool:
    """P7's premise, from the inputs: the mean of the measurements and the paper's value have
    the same sign, neither is zero, and one is more than k times the other."""
    v = claim.reported_value
    mean = math.fsum(meas.per_seed) / len(meas.per_seed)
    if v is None or v == 0 or mean == 0 or (v > 0) != (mean > 0):
        return False
    return abs(mean) > K * abs(v) or abs(v) > K * abs(mean)


@st.composite
def far_off_cases(draw: st.DrawFn) -> tuple[Claim, Measurements]:
    """An ABSOLUTE claim measured k times off or more, either way, at any scale."""
    reported = draw(value.filter(lambda x: abs(x) >= 1e-3))
    claim = draw(claims(ClaimType.ABSOLUTE)).model_copy(update={"reported_value": reported})
    factor = draw(st.floats(min_value=K * 1.01, max_value=1000))
    centre = reported * factor if draw(st.booleans()) else reported / factor
    k = draw(st.integers(min_value=3, max_value=8))
    jitter = st.floats(min_value=-0.004, max_value=0.004)  # keeps the mean beyond k
    per_seed = [centre * (1 + draw(jitter)) for _ in range(k)]
    return claim, Measurements(scale=draw(st.sampled_from(list(Scale))), per_seed=per_seed)


@EXAMPLES
@given(far_off_cases())
def test_p7_a_value_k_times_off_is_never_an_accusation(case: tuple[Claim, Measurements]) -> None:
    claim, meas = case
    assume(_far_off(claim, meas))
    assert decide(claim, meas, CFG).kind is not VerdictKind.NOT_REPRODUCED


@EXAMPLES
@given(st.one_of(cases(), far_off_cases(), zero_cases()))
def test_p8_the_gap_rule_only_replaces_an_accusation_or_high_variance(
    case: tuple[Claim, Measurements],
) -> None:
    claim, meas = case
    assume(not is_tie(claim))  # a tie's gap applies at any scale (spec: A claimed tie)
    before, after = decide(claim, meas, NO_GAP_RULE), decide(claim, meas, GAP_ONLY)
    if after == before:
        return
    zeros = _measured_nothing(claim, meas)  # A-89
    assert meas.scale is Scale.FULL and (zeros or _far_off(claim, meas))
    if claim.claim_type is ClaimType.ABSOLUTE and zeros:
        assert before.kind in (VerdictKind.REPRODUCED, VerdictKind.NOT_REPRODUCED)
    elif claim.claim_type is ClaimType.ABSOLUTE:
        assert before.kind is VerdictKind.NOT_REPRODUCED or before.reason is (
            ReasonCode.HIGH_VARIANCE
        )
    assert (after.kind, after.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP)
    tolerance = {k: v for k, v in after.tolerance.items() if k != "method_mean"}
    restored = {"kind": before.kind, "reason": before.reason, "tolerance": tolerance}
    assert after.model_copy(update=restored) == before


@st.composite
def far_off_relative_cases(draw: st.DrawFn) -> tuple[Claim, Measurements]:
    """A RELATIVE claim whose method is measured k times off the paper's value for it, and not
    by a factor of 100 (a percent/fraction mismatch), at full scale."""
    reported = draw(value.filter(lambda x: abs(x) >= 1e-3))
    claim = draw(claims(ClaimType.RELATIVE)).model_copy(update={"reported_value": reported})
    # 1% clear of the factor-100 excuse on both sides: the jitter below moves the mean by up
    # to 0.4%, enough to carry a factor of 49.95 across 100 / K (found by Hypothesis)
    factor = draw(
        st.floats(min_value=K * 1.01, max_value=1000).filter(
            lambda f: not 0.99 * 100 / K <= f <= 1.01 * 100 * K
        )
    )
    centre = reported * factor if draw(st.booleans()) else reported / factor
    k = draw(st.integers(min_value=3, max_value=8))
    jitter = st.floats(min_value=-0.004, max_value=0.004)
    per_seed = [centre * (1 + draw(jitter)) for _ in range(k)]
    base = draw(st.lists(value, min_size=k, max_size=k))
    return claim, Measurements(scale=Scale.FULL, per_seed=per_seed, baseline_per_seed=base)


@EXAMPLES
@given(far_off_relative_cases())
def test_p9_a_relative_method_k_times_off_is_an_implausible_gap(
    case: tuple[Claim, Measurements],
) -> None:
    claim, meas = case
    assume(_far_off(claim, meas))
    verdict = decide(claim, meas, CFG)
    assume(verdict.reason is not ReasonCode.RUNTIME_ERROR)
    assert (verdict.kind, verdict.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP)


NO_CALIBRATION = VerdictConfig(calibration_factor=None)  # the verdict before the calibration


@st.composite
def anchored_cases(draw: st.DrawFn) -> tuple[Claim, Measurements]:
    """A RELATIVE claim at full scale whose paper gives the method's value and the delta."""
    claim = draw(claims(ClaimType.RELATIVE)).model_copy(
        update={"reported_value": draw(value), "claimed_delta": draw(value)}
    )
    k = draw(st.integers(min_value=3, max_value=8))
    return claim, Measurements(
        scale=Scale.FULL,
        per_seed=draw(st.lists(value, min_size=k, max_size=k)),
        baseline_per_seed=draw(st.lists(value, min_size=k, max_size=k)),
    )


def _anchor(claim: Claim, meas: Measurements) -> tuple[float, float, float]:
    """(sign, our baseline mean, the paper's baseline), computed as decide() does."""
    assert claim.reported_value is not None and claim.claimed_delta is not None
    assert meas.baseline_per_seed is not None
    sign = 1.0 if claim.higher_is_better else -1.0
    ours = math.fsum(meas.baseline_per_seed) / len(meas.baseline_per_seed)
    return sign, ours, claim.reported_value - claim.claimed_delta


def _band(claim: Claim, v: float) -> float:
    assert CFG.calibration_factor is not None
    return CFG.calibration_factor * max(
        CFG.tol_rel * abs(v), CFG.tol_abs.get(claim.metric, CFG.default_tol_abs)
    )


@EXAMPLES
@given(anchored_cases())
def test_p10_a_baseline_below_the_papers_never_accuses(
    case: tuple[Claim, Measurements],
) -> None:
    claim, meas = case
    sign, ours, paper = _anchor(claim, meas)
    assume(sign * ours < sign * paper - _band(claim, paper))
    assume(abs(100 * ours - paper) > _band(claim, paper))  # not a fraction against a percent
    assume(abs(ours - 100 * paper) > _band(claim, 100 * paper))
    assert decide(claim, meas, CFG).kind is not VerdictKind.NOT_REPRODUCED


@EXAMPLES
@given(anchored_cases())
def test_p11_a_baseline_at_or_above_the_papers_changes_nothing(
    case: tuple[Claim, Measurements],
) -> None:
    claim, meas = case
    sign, ours, paper = _anchor(claim, meas)
    assume(sign * ours >= sign * paper)
    assert decide(claim, meas, CFG) == decide(claim, meas, NO_CALIBRATION)


@EXAMPLES
@given(anchored_cases())
def test_p12_the_calibration_only_replaces_an_accusation(
    case: tuple[Claim, Measurements],
) -> None:
    """Compared with the rule switched off, a verdict is unchanged or was NOT_REPRODUCED and
    is now INCONCLUSIVE/BASELINE_MISMATCH with the same numbers."""
    claim, meas = case
    assume(not is_tie(claim))  # it takes a tie's REPRODUCED away too (spec: A claimed tie)
    before, after = decide(claim, meas, NO_CALIBRATION), decide(claim, meas, CFG)
    if after == before:
        return
    assert before.kind is VerdictKind.NOT_REPRODUCED
    assert (after.kind, after.reason) == (VerdictKind.INCONCLUSIVE, ReasonCode.BASELINE_MISMATCH)
    extra = ("baseline_mean", "baseline_paper")
    tolerance = {k: v for k, v in after.tolerance.items() if k not in extra}
    restored = {"kind": before.kind, "reason": before.reason, "tolerance": tolerance}
    assert after.model_copy(update=restored) == before


@EXAMPLES
@given(cases(values=grid_value), st.sampled_from([0.5, 2.0, 60.0, -3.0]))
def test_p13_a_tie_never_accuses_inside_its_band(
    case: tuple[Claim, Measurements], reported: float
) -> None:
    claim, meas = case
    assume(claim.claim_type is ClaimType.RELATIVE)
    claim = claim.model_copy(update={"claimed_delta": 0.0, "reported_value": reported})
    verdict = decide(claim, meas, CFG)
    if verdict.ci_low is None or verdict.ci_high is None:
        return
    w = verdict.tolerance["tie"]
    low, high = verdict.ci_low, verdict.ci_high
    if verdict.kind is VerdictKind.NOT_REPRODUCED:
        assert meas.scale is Scale.FULL
        assert high < -w if claim.higher_is_better else low > w
    if verdict.kind in (VerdictKind.REPRODUCED, VerdictKind.REPRODUCED_AT_REDUCED_SCALE):
        assert -w <= low <= high <= w


@EXAMPLES
@given(cases(), value.filter(lambda x: x != 0))
def test_p14_a_claimed_loss_is_never_an_accusation(
    case: tuple[Claim, Measurements], delta: float
) -> None:
    """And it is reproduced only by a method measured worse than its baseline (A-79)."""
    claim, meas = case
    assume(claim.claim_type is ClaimType.RELATIVE)
    loss = -abs(delta) if claim.higher_is_better else abs(delta)
    base = meas.baseline_per_seed
    assert base is not None
    verdict = decide(claim.model_copy(update={"claimed_delta": loss}), meas, CFG)
    assert verdict.kind is not VerdictKind.NOT_REPRODUCED
    if verdict.kind is not VerdictKind.INCONCLUSIVE:
        sign = 1.0 if claim.higher_is_better else -1.0
        # the differences themselves: two sums hide one far smaller than the values
        gaps = [m - b for m, b in zip(meas.per_seed, base, strict=True)]
        assert sign * math.fsum(gaps) < 0


@EXAMPLES
@given(
    claims(ClaimType.RELATIVE),
    st.sampled_from([0.5, 2.0, 60.0]),
    st.sampled_from([-0.2, -0.05, 0.05, 0.2]),
    st.sampled_from(list(Scale)),
)
def test_p15_the_papers_own_numbers_reproduce_it(
    claim: Claim, reported: float, part: float, scale: Scale
) -> None:
    """Measuring exactly what the paper says is never held against it, whichever side it
    favours (A-79: a claimed loss of 2 points, measured as such, was NOT_REPRODUCED)."""
    delta = part * reported
    claim = claim.model_copy(update={"reported_value": reported, "claimed_delta": delta})
    noise = [0.999, 1.0, 1.001]
    base = [(reported - delta) * x for x in noise]
    meas = Measurements(scale=scale, per_seed=[b + delta for b in base], baseline_per_seed=base)
    expected = (
        VerdictKind.REPRODUCED if scale is Scale.FULL else VerdictKind.REPRODUCED_AT_REDUCED_SCALE
    )
    assert decide(claim, meas, CFG).kind is expected

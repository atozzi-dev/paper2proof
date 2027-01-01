"""Deterministic verdict engine (docs/specs/verdict-engine.md).

`decide()` is a pure function of claim, measurements and config: no I/O, no randomness, no LLM.
It is deliberately asymmetric: "inconclusive" is easy to reach, "not reproduced" is not.
"""

import math

from scipy.stats import t as student_t

from app.domain.models import (
    Claim,
    ClaimType,
    Measurements,
    ReasonCode,
    Scale,
    Verdict,
    VerdictConfig,
    VerdictKind,
)

# No real metric comes near this; anything larger would overflow the variance below.
MAX_METRIC_ABS = 1e100


def _inconclusive(reason: ReasonCode, n_seeds: int) -> Verdict:
    return Verdict(
        kind=VerdictKind.INCONCLUSIVE,
        reason=reason,
        n_seeds=n_seeds,
        mean=None,
        std=None,
        ci_low=None,
        ci_high=None,
        tolerance={},
    )


def _implausible_gap(mean: float, reported: float, k: float) -> bool:
    """Same sign, both non-zero, and one more than k times the other. A wrong claim is off by a
    few to tens of percent; a gap of several times is a broken experiment or a unit mismatch
    (count vs rate, fraction vs percent). Multiplied, not divided: no overflow, no zero."""
    if mean == 0 or reported == 0 or (mean > 0) != (reported > 0):
        return False
    return abs(mean) > k * abs(reported) or abs(reported) > k * abs(mean)


def _implausible_method(mean: float, reported: float, k: float) -> bool:
    """A RELATIVE claim's method measured k times off the paper's own value for it: the
    experiment is not the paper's (another task, data or scale), so its direction proves
    nothing. A factor of 100 is a fraction against a percent the scale alignment could not
    fix (the delta alone decides the unit), not another experiment: not a gap here."""
    return all(
        _implausible_gap(m, v, k)
        for m, v in ((mean, reported), (100 * mean, reported), (mean, 100 * reported))
    )


def _paper_baseline(claim: Claim) -> float | None:
    """The paper's own baseline of a RELATIVE claim, in the raw direction: known when the paper
    gives both the method's value and the delta."""
    if claim.reported_value is None or claim.claimed_delta is None:
        return None
    return claim.reported_value - claim.claimed_delta


def _below_paper(ours: float, paper: float, sign: float, claim: Claim, cfg: VerdictConfig) -> bool:
    """Our baseline is worse than the paper's by more than the calibration band: the experiment
    is below the paper's level, so it cannot accuse the paper. One-sided: a baseline
    better than the paper's is no evidence against our run (a paper that understates its
    baseline is the claim to catch). A fraction against a percent is a unit mismatch, excused
    only when the value times 100 lands on the paper's, never by merely being better."""
    if cfg.calibration_factor is None:
        return False
    if sign * ours >= sign * paper - _band(paper, claim, cfg):
        return False
    return not _other_unit(ours, paper, claim, cfg)


def _band(value: float, claim: Claim, cfg: VerdictConfig) -> float:
    """The calibration band around a paper's value."""
    tolerance = max(cfg.tol_rel * abs(value), cfg.tol_abs.get(claim.metric, cfg.default_tol_abs))
    return (cfg.calibration_factor or 0.0) * tolerance


def _other_unit(ours: float, paper: float, claim: Claim, cfg: VerdictConfig) -> bool:
    """The same value, one as a fraction and the other in percent."""
    return abs(100 * ours - paper) <= _band(paper, claim, cfg) or abs(ours - 100 * paper) <= _band(
        100 * paper, claim, cfg
    )


def baseline_reaches_paper(
    claim: Claim, measurements: Measurements, cfg: VerdictConfig
) -> bool | None:
    """Whether a RELATIVE claim's baseline, as measured, reaches the paper's own value for it
    (A-85); None when that cannot be told: too few seeds, or a value so much better than the
    paper's that it is another unit or another experiment, which proves nothing."""
    paper, ours = _paper_baseline(claim), measurements.baseline_per_seed
    k = cfg.implausible_ratio
    if cfg.calibration_factor is None or k is None or paper is None or ours is None:
        return None
    if len(ours) < cfg.min_seeds:
        return None
    if not all(math.isfinite(x) and abs(x) <= MAX_METRIC_ABS for x in (paper, *ours)):
        return None
    sign = 1.0 if claim.higher_is_better else -1.0
    mean = math.fsum(ours) / len(ours)
    if _below_paper(mean, paper, sign, claim, cfg):
        return False
    comparable = mean == paper or (mean * paper > 0 and not _implausible_gap(mean, paper, k))
    if comparable or _other_unit(mean, paper, claim, cfg):
        return True
    return None


def is_tie(claim: Claim) -> bool:
    """The paper says the two are equal: a delta of 0, not a missing one ("just better")."""
    return claim.claim_type is ClaimType.RELATIVE and claim.claimed_delta == 0


def is_loss(claim: Claim) -> bool:
    """The claim, as extracted, says the method is worse than its baseline (A-79)."""
    delta = claim.claimed_delta
    if claim.claim_type is not ClaimType.RELATIVE or delta is None or delta == 0:
        return False
    return (delta > 0) != claim.higher_is_better


def _tie_band(claim: Claim, cfg: VerdictConfig) -> float | None:
    """How far apart two tied values may be, in the paper's own unit. None when the paper gives
    no value: neither the unit nor the size of a gap that matters is known."""
    if claim.reported_value is None:
        return None
    level = abs(claim.reported_value)
    w = cfg.tol_abs.get(claim.metric)
    if w is None:
        w = max(cfg.tol_rel * level, cfg.default_tol_abs)
    elif claim.metric in cfg.fraction_metrics and level > 1:  # stated in percent
        w *= 100
    return w if w > 0 else None


def _judge_tie(
    ci_low: float, ci_high: float, w: float, full: bool
) -> tuple[VerdictKind, ReasonCode | None]:
    if ci_low >= -w and ci_high <= w:
        return (VerdictKind.REPRODUCED if full else VerdictKind.REPRODUCED_AT_REDUCED_SCALE), None
    if ci_high < -w:
        if full:
            return VerdictKind.NOT_REPRODUCED, None
        return VerdictKind.INCONCLUSIVE, ReasonCode.REDUCED_SCALE_CONTRADICTS
    if ci_low > w:
        return VerdictKind.INCONCLUSIVE, ReasonCode.TIE_EXCEEDED
    return VerdictKind.INCONCLUSIVE, ReasonCode.HIGH_VARIANCE


def decide(claim: Claim, measurements: Measurements, cfg: VerdictConfig) -> Verdict:
    n = len(measurements.per_seed)
    base = measurements.baseline_per_seed
    if claim.claim_type is ClaimType.ABSOLUTE and claim.reported_value is None:
        return _inconclusive(ReasonCode.UNDERSPECIFIED_CLAIM, n)
    if claim.claim_type is ClaimType.RELATIVE and base is None:
        return _inconclusive(ReasonCode.UNDERSPECIFIED_CLAIM, n)
    stated = (claim.reported_value, claim.reported_std, claim.claimed_delta)  # untrusted input
    if not all(x is None or (math.isfinite(x) and abs(x) <= MAX_METRIC_ABS) for x in stated):
        return _inconclusive(ReasonCode.UNDERSPECIFIED_CLAIM, n)
    band = _tie_band(claim, cfg) if is_tie(claim) else None
    if is_tie(claim) and band is None:
        return _inconclusive(ReasonCode.UNDERSPECIFIED_CLAIM, n)
    if n < cfg.min_seeds:
        return _inconclusive(ReasonCode.INSUFFICIENT_SEEDS, n)
    raw = [*measurements.per_seed, *(base or [])]
    if not all(math.isfinite(x) and abs(x) <= MAX_METRIC_ABS for x in raw):
        return _inconclusive(ReasonCode.RUNTIME_ERROR, n)

    # Normalize direction: after this, higher is better everywhere.
    # A claimed loss is judged in the paper's direction: after this, positive is what it says.
    loss = is_loss(claim)
    sign = 1.0 if claim.higher_is_better != loss else -1.0
    if claim.claim_type is ClaimType.RELATIVE and base is not None:
        values = [sign * x - sign * b for x, b in zip(measurements.per_seed, base, strict=True)]
    else:
        values = [sign * x for x in measurements.per_seed]

    mean = math.fsum(values) / n
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    half = 0.0 if std == 0 else float(student_t.ppf((1 + cfg.confidence) / 2, df=n - 1))
    half *= std / math.sqrt(n)
    ci_low, ci_high = mean - half, mean + half

    reported = claim.reported_value
    if claim.claim_type is ClaimType.ABSOLUTE and reported is not None:
        v = sign * reported
        w = max(
            2 * (claim.reported_std or 0.0),
            cfg.tol_rel * abs(v),
            cfg.tol_abs.get(claim.metric, cfg.default_tol_abs),
        )
        tolerance = {"w": w, "v": reported}
        if measurements.scale is Scale.REDUCED:
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.REDUCED_SCALE_ABSOLUTE
        elif mean >= v - w:
            kind, reason = VerdictKind.REPRODUCED, None
        elif cfg.implausible_ratio is not None and _implausible_gap(mean, v, cfg.implausible_ratio):
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP
        elif ci_high < v - w:
            kind, reason = VerdictKind.NOT_REPRODUCED, None
        else:
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.HIGH_VARIANCE
    else:  # RELATIVE (an ABSOLUTE claim without a value returned above)
        delta = sign * (claim.claimed_delta or 0.0)
        tolerance = {"rho": cfg.rho, "delta": claim.claimed_delta or 0.0}
        full = measurements.scale is Scale.FULL
        own = math.fsum(measurements.per_seed) / n  # the method's own value, as measured
        if band is not None:
            tolerance = {"tie": band, "delta": 0.0}
            kind, reason = _judge_tie(ci_low, ci_high, band, full)
        elif ci_low > 0 and mean >= cfg.rho * delta:
            kind = VerdictKind.REPRODUCED if full else VerdictKind.REPRODUCED_AT_REDUCED_SCALE
            reason = None
        elif ci_high <= 0 and loss:  # better than the paper says: nothing to accuse it of
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.BETTER_THAN_CLAIMED
        elif ci_high <= 0:
            kind = VerdictKind.NOT_REPRODUCED if full else VerdictKind.INCONCLUSIVE
            reason = None if full else ReasonCode.REDUCED_SCALE_CONTRADICTS
        else:
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.HIGH_VARIANCE
        # A tie's band is in the paper's unit: a factor of 100 is no excuse, at any scale. And two
        # under-trained models tie at chance level: below the paper's level it shows nothing.
        far_off = _implausible_gap if band is not None else _implausible_method
        if band is None and measurements.per_seed == base:
            # Two models never agree to the last bit at every seed: the script compared a model
            # with itself or measured nothing (an empty test set), so no trend was tested (A-74).
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.IDENTICAL_VALUES
        elif (
            (full or band is not None)
            and reported is not None
            and cfg.implausible_ratio is not None
            and far_off(own, reported, cfg.implausible_ratio)
        ):
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.IMPLAUSIBLE_GAP
            tolerance["method_mean"] = own
        elif (
            # at full scale only, and never takes a verdict away, except a tie's
            (kind is VerdictKind.NOT_REPRODUCED or (band is not None and reason is None))
            and (paper_b := _paper_baseline(claim)) is not None
            and _below_paper(ours_b := math.fsum(base or []) / n, paper_b, sign, claim, cfg)
        ):
            kind, reason = VerdictKind.INCONCLUSIVE, ReasonCode.BASELINE_MISMATCH
            tolerance["baseline_mean"], tolerance["baseline_paper"] = ours_b, paper_b

    # Report numbers in the claim's original direction.
    lo, hi = (ci_low, ci_high) if sign > 0 else (-ci_high, -ci_low)
    return Verdict(
        kind=kind,
        reason=reason,
        n_seeds=n,
        mean=sign * mean,
        std=std,
        ci_low=lo,
        ci_high=hi,
        tolerance=tolerance,
    )

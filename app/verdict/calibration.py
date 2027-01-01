"""Whether a run whose training schedule the paper does not state is at full scale (A-85,
docs/specs/execution-contracts.md §6.1): only when its comparison models reach the values the
paper gives for them. Pure: it can lower a scale, never raise one."""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from app.domain.models import (
    Claim,
    ClaimType,
    Measurements,
    Scale,
    Verdict,
    VerdictConfig,
    VerdictKind,
)
from app.verdict.engine import (
    MAX_METRIC_ABS,
    calibration_band,
    decide,
    implausible_gap,
    paper_baseline,
)
from app.verdict.results import Analysis, ClaimAnalysis, Schedule

TRAINING_LENGTH, LEARNING_RATE = "training length", "learning rate"
SCHEDULE_PARTS = (TRAINING_LENGTH, LEARNING_RATE)
# The paper writes its values in percent, or may: then a raw value is not comparable.
_PERCENT = re.compile(r"%|\bper ?cent|\bpct\b|\bpercentage", re.IGNORECASE)


def read_unstated(smoke: Any) -> list[str]:
    """`unstated_schedule` of smoke_result.json. Without the field: a run from before the rule.
    Anything we did not write counts as a schedule nobody stated."""
    if isinstance(smoke, dict) and smoke.get("unstated_schedule", []) == []:
        return []
    raw = smoke.get("unstated_schedule") if isinstance(smoke, dict) else None
    known = [part for part in SCHEDULE_PARTS if isinstance(raw, list) and part in raw]
    return known or list(SCHEDULE_PARTS)


def judge_schedule(
    analysis: Analysis,
    claims: Sequence[Claim],
    units: Mapping[str, str],
    unstated: Sequence[str],
    cfg: VerdictConfig,
) -> Analysis:
    """For a run planned at full scale. `units`: what finish declared for each claim's values."""
    if not unstated:
        return analysis
    # Every baseline the paper gives a value for: one that failed is not covered by another.
    shown = [
        _reached(claim, analysis.claims[claim.id], units.get(claim.id, ""), cfg)
        for claim in claims
        if claim.claim_type is ClaimType.RELATIVE
        and claim.id in analysis.claims
        and paper_baseline(claim) is not None
    ]
    schedule: Schedule = "unknown"
    if shown and all(shown):
        schedule = "reached"
    elif False in shown:
        schedule = "below"
    if schedule == "reached":
        return analysis.model_copy(update={"schedule": schedule})
    reduced = {ref: _reduced(claim) for ref, claim in analysis.claims.items()}
    return analysis.model_copy(update={"schedule": schedule, "claims": reduced})


def decide_as_judged(
    claim: Claim, measurements: Measurements, cfg: VerdictConfig, schedule: Schedule | None
) -> Verdict:
    """decide(), except that a scale `judge_schedule` lowered never makes the verdict more
    favourable: what is inconclusive at the scale the run was planned at (a method several times
    off the paper's value) stays so, for its own reason."""
    if schedule in ("below", "unknown"):
        planned = measurements.model_copy(update={"scale": Scale.FULL})
        verdict = decide(claim, planned, cfg)
        if verdict.kind is VerdictKind.INCONCLUSIVE:
            return verdict
    return decide(claim, measurements, cfg)


def _reached(claim: Claim, analysed: ClaimAnalysis, unit: str, cfg: VerdictConfig) -> bool | None:
    """Whether a baseline reaches the paper's value for it; None when that cannot be told: too few
    seeds, a unit that does not fit, or a value so much better that it is another experiment."""
    paper, ours = paper_baseline(claim), analysed.measurements.baseline_per_seed or []
    k = cfg.implausible_ratio
    if cfg.calibration_factor is None or k is None or paper is None or len(ours) < cfg.min_seeds:
        return None
    if not all(math.isfinite(x) and abs(x) <= MAX_METRIC_ABS for x in (paper, *ours)):
        return None
    mean = math.fsum(ours) / len(ours)
    if unit == "raw" and claim.metric in cfg.fraction_metrics:
        unit = "fraction" if abs(mean) <= 1 else "percent"
    if unit not in ("raw", "fraction", "percent"):
        return None
    marked = _PERCENT.search(claim.text) is not None
    large = max(abs(paper), abs(claim.reported_value or 0.0)) > 1
    value = mean
    other: float | None = None  # the value in the unit the paper's may be in instead
    if unit == "raw":
        if marked:  # the paper gives a rate, the script something else
            return None
        other = 100 * mean if large and abs(mean) <= 1 else None  # a rate declared raw
    else:
        percent = mean * 100 if unit == "fraction" else mean
        value = percent if marked or large else percent / 100
        if not large:  # the percent sign may belong to another number of the text
            other = percent / 100 if marked else percent
    band = calibration_band(paper, claim, cfg)
    if abs(value - paper) <= band:
        return True
    sign = 1.0 if claim.higher_is_better else -1.0
    if sign * value < sign * paper:
        return False
    # Better than the paper's: it has to be in the other reading too.
    if other is not None and sign * other < sign * paper - band:
        return None
    return True if value * paper > 0 and not implausible_gap(value, paper, k) else None


def _reduced(claim: ClaimAnalysis) -> ClaimAnalysis:
    measurements = claim.measurements.model_copy(update={"scale": Scale.REDUCED})
    return claim.model_copy(update={"measurements": measurements})

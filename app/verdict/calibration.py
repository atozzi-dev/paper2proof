"""Whether a run whose training schedule the paper does not state is at full scale (A-85,
docs/specs/execution-contracts.md §6.1): only when its comparison models reach the values the
paper gives for them. Pure: it can lower a scale, never raise one."""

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
from app.verdict.engine import baseline_reaches_paper, decide
from app.verdict.results import Analysis, ClaimAnalysis, Schedule
from app.verdict.scale import MetricUnit, align_to_claim

TRAINING_LENGTH, LEARNING_RATE = "training length", "learning rate"
SCHEDULE_PARTS = (TRAINING_LENGTH, LEARNING_RATE)
_UNITS: dict[str, MetricUnit] = {"fraction": "fraction", "percent": "percent", "raw": "raw"}


def read_unstated(smoke: Any) -> list[str]:
    """`unstated_schedule` of smoke_result.json. Missing: a run from before the rule. Anything
    we did not write counts as a schedule nobody stated."""
    raw = smoke.get("unstated_schedule") if isinstance(smoke, dict) else None
    if raw is None or raw == []:
        return []
    known = [part for part in SCHEDULE_PARTS if isinstance(raw, list) and part in raw]
    return known or list(SCHEDULE_PARTS)


def judge_schedule(
    analysis: Analysis,
    claims: Sequence[Claim],
    units: Mapping[str, str],
    unstated: Sequence[str],
    cfg: VerdictConfig,
) -> Analysis:
    """`units`: what finish declared for each claim's values."""
    full = any(c.measurements.scale is Scale.FULL for c in analysis.claims.values())
    if not unstated or not full:  # a run already at reduced scale has its own reasons
        return analysis
    shown = [
        reached
        for claim in claims
        if claim.claim_type is ClaimType.RELATIVE and claim.id in analysis.claims
        if (reached := _reached(claim, analysis.claims[claim.id], units, cfg)) is not None
    ]
    schedule: Schedule = "unknown" if not shown else "reached" if all(shown) else "below"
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


def _reached(
    claim: Claim, analysed: ClaimAnalysis, units: Mapping[str, str], cfg: VerdictConfig
) -> bool | None:
    unit = _UNITS.get(units.get(claim.id, ""))
    return baseline_reaches_paper(claim, align_to_claim(claim, analysed.measurements, unit)[0], cfg)


def _reduced(claim: ClaimAnalysis) -> ClaimAnalysis:
    measurements = claim.measurements.model_copy(update={"scale": Scale.REDUCED})
    return claim.model_copy(update={"measurements": measurements})

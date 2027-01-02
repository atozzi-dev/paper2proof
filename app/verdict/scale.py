"""Percent vs fraction, before decide(): a paper's "94.1%" and a script's 0.941 are the same
number on two scales, and comparing them as written gives a false NOT_REPRODUCED.

Deterministic, from two declared facts and never from the measured values:
- the metric's unit, declared by the Coder at `finish` and checked there against the smoke
  values (fraction in [0, 1], percent in [0, 100], raw for anything else);
- whether the claim is in percent: its own number is followed by %, "percent", "per cent",
  "points" or "pp" in the claim's text (LaTeX's escaped % and a plus-minus std in between
  included). A % attached to any other number does not count. A claimed tie has a delta of 0, which
  has no unit: the method's value counts instead.
A percent claim measured as a fraction is multiplied by 100. A non-percent ABSOLUTE claim whose
number is in [0, 1], measured in percent, is divided by 100 only when higher is better:
shrinking an error or a loss would make it look better, so a one-sided comparison could turn
a failure into REPRODUCED. The decided values are checked against the declared unit again (the
smoke run was only a sample): outside it, nothing is converted. Anything else is left as it is.
Values declared in percent that are all at most 1, far below the paper's, are in doubt (A-94):
like those that do not fit their unit, they are never compared with the paper (`in_its_unit`).
The note goes into the verdict's Limitations and the factor into verdict.json.
"""

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from app.domain.models import (
    Claim,
    ClaimType,
    Measurements,
    ReasonCode,
    Verdict,
    VerdictKind,
)
from app.verdict.engine import is_tie

MetricUnit = Literal["fraction", "percent", "raw"]
_PM = r"(?:\u00b1|\\pm|\+/-|\+-)"
_PERCENT_AFTER = re.compile(  # "a 67-point higher rate" too
    rf"(?:\s*{_PM}\s*\d+(?:\.\d+)?)?\s*(?:[-\u2010\u2011]\s*)?(?:\\?%|per\s?cent(?:age)?\b|points?\b|pp\b)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\d.])[-+]?\d+(?:\.\d+)?(?![\d.])")
_RANGES: dict[str, tuple[float, float]] = {"fraction": (0.0, 1.0), "percent": (0.0, 100.0)}


class ScaleNote(StrEnum):
    """The only texts the Limitations' Scale line can carry (written here, never by a model)."""

    TO_PERCENT = (
        "Scale: the script reported the metric on a 0-1 scale while the paper states it in "
        "percent; the measurements were multiplied by 100 before the comparison."
    )
    TO_FRACTION = (
        "Scale: the script reported the metric in percent while the paper states it on a 0-1 "
        "scale; the measurements were divided by 100 before the comparison."
    )
    UNIT_MISMATCH = (
        "Scale: the full run's values do not fit the unit declared at the smoke test, so no "
        "percent/fraction conversion was applied."
    )

    UNIT_DOUBT = (
        "Scale: the script's values were declared in percent, but all of them are at most 1 and "
        "far below the paper's: they may be on a 0-1 scale, so they were not compared with it."
    )


# Values that were not put in the paper's unit: a comparison with its number says nothing.
_NOT_IN_ITS_UNIT = frozenset({ScaleNote.UNIT_MISMATCH, ScaleNote.UNIT_DOUBT})
# Reasons that do not come from the comparison, and stay.
_OWN_REASON = frozenset(
    {
        ReasonCode.BUDGET,
        ReasonCode.CAPACITY,
        ReasonCode.MISSING_DATA,
        ReasonCode.RUNTIME_ERROR,
        ReasonCode.UNDERSPECIFIED_CLAIM,
        ReasonCode.INSUFFICIENT_SEEDS,
        ReasonCode.IDENTICAL_VALUES,
        ReasonCode.NOT_MEASURED,
    }
)
_FAR = 2.0  # times the largest value measured


def at_most_one(values: Sequence[float]) -> bool:
    """Values declared in percent that look like fractions. Zeros are the same in both."""
    return any(values) and all(0 <= v <= 1 for v in values)


def _doubtful(claim: Claim, values: Sequence[float]) -> bool:
    """Values in percent that are all at most 1, where the paper's own value is above 1 and
    several times larger, or where its difference is one that two such values cannot make."""
    if not at_most_one(values):
        return False
    if claim.reported_value is not None:
        level = abs(claim.reported_value)
        return level > 1 and level > _FAR * max(values)
    return claim.claimed_delta is not None and abs(claim.claimed_delta) >= 1


def in_its_unit(verdict: Verdict, note: ScaleNote | None) -> Verdict:
    """The verdict on values whose unit is in doubt is inconclusive (A-94): it can lower one,
    never raise one."""
    if note not in _NOT_IN_ITS_UNIT or verdict.reason in _OWN_REASON:
        return verdict
    return verdict.model_copy(
        update={"kind": VerdictKind.INCONCLUSIVE, "reason": ReasonCode.IMPLAUSIBLE_GAP}
    )


def unit_mismatch(unit: MetricUnit, values: dict[str, float]) -> str | None:
    """Why the smoke values cannot be in the declared unit, or None when they can."""
    bounds = _RANGES.get(unit)
    if bounds is None:
        return None
    low, high = bounds
    wrong = sorted(name for name, v in values.items() if not low <= v <= high)
    if not wrong:
        return None
    return (
        f"metric_unit {unit!r}: {', '.join(wrong)} is not a {unit} (outside {low:g}-{high:g}) "
        "in the last smoke run; declare the unit metrics.json really uses"
    )


def _claimed_number(claim: Claim) -> float | None:
    if claim.claim_type is ClaimType.RELATIVE and not is_tie(claim):
        return claim.claimed_delta
    return claim.reported_value


def claim_in_percent(claim: Claim) -> bool:
    """True when the claim's own number appears in its text followed by a percent marker."""
    number = _claimed_number(claim)
    if number is None:
        return False
    target = abs(number)  # lower-is-better RELATIVE deltas are stored negative
    for match in _NUMBER.finditer(claim.text):
        if abs(abs(float(match.group())) - target) <= 1e-9 * max(1.0, target) and (
            _PERCENT_AFTER.match(claim.text, match.end())
        ):
            return True
    return False


def _scaled(measured: Measurements, factor: float) -> Measurements:
    baseline = measured.baseline_per_seed
    return measured.model_copy(
        update={
            "per_seed": [v * factor for v in measured.per_seed],
            "baseline_per_seed": None if baseline is None else [v * factor for v in baseline],
        }
    )


def align_to_claim(
    claim: Claim, measured: Measurements, unit: MetricUnit | None
) -> tuple[Measurements, float, ScaleNote | None]:
    """(aligned measurements, factor applied, Limitations note or None)."""
    number = _claimed_number(claim)
    if number is None or unit not in ("fraction", "percent"):
        return measured, 1, None
    measures = [*measured.per_seed, *(measured.baseline_per_seed or [])]
    if unit == "percent" and _doubtful(claim, measures):
        return measured, 1, ScaleNote.UNIT_DOUBT
    percent_claim = claim_in_percent(claim)
    # a bare RELATIVE delta may be in points; a tie is judged by its value
    absolute = claim.claim_type is ClaimType.ABSOLUTE or is_tie(claim)
    if unit == "fraction" and percent_claim:
        factor, note = 100.0, ScaleNote.TO_PERCENT
    elif (
        unit == "percent"
        and absolute
        and claim.higher_is_better
        and not percent_claim
        and abs(number) <= 1
    ):
        factor, note = 0.01, ScaleNote.TO_FRACTION
    else:
        return measured, 1, None
    if unit_mismatch(unit, {str(i): v for i, v in enumerate(measures)}):
        return measured, 1, ScaleNote.UNIT_MISMATCH
    return _scaled(measured, factor), factor, note

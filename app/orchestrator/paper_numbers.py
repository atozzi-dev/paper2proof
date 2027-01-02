"""The paper's own results written in the Coder's script (A-100). NAU, 2026-10-29: the script
trained nothing, added noise to the two values of the claim and wrote them as measured.
A pure function for the CPU pool; the caller turns what it finds into refusals.

A tripwire and not a proof: numbers written in another way pass it, and the review of the
script (A-74) is still there. Across 205 production scripts it finds that one only."""

import ast
import math
from collections.abc import Sequence
from typing import NamedTuple

from app.domain.models import Claim
from app.orchestrator.script_checks import parsed
from app.verdict.engine import paper_baseline

MAX_PARSED_CHARS = 500_000
MIN_DIGITS = 2  # 0.5, 10 or 2 are everywhere
# Values that scripts use as settings all the time: alone they say nothing.
_SETTINGS = frozenset(
    {0.95, 0.99, 0.999, 0.9999, 0.25, 0.75, 1.5, 2.5, 784}
    # the mean and the deviation of ImageNet, CIFAR-10 and MNIST
    | {0.485, 0.456, 0.406, 0.229, 0.224, 0.225, 0.4914, 0.4822, 0.4465, 0.247, 0.2435, 0.2616}
    | {0.2023, 0.1994, 0.201, 0.1307, 0.3081}
)


class Found(NamedTuple):
    places: list[str]  # "<path>:<line>", the first place of each result
    several: bool  # two results of the paper at least that no setting is likely to equal


def _digits(value: float) -> int:
    """Significant digits: 2 for 1400000 and for 0.98."""
    return len(f"{abs(value):.10e}".split("e")[0].replace(".", "").rstrip("0"))


def _usual(value: float) -> bool:
    if value in _SETTINGS:
        return True
    return value >= 1 and value == int(value) and int(value).bit_count() == 1  # 32, 64, 128


def _telling(value: float, written: float) -> bool:
    """A value no setting is likely to have: 12 epochs, 0.15 or 1200 units are not, nor are
    768 units for a result of 7.68."""
    if _usual(value) or _usual(round(value / 100, 10)):
        return False
    if 32 <= written < 100_000 and written % 32 == 0:
        return False
    return _digits(value) >= 3 or value >= 100_000


def _same(written: float, result: float) -> bool:
    return any(
        math.isclose(written, result * factor, rel_tol=1e-9, abs_tol=0.0)
        for factor in (1, 100, 0.01)
    )


def _results(claims: Sequence[Claim]) -> list[float]:
    """What the paper measured: the method's value and the baseline's. Not the difference,
    which is no value a script could write as measured."""
    values = [v for c in claims for v in (c.reported_value, paper_baseline(c)) if v is not None]
    usable = [round(abs(v), 10) for v in values if math.isfinite(v)]
    return [v for v in dict.fromkeys(usable) if v and _digits(v) >= MIN_DIGITS]


def _numbers(files: dict[str, bytes]) -> list[tuple[str, float]]:
    """The numbers of the scripts, each with its "<path>:<line>"."""
    scripts = {path: data for path, data in sorted(files.items()) if path.endswith(".py")}
    if sum(map(len, scripts.values())) > MAX_PARSED_CHARS:
        return []
    numbers = []
    for path, data in scripts.items():
        tree = parsed(data.decode("utf-8", "replace"))
        for node in ast.walk(tree) if tree is not None else ():
            if not isinstance(node, ast.Constant):
                continue
            value = node.value
            if isinstance(value, bool) or not isinstance(value, int | float):
                continue
            if isinstance(value, int) and value.bit_length() > 64:
                continue
            numbers.append((f"{path}:{node.lineno}", float(value)))
    return numbers


def results_in_code(files: dict[str, bytes], claims: Sequence[Claim]) -> Found | None:
    """Where the numbers of the scripts are the results the claims report, as a fraction or in
    percent. Comments and texts do not count."""
    results = _results(claims)
    if not results:
        return None
    found: dict[float, str] = {}
    telling: set[float] = set()
    for place, written in _numbers(files):
        for result in results:
            if _same(written, result):
                found.setdefault(result, place)
                if _telling(result, written):
                    telling.add(result)
    if not found:
        return None
    return Found(list(dict.fromkeys(found.values())), len(telling) >= 2)


def copied_measures(
    files: dict[str, bytes], measures: Sequence[tuple[str, str, float, float | None]]
) -> list[tuple[str, str, str]]:
    """The measures that are the paper's own number, written in the script: claim, key and place
    (A-106). `measures`: claim, key, the smoke run's value, the paper's. MC Dropout, 2027-01-02:
    the baseline was `pbp_rmse = 5.67`, and nothing measured it."""
    copied = []
    numbers: list[tuple[str, float]] | None = None
    for claim_id, key, value, paper in measures:
        if paper is None or not math.isfinite(paper):
            continue
        result = round(abs(paper), 10)
        if _digits(result) < MIN_DIGITS or _usual(result) or not _same(abs(value), result):
            continue
        numbers = _numbers(files) if numbers is None else numbers
        place = next((where for where, written in numbers if _same(written, result)), None)
        if place is not None:
            copied.append((claim_id, key, place))
    return copied

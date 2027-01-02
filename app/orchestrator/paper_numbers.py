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
_SETTINGS = frozenset({0.95, 0.99, 0.999, 0.9999, 0.25, 0.75, 1.5, 2.5})


class Found(NamedTuple):
    places: list[str]  # "<path>:<line>", the first place of each result
    several: bool  # two results of the paper at least, and none of them a usual setting


def _digits(value: float) -> int:
    """Significant digits: 2 for 1400000 and for 0.98."""
    return len(f"{abs(value):.10e}".split("e")[0].replace(".", "").rstrip("0"))


def _usual(value: float) -> bool:
    if value in _SETTINGS:
        return True
    return value >= 1 and value == int(value) and int(value).bit_count() == 1  # 32, 64, 128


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


def results_in_code(files: dict[str, bytes], claims: Sequence[Claim]) -> Found | None:
    """Where the numbers of the scripts are the results the claims report, as a fraction or in
    percent. Comments and texts do not count."""
    results = _results(claims)
    scripts = {path: data for path, data in sorted(files.items()) if path.endswith(".py")}
    if not results or sum(map(len, scripts.values())) > MAX_PARSED_CHARS:
        return None
    found: dict[float, str] = {}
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
            for result in results:
                if result not in found and _same(float(value), result):
                    found[result] = f"{path}:{node.lineno}"
    if not found:
        return None
    telling = [value for value in found if not _usual(value) and not _usual(round(value / 100, 10))]
    return Found(list(dict.fromkeys(found.values())), len(telling) >= 2)

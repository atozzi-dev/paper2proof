"""One claim too large for the sandbox does not cost the run (A-108). Mixup, 2027-01-02: 14 smoke
runs on four trainings, two of them of a network that did not fit."""

from pathlib import Path

import pytest

from app.execution.smoke import SmokeResult
from app.orchestrator.steps.smoke_testing import _too_large
from app.storage.store import Store
from tests.steps.test_script_review import DONE, SMOKE
from tests.steps.test_shared_deadline import Turn, _results


def _ended(code: int, stderr: str = "") -> SmokeResult:
    return SmokeResult(exit_code=code, stdout="", stderr=stderr, duration_s=1.0, metrics=None)


def test_memory_and_time_say_to_keep_the_claims_that_fit() -> None:
    [memory] = _too_large(_ended(137), 3)
    [late] = _too_large(_ended(-1, "x\nsmoke run timed out after 150 s"), 2)
    assert "ran out of memory" in memory and "`unmeasured`" in memory
    assert "ran out of time" in late and "gets no larger" in late


@pytest.mark.parametrize(
    ("outcome", "claims"),
    [(_ended(137), 1), (_ended(1, "timed out after"), 3), (_ended(-1, "terminated"), 3),
     (_ended(0), 3)],
)  # fmt: skip
def test_other_ends_or_a_single_claim_do_not(outcome: SmokeResult, claims: int) -> None:
    assert _too_large(outcome, claims) == []


def _script(body: str) -> Turn:
    reads = "import argparse\np = argparse.ArgumentParser()\np.add_argument('--seed')\n"
    reads += "p.add_argument('--out')\np.add_argument('--smoke')\na = p.parse_args()\n"
    code = f"{reads}{body}\nprint(a.seed, 'metrics.json')\n"
    return "write_file", {"path": "workspace/train.py", "content": code}


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ("def f():\n    print(n)\n    n = 1", "train.py:8 reads n before this function sets it"),
        ("x = 1\n  y = 2", "train.py:8: Python cannot read this file: unexpected indent"),
    ],
)
async def test_python_s_own_errors_cost_no_smoke_run(
    store: Store, tmp_path: Path, body: str, said: str
) -> None:
    turns = [_script(body), SMOKE, _script("x = 1"), SMOKE, DONE]
    told, calls = await _results(store, tmp_path, turns)
    assert said in told[1] and "no smoke run was spent" in told[1] and calls == 1

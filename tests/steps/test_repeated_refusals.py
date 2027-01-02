"""The Coder is told what a refused finish lacks, and one that repeats it ends (A-98).
Production, 2027-01-02: the corrected MC Dropout script passed its smoke run, then the same short
call was refused 20 times and the turns ran out."""

from pathlib import Path
from typing import Any

import pytest

from app.domain.errors import P2PError
from app.domain.models import ErrorCode, StepName
from app.models.client import Completion
from app.orchestrator.steps import smoke_testing
from app.orchestrator.steps.smoke_testing import SmokeTestingStep
from app.storage.store import Store
from tests.steps.test_script_review import DONE, SMOKE, _models, _write
from tests.steps.test_shared_deadline import Turn, _broken, _results
from tests.steps.test_smoke_testing import PASS, FakeRunStorage, FakeSmokeExecutor, _setup

BARE: Turn = ("finish", {"entrypoint": "workspace/train.py"})
SHAPES = (
    "\nimport numpy as np\nb = np.ones(3)"
    "\ny = a.reshape(-1, 1)\nerror = np.mean((y - {flat}) ** 2)\n"
)


def _script(version: str, flat: str) -> Turn:
    name, args = _write(version)
    return name, {**args, "content": args["content"] + SHAPES.replace("{flat}", flat)}


async def test_a_finish_without_measures_is_shown_what_it_lacks(
    store: Store, tmp_path: Path
) -> None:
    results, _ = await _results(store, tmp_path, [_write("1"), SMOKE, BARE, DONE])
    [told] = [r for r in results if r.startswith("ERROR")]
    assert '"measures": [{"claim_id": "' in told and '"unit": ' in told
    for key in PASS.metrics or {}:
        assert (key in told) == (key != "p2p/schedule_fraction")


async def test_the_same_refused_call_ends_the_loop(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns: list[tuple[str, dict[str, Any]]] = [_write("1"), SMOKE, *[BARE] * 20]
    models = _models(tmp_path / "m", turns, [], [], [])
    smoke = FakeSmokeExecutor([PASS])
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    with pytest.raises(P2PError, match="same refused call") as err:
        await step.run(ctx)
    assert err.value.code is ErrorCode.SMOKE_EXHAUSTED
    assert len(models.requests) == 2 + smoke_testing.SAME_REFUSALS


async def test_a_few_repeats_do_not(store: Store, tmp_path: Path) -> None:
    few = [BARE] * (smoke_testing.SAME_REFUSALS - 1)
    await _results(store, tmp_path, [_write("1"), SMOKE, *few, _write("2"), SMOKE, *few, DONE])


async def test_two_shapes_are_told_once_at_no_cost(store: Store, tmp_path: Path) -> None:
    turns = [_script("1", "b.ravel()"), SMOKE, _script("2", "y"), SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    [told] = [r for r in results if "(n, 1)" in r]
    assert told.startswith("ERROR: workspace/train.py:") and "no smoke run was spent" in told
    assert calls == 1


async def test_two_shapes_sent_again_unchanged_run(store: Store, tmp_path: Path) -> None:
    turns = [_script("1", "b.ravel()"), SMOKE, SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    assert sum("(n, 1)" in r for r in results) == 1 and calls == 1


async def test_a_shape_check_that_fails_never_stops_the_run(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke_testing, "metric_on_two_shapes", _broken)
    results, calls = await _results(store, tmp_path, [_script("1", "b.ravel()"), SMOKE, DONE])
    assert not any("(n, 1)" in r for r in results) and calls == 1


async def test_one_answer_with_many_equal_calls_counts_once(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security review of A-98: the model has not seen the first refusal yet."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    models = _models(tmp_path / "m", [_write("1"), SMOKE, BARE, BARE, DONE], [], [], [])
    one = models.complete

    async def many(*args: Any, **kwargs: Any) -> Completion:
        answer = await one(*args, **kwargs)
        [call] = answer.tool_calls
        bare = call.name == "finish" and "measures" not in call.arguments
        calls = [call.model_copy(update={"id": f"{call.id}-{n}"}) for n in range(8 if bare else 1)]
        return answer.model_copy(update={"tool_calls": calls})

    monkeypatch.setattr(models, "complete", many)
    smoke = FakeSmokeExecutor([PASS])
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    assert (await step.run(ctx)).next is StepName.EXECUTING


async def test_an_outage_of_the_search_does_not_end_the_loop(store: Store, tmp_path: Path) -> None:
    look: Turn = ("search_docs", {"query": "pandas read_parquet"})
    turns = [_write("1"), *[look] * (smoke_testing.SAME_REFUSALS + 2), SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    assert calls == 1 and sum(r.startswith("ERROR") for r in results) > smoke_testing.SAME_REFUSALS

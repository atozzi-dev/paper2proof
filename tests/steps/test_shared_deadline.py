"""A script that gives several trainings the seed's whole deadline is told before its smoke run
(A-88). Production, 2027-01-01: Distillation's baseline, last of three, was never trained."""

from pathlib import Path
from typing import Any

import pytest

from app.domain.models import StepName
from app.execution.run_storage import FakeRunStorage
from app.execution.smoke import FakeSmokeExecutor
from app.orchestrator.context import RunContext
from app.orchestrator.steps import smoke_testing
from app.orchestrator.steps.smoke_testing import SmokeTestingStep
from app.storage.store import Store
from tests.steps.test_script_review import DONE, SMOKE, _models, _write
from tests.steps.test_smoke_testing import PASS, _setup

Turn = tuple[str, dict[str, Any]]

TRAIN = """
import time


def train(model, deadline):
    for epoch in range(9):
        if time.time() > deadline:
            break


def both():
    deadline = float(os.environ["P2P_SEED_DEADLINE"])
    train("teacher", deadline)
    train("student", {second})
"""


def _broken(files: dict[str, bytes]) -> str | None:  # top level: it goes to another process
    raise ValueError("a bug in the check")


def _script(version: str, second: str) -> Turn:
    name, args = _write(version)
    return name, {**args, "content": args["content"] + TRAIN.replace("{second}", second)}


async def _results(store: Store, tmp_path: Path, turns: list[Turn]) -> tuple[list[str], int]:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    models = _models(tmp_path / "m", turns, [], [], [])
    smoke = FakeSmokeExecutor([PASS, PASS])
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    assert (await step.run(ctx)).next is StepName.EXECUTING
    asked = [messages for _, messages in models.requests]  # older results are shortened later
    return [str(m[-1].content) for m in asked if m[-1].role == "tool"], smoke.calls


async def test_one_deadline_for_two_trainings_is_told_at_no_cost(
    store: Store, tmp_path: Path
) -> None:
    turns = [_script("1", "deadline"), SMOKE, _script("2", "time.time() + 5"), SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    assert results[1].startswith("ERROR: workspace/train.py:")
    assert "work_left" in results[1] and "no smoke run was spent" in results[1]
    assert calls == 1 and "smoke runs left: 13 of 14" in results[3]


async def test_the_same_script_sent_again_is_the_coder_s_choice(
    store: Store, tmp_path: Path
) -> None:
    turns = [_script("1", "deadline"), SMOKE, SMOKE, _script("2", "deadline"), SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    assert "work_left" in results[1]
    assert calls == 2 and not any("work_left" in r for r in results[2:])


async def test_it_is_told_a_few_times_at_most(store: Store, tmp_path: Path) -> None:
    turns: list[Turn] = []
    for version in "1234":  # a changed script with the same mistake each time
        turns += [_script(version, "deadline"), SMOKE]
    results, calls = await _results(store, tmp_path, [*turns, DONE])
    assert [("work_left" in r) for r in results[1::2]][:4] == [True, True, True, False]
    assert calls == 1


async def test_a_check_that_breaks_does_not_stop_the_run(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke_testing, "shared_deadline", _broken)
    turns = [_script("1", "deadline"), SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    assert calls == 1 and results[1].startswith("exit code: 0")


async def test_nothing_is_told_when_little_budget_is_left(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last turns are for finishing a script that passes (A-78)."""

    async def low(ctx: RunContext) -> float:
        return 0.1

    monkeypatch.setattr(smoke_testing, "_budget_left", low)
    turns = [_script("1", "deadline"), SMOKE, DONE]
    results, _ = await _results(store, tmp_path, turns)
    assert not any("work_left" in r for r in results)

"""SMOKE_TESTING does not go round in circles (A-78). Production, 2026-12-31: NAU (2001.05016)
patched gradients written by hand through the same three errors three times over, and KAN
(2404.19756) threw away a script that passed, on a reviewer's hint, and spent 1M tokens on others
that did not."""

from pathlib import Path
from typing import Any

import pytest

from app.domain.models import StepName
from app.execution.run_storage import FakeRunStorage
from app.execution.smoke import FakeSmokeExecutor, SmokeResult
from app.models.client import Role
from app.models.fake import FakeModelClient
from app.orchestrator.budget import SpendKind
from app.orchestrator.context import RunContext
from app.orchestrator.steps.smoke_testing import (
    FIX_RUNS,
    LATE_TURNS,
    SmokeTestingStep,
    _State,
)
from app.storage.artifacts import LocalArtifactStore
from app.storage.store import Store
from tests.steps.conftest import RUN
from tests.steps.test_script_review import CLEAN, DONE, FOUND, SMOKE, SURE, _models, _run, _write
from tests.steps.test_smoke_testing import PASS, _setup

Turn = tuple[str, dict[str, Any]]


def _fails(line: str, error: str = "ValueError: size 1 is different from 100") -> SmokeResult:
    stderr = (
        "Traceback (most recent call last):\n"
        f'  File "/work/workspace/train.py", line 5, in backward\n    {line}\n{error}\n'
    )
    return SmokeResult(exit_code=1, stdout="", stderr=stderr, duration_s=1.0, metrics=None)


def _results(models: FakeModelClient) -> list[str]:
    return [str(m.content) for m in models.requests[-1][1] if m.role == "tool"]


async def _spend(ctx: RunContext, share: float) -> None:
    amount = share * ctx.limits.per_run.tokens_in
    held = await ctx.budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, amount)
    await ctx.budget.commit(held, amount)


async def _coder(
    store: Store, tmp_path: Path, turns: list[Turn], outcomes: list[SmokeResult]
) -> tuple[FakeModelClient, FakeSmokeExecutor]:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    models = _models(tmp_path / "m", turns, [], [], [])
    smoke = FakeSmokeExecutor(outcomes)
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    assert (await step.run(ctx)).next is StepName.EXECUTING
    return models, smoke


# --- scripts that already failed ----------------------------------------------------------------


async def test_a_script_that_failed_before_is_refused_when_it_comes_back(
    store: Store, tmp_path: Path
) -> None:
    turns = [_write("A"), SMOKE, _write("B"), SMOKE, _write("A"), SMOKE, _write("C"), SMOKE, DONE]
    outcomes = [_fails("d_a = m @ W2.T"), _fails("d_a = m @ W2", "ValueError: other"), PASS]
    models, smoke = await _coder(store, tmp_path, turns, outcomes)
    assert len(smoke.runs) == 3  # A came back: no smoke run was spent
    results = _results(models)
    assert "exactly the script that failed at smoke run 1" in results[4]  # told at the edit
    assert results[5].startswith("ERROR:") and "smoke run 1" in results[5]
    assert "loss.backward()" in results[5]


async def test_the_failed_scripts_survive_a_restart(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    smoke = FakeSmokeExecutor([_fails("x"), _fails("y"), PASS])

    def step(models: FakeModelClient) -> SmokeTestingStep:
        return SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)

    first = _models(tmp_path / "m", [_write("A"), SMOKE, _write("B"), SMOKE], [], [], [])
    with pytest.raises(IndexError):  # the process ends here
        await step(first).run(ctx)
    again = _models(tmp_path / "n", [_write("A"), SMOKE, _write("C"), SMOKE, DONE], [], [], [])
    assert (await step(again).run(ctx)).next is StepName.EXECUTING
    assert len(smoke.runs) == 3 and "smoke run 1" in _results(again)[1]


async def test_new_packages_give_a_failed_script_another_chance(
    store: Store, tmp_path: Path
) -> None:
    """The package it lacked is there now: the same script may pass."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    missing = _fails("import einops", "ModuleNotFoundError: No module named 'einops'")
    ask = ("request_packages", {"names": ["einops"], "reason": "x"})
    turns = [_write("A"), SMOKE, _write("B"), SMOKE, ask]
    models = _models(tmp_path / "m", turns, [], [], [])
    smoke = FakeSmokeExecutor([missing, missing])
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    assert (await step.run(ctx)).next is StepName.PROVISIONING
    assert artifacts.get_json(f"runs/{RUN}/workspace.json")["failed_runs"] == []


async def test_the_same_error_again_is_pointed_out(store: Store, tmp_path: Path) -> None:
    turns = [t for v in "ABCD" for t in (_write(v), SMOKE)] + [DONE]
    outcomes = [
        _fails("d_a = m @ W2.T", "ValueError: size 1 is different from 100"),
        _fails("d_a = m @ W2", "ValueError: size 1 is different from 100"),
        _fails("d_a = m @ W2.T", "ValueError: size 7 is different from 450"),  # sizes may vary
        PASS,
    ]
    models, _ = await _coder(store, tmp_path, turns, outcomes)
    first, second, third = _results(models)[1:6:2]
    assert "same error" not in first and "same error" not in second
    assert "smoke run 1 ended in the same error at the same line" in third
    assert "another way" in third


# --- gradients written by hand ------------------------------------------------------------------


async def test_gradients_written_by_hand_are_questioned_once(store: Store, tmp_path: Path) -> None:
    name, args = _write("1")
    by_hand = (name, {**args, "content": args["content"] + "def backward(model, x):\n    pass\n"})
    models, smoke = await _coder(store, tmp_path, [by_hand, SMOKE, SMOKE, DONE], [PASS])
    assert len(smoke.runs) == 1
    refused = _results(models)[1]
    assert refused.startswith("ERROR: workspace/train.py:7") and "loss.backward()" in refused
    assert "no smoke run was spent" in refused


# --- back to the script that passed ---------------------------------------------------------------


async def _reviewed(
    ctx: RunContext,
    artifacts: LocalArtifactStore,
    tmp_path: Path,
    after: list[Turn],
    outcomes: list[SmokeResult],
) -> tuple[FakeModelClient, bytes]:
    turns = [_write("good"), SMOKE, DONE, *after]
    models = _models(tmp_path / "m", turns, [FOUND, CLEAN], [CLEAN, CLEAN], [SURE])
    _, storage = await _run(ctx, artifacts, models, [PASS, *outcomes])
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None
    return models, archive


async def test_a_fix_that_keeps_failing_gives_way_to_the_script_that_passed(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    broken = [t for n in range(FIX_RUNS) for t in (_write(f"bad {n}"), SMOKE)]
    outcomes = [_fails(f"line {n}") for n in range(FIX_RUNS)]
    models, archive = await _reviewed(ctx, artifacts, tmp_path, broken, outcomes)
    assert b"# good" in archive  # and the Coder is not asked again: its answers are used up
    told = [str(m.content) for _, messages in models.requests for m in messages]
    hint = next(text for text in told if "a reviewer read the script" in text)
    assert "apply_patch" in hint and str(FIX_RUNS) in hint


async def test_a_fix_that_passes_in_time_is_the_one_that_runs(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    tries = [t for n in range(FIX_RUNS) for t in (_write(f"try {n}"), SMOKE)]
    outcomes = [*(_fails(f"line {n}") for n in range(FIX_RUNS - 1)), PASS]
    _, archive = await _reviewed(ctx, artifacts, tmp_path, [*tries, DONE], outcomes)
    assert f"# try {FIX_RUNS - 1}".encode() in archive


async def test_with_little_budget_left_a_failing_fix_is_dropped_at_once(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [_write("good"), SMOKE, DONE, _write("bad"), SMOKE]
    models = _models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])

    class Costly(FakeSmokeExecutor):
        async def run(self, *args: Any, **kw: Any) -> SmokeResult:
            if len(self.runs) == 1:
                await _spend(ctx, 0.85)
            return await super().run(*args, **kw)

    storage, smoke = FakeRunStorage(), Costly([PASS, _fails("x")])
    step = SmokeTestingStep(models, artifacts, storage, lambda c, a, f: smoke, review=True)
    assert (await step.run(ctx)).next is StepName.EXECUTING
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None and b"# good" in archive


async def test_with_little_budget_left_a_hint_is_recorded_and_not_sent_back(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    await _spend(ctx, 0.85)
    models = _models(tmp_path / "m", [_write("1"), SMOKE, DONE], [FOUND], [CLEAN], [SURE])
    stored, _ = await _run(ctx, artifacts, models, [PASS])
    assert len(stored["review"]["findings"]) == 1
    assert artifacts.get_json(f"runs/{RUN}/workspace.json")["passed"] is None  # never kept


async def test_without_a_kept_script_a_failing_one_is_still_worked_on(
    store: Store, tmp_path: Path
) -> None:
    count = FIX_RUNS + 2
    turns = [t for n in range(count) for t in (_write(str(n)), SMOKE)] + [DONE]
    outcomes = [*(_fails(f"line {n}") for n in range(count - 1)), PASS]
    _, smoke = await _coder(store, tmp_path, turns, outcomes)
    assert len(smoke.runs) == count


async def test_a_refused_repeat_counts_as_a_failed_fix(store: Store, tmp_path: Path) -> None:
    """KAN sent the same file and the same smoke run over and over: both refused, and no smoke
    run was spent, so nothing but the token budget ended it."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    after = [_write("bad"), SMOKE, *[_write("bad"), SMOKE] * (FIX_RUNS - 1)]
    _, archive = await _reviewed(ctx, artifacts, tmp_path, after, [_fails("x")])
    assert b"# good" in archive


async def test_the_failed_fixes_survive_a_restart(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    smoke = FakeSmokeExecutor([PASS, *(_fails(f"line {n}") for n in range(FIX_RUNS))])
    storage = FakeRunStorage()

    def step(models: FakeModelClient) -> SmokeTestingStep:
        return SmokeTestingStep(models, artifacts, storage, lambda c, a, f: smoke, review=True)

    turns = [_write("good"), SMOKE, DONE, _write("bad 0"), SMOKE]
    with pytest.raises(IndexError):  # the process ends here
        await step(_models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])).run(ctx)
    rest = [t for n in range(1, FIX_RUNS) for t in (_write(f"bad {n}"), SMOKE)]
    assert (await step(_models(tmp_path / "n", rest, [], [], [])).run(ctx)).output_ref
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None and b"# good" in archive


# --- a fix that passed is never dropped for the script it replaces --------------------------------


class _Costly(FakeSmokeExecutor):
    """The budget falls under the floor at the second smoke run."""

    ctx: RunContext

    async def run(self, *args: Any, **kw: Any) -> SmokeResult:
        if len(self.runs) == 1:
            await _spend(self.ctx, 0.85)
        return await super().run(*args, **kw)


async def test_a_passing_fix_whose_finish_is_refused_can_finish_again(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    slip = ("finish", {**DONE[1], "entrypoint": "workspace/other.py"})
    turns = [_write("old"), SMOKE, DONE, _write("fixed"), SMOKE, slip, DONE]
    models = _models(tmp_path / "m", turns, [FOUND, CLEAN], [CLEAN, CLEAN], [SURE])
    smoke, storage = _Costly([PASS, PASS]), FakeRunStorage()
    smoke.ctx = ctx
    step = SmokeTestingStep(models, artifacts, storage, lambda c, a, f: smoke, review=True)
    assert (await step.run(ctx)).next is StepName.EXECUTING
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None and b"# fixed" in archive


async def test_a_passing_fix_survives_a_restart_with_little_budget_left(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    smoke, storage = _Costly([PASS, PASS]), FakeRunStorage()
    smoke.ctx = ctx

    def step(models: FakeModelClient) -> SmokeTestingStep:
        return SmokeTestingStep(models, artifacts, storage, lambda c, a, f: smoke, review=True)

    turns = [_write("old"), SMOKE, DONE, _write("fixed"), SMOKE]
    with pytest.raises(IndexError):  # the process ends here
        await step(_models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])).run(ctx)
    await step(_models(tmp_path / "n", [DONE], [CLEAN], [CLEAN], [])).run(ctx)
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None and b"# fixed" in archive


async def test_a_passing_fix_that_never_finishes_does_not_use_up_the_budget(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    slip = ("finish", {**DONE[1], "entrypoint": "workspace/other.py"})
    turns = [_write("old"), SMOKE, DONE, _write("fixed"), SMOKE, *[slip] * 20]
    models = _models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])
    smoke, storage = _Costly([PASS, PASS]), FakeRunStorage()
    smoke.ctx = ctx
    step = SmokeTestingStep(models, artifacts, storage, lambda c, a, f: smoke, review=True)
    stored = artifacts.get_json((await step.run(ctx)).output_ref or "")
    assert "budget" in stored["kept_after"]
    assert sum(role is Role.CODER for role, _ in models.requests) == 6 + LATE_TURNS


async def test_a_pass_starts_the_count_of_failed_fixes_again(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    versions = [*(f"try {n}" for n in range(FIX_RUNS - 1)), "passes", "worse", "fixed"]
    after = [*(t for v in versions for t in (_write(v), SMOKE)), DONE]
    fails = [_fails(f"line {n}") for n in range(FIX_RUNS - 1)]
    outcomes = [*fails, PASS, _fails("another"), PASS]
    _, archive = await _reviewed(ctx, artifacts, tmp_path, after, outcomes)
    assert b"# fixed" in archive


async def test_a_fix_that_writes_no_metrics_counts_as_failed(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    empty = SmokeResult(exit_code=0, stdout="", stderr="", duration_s=1.0, metrics=None)
    after = [t for n in range(FIX_RUNS) for t in (_write(f"bad {n}"), SMOKE)]
    _, archive = await _reviewed(ctx, artifacts, tmp_path, after, [empty] * FIX_RUNS)
    assert b"# good" in archive


async def test_a_failed_script_is_recognised_with_each_of_its_arguments(
    store: Store, tmp_path: Path
) -> None:
    more = ("run_smoke", {"script": "train.py", "args": ["--fast"]})
    turns = [_write("A"), SMOKE, more, _write("B"), SMOKE, _write("A"), more, _write("C"), SMOKE]
    outcomes = [_fails("a"), _fails("b"), _fails("c"), PASS]
    _, smoke = await _coder(store, tmp_path, [*turns, DONE], outcomes)
    assert len(smoke.runs) == 4


def test_a_damaged_record_of_failures_is_dropped() -> None:
    state = _State({"failed_runs": [1, None, {"run": 2}], "failed_fixes": "x"})
    assert state.failed_runs == [{"run": 2}] and state.failed_fixes == 0
    assert _State({"failed_runs": "x", "failed_fixes": True}).failed_fixes == 0

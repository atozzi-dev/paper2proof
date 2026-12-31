"""SMOKE_TESTING ends before its token budget does (A-77). Production, 2026-12-31: NAU
(2001.05016) passed 9 of 11 smoke runs and never called finish, because its scores after a short
training were 0; each long answer in prose stayed in the history, which grew from 10,000 to
57,000 tokens a call. Both it and KAN ended at the 1.5M input tokens with no verdict."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.domain.errors import P2PError
from app.domain.models import ErrorCode, StepName
from app.execution.run_storage import FakeRunStorage
from app.execution.smoke import FakeSmokeExecutor, SmokeResult
from app.models.client import Message, ToolCall
from app.models.fake import FakeModelClient
from app.orchestrator.budget import SpendKind
from app.orchestrator.steps.smoke_testing import (
    FINISH_NOW,
    KEEP_FULL_MESSAGES,
    PASSES_BEFORE_FINISH,
    SmokeTestingStep,
    compact_history,
)
from app.storage.store import Store
from tests.steps.conftest import RUN
from tests.steps.test_script_review import DONE, SMOKE, _write
from tests.steps.test_smoke_testing import FAIL, PASS, _setup

Turn = tuple[str, dict[str, Any]] | str  # a tool call, or an answer in prose


def _models(root: Path, turns: list[Turn]) -> FakeModelClient:
    folder = root / "coder" / "coder_system"
    folder.mkdir(parents=True)
    script = [
        {"content": turn}
        if isinstance(turn, str)
        else {
            "tool_calls": [{"id": f"call_{i}", "name": turn[0], "arguments": json.dumps(turn[1])}]
        }
        for i, turn in enumerate(turns)
    ]
    (folder / "default.json").write_text(json.dumps(script), encoding="utf-8")
    return FakeModelClient(root)


async def _run(
    store: Store, tmp_path: Path, turns: list[Turn], outcomes: list[SmokeResult], spent: float = 0
) -> tuple[FakeModelClient, StepName]:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    if spent:
        amount = spent * ctx.limits.per_run.tokens_in
        held = await ctx.budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, amount)
        await ctx.budget.commit(held, amount)
    models = _models(tmp_path / "m", turns)
    smoke = FakeSmokeExecutor(outcomes)
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    return models, (await step.run(ctx)).next


def _results(models: FakeModelClient) -> list[str]:
    return [str(m.content) for m in models.requests[-1][1] if m.role == "tool"]


# --- the history ------------------------------------------------------------------------------


def test_older_answers_in_prose_are_trimmed_too() -> None:
    call = ToolCall(id="c", name="run_smoke", arguments="{}")
    messages = [Message(role="system", content="s" * 900), Message(role="user", content="t" * 900)]
    for _ in range(10):
        messages.append(Message(role="assistant", content="code " * 5000))
        messages.append(Message(role="user", content="Use the tools."))
        messages.append(Message.tool_request("thinking " * 3000, [call]))
        messages.append(Message(role="tool", tool_call_id="c", content="OK"))
    compacted = compact_history(messages)
    assert len(compacted) == len(messages) and compacted[:2] == messages[:2]
    assert compacted[-KEEP_FULL_MESSAGES:] == messages[-KEEP_FULL_MESSAGES:]
    old = compacted[2:-KEEP_FULL_MESSAGES]
    assert all(len(str(m.content)) < 300 for m in old)
    assert old[2].tool_calls == messages[4].tool_calls
    assert compact_history(compacted) == compacted


async def test_after_an_answer_in_prose_every_turn_must_call_a_tool(
    store: Store, tmp_path: Path
) -> None:
    """NAU wrote its script twice each time: in prose, cut at the output cap, then in a call."""
    turns: list[Turn] = ["Here is the script: ...", _write("1"), SMOKE, DONE]
    models, _ = await _run(store, tmp_path, turns, [PASS])
    assert models.tool_choices == ["auto", "required", "required", "required"]


# --- a script that passes ---------------------------------------------------------------------


async def test_a_script_that_passes_and_is_only_rewritten_is_finished(
    store: Store, tmp_path: Path
) -> None:
    rewrites = [t for n in range(PASSES_BEFORE_FINISH) for t in (_write(str(n)), SMOKE)]
    models, after = await _run(store, tmp_path, [*rewrites, DONE], [PASS] * PASSES_BEFORE_FINISH)
    assert after is StepName.EXECUTING
    assert models.tool_choices[-1] == FINISH_NOW
    assert FINISH_NOW not in models.tool_choices[:-1]


async def test_a_refused_finish_leaves_the_coder_free_to_fix_the_script(
    store: Store, tmp_path: Path
) -> None:
    lacking = PASS.model_copy(update={"metrics": {"other": 1.0, "p2p/schedule_fraction": 1.0}})
    rewrites = [t for n in range(PASSES_BEFORE_FINISH) for t in (_write(str(n)), SMOKE)]
    turns = [*rewrites, DONE, _write("fixed"), SMOKE, DONE]
    outcomes = [*[PASS] * (PASSES_BEFORE_FINISH - 1), lacking, PASS]
    models, after = await _run(store, tmp_path, turns, outcomes)
    assert after is StepName.EXECUTING
    assert models.tool_choices[-4:] == [FINISH_NOW, "auto", "auto", FINISH_NOW]


async def test_a_passing_run_says_a_low_score_is_no_reason_to_rewrite(
    store: Store, tmp_path: Path
) -> None:
    turns = [_write("1"), SMOKE, _write("2"), SMOKE, DONE]
    models, _ = await _run(store, tmp_path, turns, [PASS, PASS])
    first, second = (r for r in _results(models) if r.startswith("exit code: 0"))
    assert "too short for a good score" in first and "call finish now" in first
    assert "script is broken" not in first  # what NAU read after every passing run
    assert "passing smoke run 2" in second and "name the line that is wrong" in second


# --- the token budget -------------------------------------------------------------------------


async def test_the_coder_is_told_how_much_of_its_budget_is_left(
    store: Store, tmp_path: Path
) -> None:
    turns = [_write("1"), SMOKE, _write("2"), SMOKE, DONE]
    models, _ = await _run(store, tmp_path, turns, [FAIL, PASS], spent=0.6)
    assert all("model budget left: 40%" in r for r in _results(models) if "exit code" in r)


async def test_with_little_budget_left_a_passing_script_is_finished(
    store: Store, tmp_path: Path
) -> None:
    models, after = await _run(store, tmp_path, [_write("1"), SMOKE, DONE], [PASS], spent=0.85)
    assert after is StepName.EXECUTING
    assert models.tool_choices == ["auto", "auto", FINISH_NOW]


async def test_with_little_budget_left_a_failing_script_can_still_be_fixed(
    store: Store, tmp_path: Path
) -> None:
    turns = [_write("1"), SMOKE, _write("2"), SMOKE, DONE]
    models, after = await _run(store, tmp_path, turns, [FAIL, PASS], spent=0.85)
    assert after is StepName.EXECUTING
    assert models.tool_choices == ["auto"] * 4 + [FINISH_NOW]


async def test_the_smoke_runs_still_end_a_script_that_never_passes(
    store: Store, tmp_path: Path
) -> None:
    turns = [t for n in range(15) for t in (_write(str(n)), SMOKE)]
    with pytest.raises(P2PError) as caught:
        await _run(store, tmp_path, turns, [FAIL] * 14)
    assert caught.value.code is ErrorCode.SMOKE_EXHAUSTED

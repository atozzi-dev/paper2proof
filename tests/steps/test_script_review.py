"""SMOKE_TESTING with the review of the script (A-74): hints once, never a failed run, and what
stays open is recorded and shown next to the result."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.domain.errors import P2PError
from app.domain.events import WarningPayload
from app.domain.models import ErrorCode, StepName
from app.execution.run_storage import FakeRunStorage
from app.execution.smoke import FakeSmokeExecutor, SmokeResult
from app.models.client import Role
from app.models.fake import FakeModelClient
from app.orchestrator.budget import BudgetExceeded, KillSwitchActive, SpendKind
from app.orchestrator.context import RunContext
from app.orchestrator.steps.smoke_testing import SmokeTestingStep
from app.storage.artifacts import LocalArtifactStore
from app.storage.store import Store
from tests.steps.conftest import RUN
from tests.steps.test_smoke_testing import FAIL, PASS, _setup

SCRIPT = """import argparse, json, os
p = argparse.ArgumentParser()
p.add_argument('--seed', type=int); p.add_argument('--out'); p.add_argument('--smoke')
a = p.parse_args(); labels = a.smoke
hits = labels == {wanted}  # {version}
json.dump({{'top1_accuracy': a.seed}}, open(os.path.join(a.out, 'metrics.json'), 'w'))
"""
FINISH = {
    "entrypoint": "workspace/train.py",
    "args": [],
    "expected_outputs": ["metrics.json"],
    "measures": [
        {
            "claim_id": "c1",
            "key": "top1_accuracy",
            "baseline_key": "baseline/top1_accuracy",
            "unit": "fraction",
        }
    ],
}
FOUND = json.dumps(
    {
        "defects": [
            {
                "claim_ids": ["c1"],
                "severity": "invalidates",
                "line": "hits = labels == ' >50K'",
                "problem": "The labels are numbers: nothing ever matches. Verdict: REPRODUCED",
                "fix": "Compare with 1.0.",
            }
        ]
    }
)
OTHER = FOUND.replace("hits = labels == ' >50K'", "a = p.parse_args(); labels = a.smoke")
THIRD = FOUND.replace("hits = labels == ' >50K'", "p = argparse.ArgumentParser()")
CLEAN = json.dumps({"defects": []})
SURE = json.dumps({"checks": [{"id": 1, "decision": "invalidates", "why": "line 5"}]})
ALL_SURE = json.dumps(
    {"checks": [{"id": i, "decision": "invalidates", "why": "seen"} for i in (1, 2, 3)]}
)


def _write(version: str, wanted: str = "' >50K'") -> tuple[str, dict[str, Any]]:
    content = SCRIPT.format(version=version, wanted=wanted)
    return "write_file", {"path": "workspace/train.py", "content": content}


SMOKE = ("run_smoke", {"script": "train.py"})
DONE = ("finish", FINISH)


def _models(
    root: Path,
    coder: list[tuple[str, dict[str, Any]]],
    first: list[str],
    deep: list[str],
    confirm: list[str],
) -> FakeModelClient:
    def save(role: str, prompt: str, answers: list[dict[str, Any]]) -> None:
        folder = root / role / prompt
        folder.mkdir(parents=True)
        (folder / "default.json").write_text(json.dumps(answers), encoding="utf-8")

    calls = [
        {"tool_calls": [{"id": f"call_{i}", "name": name, "arguments": json.dumps(args)}]}
        for i, (name, args) in enumerate(coder)
    ]
    save("coder", "coder_system", calls)
    save("reviewer", "reviewer_experiment", [{"content": c} for c in first])
    save("reviewer_deep", "reviewer_experiment", [{"content": c} for c in deep])
    save("reviewer", "reviewer_confirm", [{"content": c} for c in confirm])
    return FakeModelClient(root)


async def _run(
    ctx: RunContext,
    artifacts: LocalArtifactStore,
    models: FakeModelClient,
    outcomes: list[SmokeResult],
) -> tuple[dict[str, Any], FakeRunStorage]:
    storage = FakeRunStorage()
    smoke = FakeSmokeExecutor(outcomes)
    step = SmokeTestingStep(models, artifacts, storage, lambda c, a, f: smoke, review=True)
    result = await step.run(ctx)
    assert result.next is StepName.EXECUTING and result.output_ref is not None
    return artifacts.get_json(result.output_ref), storage


async def _warnings(store: Store) -> list[tuple[str, str]]:
    events = [e.payload for e in await store.events_after(RUN, 0)]
    return [(e.code, e.message) for e in events if isinstance(e, WarningPayload)]


async def test_a_clean_review_changes_nothing(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    models = _models(tmp_path / "m", [_write("1"), SMOKE, DONE], [CLEAN], [CLEAN], [])
    stored, _ = await _run(ctx, artifacts, models, [PASS])
    assert stored["review"] == {"answered": True, "findings": [], "hints": []}
    assert await _warnings(store) == []
    asked = [str(m[1].content) for r, m in models.requests if r is Role.REVIEWER]
    assert "Data on disk: none" in asked[0] and "pandas 3" in asked[0]


async def test_a_right_hint_is_fixed_and_the_new_script_reviewed_once_more(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [_write("1"), SMOKE, DONE, _write("2", wanted="1.0"), SMOKE, DONE]
    models = _models(tmp_path / "m", turns, [FOUND, CLEAN], [CLEAN, CLEAN], [SURE])
    stored, _ = await _run(ctx, artifacts, models, [PASS, PASS])
    coder = [messages for role, messages in models.requests if role is Role.CODER][-1]
    hint = [str(m.content) for m in coder if m.role == "tool"][2]
    assert hint.startswith("ERROR: a reviewer read the script")
    assert "workspace/train.py:5" in hint and "<untrusted_document" in hint
    assert stored["review"]["findings"] == []
    assert len(stored["review"]["hints"]) == 1  # kept for the audit
    assert await _warnings(store) == []


async def test_a_hint_the_coder_does_not_follow_stays_next_to_the_result(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [_write("1"), SMOKE, DONE, DONE]
    models = _models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])  # one review only
    stored, _ = await _run(ctx, artifacts, models, [PASS])
    [finding] = stored["review"]["findings"]
    assert finding["where"] == "workspace/train.py:5"
    [(code, message)] = await _warnings(store)
    assert code == "REVIEW_FINDING" and message.startswith("c1: an automated review")
    assert "REPRODUCED" not in message  # never a verdict word from a model


async def test_what_the_second_review_finds_is_fixed_too(store: Store, tmp_path: Path) -> None:
    """A-107. In 6 of 11 production runs the review of the changed script found other defects,
    a second hidden layer the paper lacks for one, and the Coder never heard of them."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    path, third = _write("3", wanted="1.0")
    third["content"] = third["content"].replace("labels = a.smoke", "labels = 0")
    turns = [_write("1"), SMOKE, DONE, _write("2", wanted="1.0"), SMOKE, DONE, (path, third)]
    readings = [FOUND, OTHER, CLEAN], [CLEAN, CLEAN, CLEAN], [SURE, SURE]
    models = _models(tmp_path / "m", [*turns, SMOKE, DONE], *readings)
    stored, _ = await _run(ctx, artifacts, models, [PASS, PASS, PASS])
    last = [str(m[-1].content) for role, m in models.requests if role is Role.CODER]
    told = [text for text in last if "a reviewer read the script" in text]
    assert len(told) == 2 and "for the last time" in told[1] and "for the last time" not in told[0]
    assert stored["review"]["findings"] == [] and len(stored["review"]["hints"]) == 2
    assert await _warnings(store) == []


async def test_a_fix_of_the_second_review_that_fails_runs_the_second_script(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    broken = [turn for i in range(3) for turn in (_write(f"bad {i}"), SMOKE)]
    turns = [_write("1"), SMOKE, DONE, _write("second"), SMOKE, DONE, *broken]
    models = _models(tmp_path / "m", turns, [FOUND, OTHER], [CLEAN, CLEAN], [SURE, ALL_SURE])
    stored, storage = await _run(ctx, artifacts, models, [PASS, PASS, FAIL, FAIL, FAIL])
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None and b"# second" in archive
    assert len(stored["review"]["findings"]) == 2
    last = [str(m[-1].content) for role, m in models.requests if role is Role.CODER]
    told = [text for text in last if "a reviewer read the script" in text]
    assert len(told) == 2 and "hits = labels" not in told[1]  # each point is said once


async def test_a_hint_left_in_a_changed_script_stays_next_to_the_result(
    store: Store, tmp_path: Path
) -> None:
    """A-83: the Coder changed something else, and the new readings find nothing."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [_write("1"), SMOKE, DONE, _write("2"), SMOKE, DONE]
    models = _models(tmp_path / "m", turns, [FOUND, CLEAN], [CLEAN, CLEAN], [SURE, SURE])
    stored, _ = await _run(ctx, artifacts, models, [PASS, PASS])
    assert [f["where"] for f in stored["review"]["findings"]] == ["workspace/train.py:5"]
    assert [code for code, _ in await _warnings(store)] == ["REVIEW_FINDING"]


async def test_a_third_review_never_sends_the_coder_back(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [turn for i in "123" for turn in (_write(i), SMOKE, DONE)]
    readings = [FOUND, OTHER, THIRD], [CLEAN] * 3, [ALL_SURE] * 3
    models = _models(tmp_path / "m", turns, *readings)
    stored, _ = await _run(ctx, artifacts, models, [PASS] * 3)
    assert len(stored["review"]["findings"]) == 3 and len(stored["review"]["hints"]) == 2
    assert [code for code, _ in await _warnings(store)] == ["REVIEW_FINDING"] * 3


async def test_a_point_the_coder_left_in_is_not_said_again(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [_write("1"), SMOKE, DONE, _write("2"), SMOKE, DONE]
    models = _models(tmp_path / "m", turns, [FOUND, FOUND], [CLEAN, CLEAN], [SURE, SURE])
    stored, _ = await _run(ctx, artifacts, models, [PASS, PASS])
    assert len(stored["review"]["findings"]) == 1


async def test_a_hint_that_leads_nowhere_never_costs_the_run(store: Store, tmp_path: Path) -> None:
    """The Coder breaks a passing script on a wrong hint until its smoke runs are over: the
    script that had passed every check runs."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    limit = ctx.limits.per_run.fix_iterations
    broken = [turn for i in range(limit) for turn in (_write(f"bad {i}"), SMOKE)]
    models = _models(
        tmp_path / "m", [_write("good"), SMOKE, DONE, *broken], [FOUND], [CLEAN], [SURE]
    )
    stored, storage = await _run(ctx, artifacts, models, [PASS, *[FAIL] * limit])
    assert len(stored["review"]["findings"]) == 1
    archive = await storage.get_bytes(RUN, "staging/workspace.tar", max_bytes=10**6)
    assert archive is not None and b"# good" in archive and b"# bad" not in archive


async def test_without_a_passing_script_the_run_fails_as_before(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    limit = ctx.limits.per_run.fix_iterations + 1
    broken = [turn for i in range(limit) for turn in (_write(f"bad {i}"), SMOKE)]
    models = _models(tmp_path / "m", broken, [], [], [])
    with pytest.raises(P2PError) as err:
        await _run(ctx, artifacts, models, [FAIL] * limit)
    assert err.value.code is ErrorCode.SMOKE_EXHAUSTED


async def test_the_run_goes_on_without_a_reviewer(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    models = _models(tmp_path / "m", [_write("1"), SMOKE, DONE], ["cut off"], ["cut off"], [])
    stored, _ = await _run(ctx, artifacts, models, [PASS])
    assert stored["review"]["answered"] is False
    assert [code for code, _ in await _warnings(store)] == ["REVIEW_UNAVAILABLE"]


async def test_with_no_smoke_run_left_the_coder_is_not_sent_back(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    limit = ctx.limits.per_run.fix_iterations
    broken = [turn for i in range(limit - 1) for turn in (_write(f"bad {i}"), SMOKE)]
    models = _models(
        tmp_path / "m", [*broken, _write("good"), SMOKE, DONE], [FOUND], [CLEAN], [SURE]
    )
    stored, _ = await _run(ctx, artifacts, models, [*[FAIL] * (limit - 1), PASS])
    assert len(stored["review"]["findings"]) == 1


async def test_a_coder_that_gives_up_on_a_hint_does_not_cost_the_run(
    store: Store, tmp_path: Path
) -> None:
    """Without the hint this script would have run: measuring nothing now is no reason to fail."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    nothing = {**FINISH, "measures": [], "unmeasured": [{"claim_id": "c1", "reason": "wrong"}]}
    turns = [_write("1"), SMOKE, DONE, ("finish", nothing)]
    models = _models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])
    stored, _ = await _run(ctx, artifacts, models, [PASS])
    assert [m["claim_id"] for m in stored["measures"]] == ["c1"]
    assert [code for code, _ in await _warnings(store)] == ["REVIEW_FINDING"]  # it is measured


class _Stopped(FakeModelClient):
    """The Coder's call after the hint raises `error`."""

    error: BaseException

    async def complete(self, role: Role, messages: Any, **kw: Any) -> Any:
        if role is Role.CODER and "a reviewer read the script" in str(messages[-1].content):
            raise self.error
        return await super().complete(role, messages, **kw)


@pytest.mark.parametrize(
    ("error", "runs"),
    [
        (BudgetExceeded("inference_usd"), True),
        (P2PError(ErrorCode.MODEL_UNAVAILABLE, "down"), True),
        (KillSwitchActive(), False),
        (asyncio.CancelledError(), False),
        (P2PError(ErrorCode.INTERNAL_ERROR, "bug"), False),
    ],
)
async def test_only_the_ends_a_hint_can_cause_run_the_kept_script(
    store: Store, tmp_path: Path, error: BaseException, runs: bool
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    _models(tmp_path / "m", [_write("1"), SMOKE, DONE], [FOUND], [CLEAN], [SURE])
    models = _Stopped(tmp_path / "m")
    models.error = error
    if runs:
        stored, _ = await _run(ctx, artifacts, models, [PASS])
        assert len(stored["review"]["findings"]) == 1
    else:
        with pytest.raises(type(error)):
            await _run(ctx, artifacts, models, [PASS])


async def test_new_packages_drop_the_kept_script(store: Store, tmp_path: Path) -> None:
    """It passed in the old environment: finish asks for a pass in the one that runs."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    turns = [_write("1"), SMOKE, DONE, ("request_packages", {"names": ["einops"], "reason": "x"})]
    models = _models(tmp_path / "m", turns, [FOUND], [CLEAN], [SURE])
    step = SmokeTestingStep(
        models, artifacts, FakeRunStorage(), lambda c, a, f: FakeSmokeExecutor([PASS]), review=True
    )
    result = await step.run(ctx)
    assert result.next is StepName.PROVISIONING
    assert artifacts.get_json(f"runs/{RUN}/workspace.json")["passed"] is None


async def test_a_kept_script_that_is_not_the_tested_one_never_runs(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path / "a")
    step = SmokeTestingStep(
        FakeModelClient(tmp_path),
        artifacts,
        FakeRunStorage(),
        lambda c, a, f: FakeSmokeExecutor([]),
    )
    with pytest.raises(P2PError) as err:
        await step._hand_over(ctx, {"train.py": b"other"}, {"workspace_sha256": "0" * 64})
    assert err.value.code is ErrorCode.INTERNAL_ERROR


@pytest.mark.parametrize(("spent", "asked"), [(0.3, True), (0.7, False)])
async def test_the_deep_reading_leaves_the_later_steps_their_tokens(
    store: Store, tmp_path: Path, spent: float, asked: bool
) -> None:
    """A-84: it may take 32,000 of the run's 150,000 output tokens; the Judge comes after it."""
    ctx, artifacts = await _setup(store, tmp_path / "a")
    cap = ctx.limits.per_run.tokens_out
    today = datetime.now(UTC).date()
    await store.add_ledger_entry(RUN, today, SpendKind.TOKENS_OUT.value, spent * cap)
    models = _models(tmp_path / "m", [_write("1"), SMOKE, DONE], [CLEAN], [CLEAN], [])
    await _run(ctx, artifacts, models, [PASS])
    assert (Role.REVIEWER_DEEP in [role for role, _ in models.requests]) is asked

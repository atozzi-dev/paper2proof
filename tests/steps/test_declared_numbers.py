"""SMOKE_TESTING and what the script says it uses (A-76). Production, 2026-12-31, Distillation
(1503.02531): `TRAIN_CASES = 60000` was never read, the script trained on 50,000 rows, and the run
was judged at full scale with "all 5 listed conditions match the paper"."""

import json
from pathlib import Path
from typing import Any

from app.domain.events import WarningPayload
from app.domain.models import DatasetReq, SetupItem, SetupKind, StepName
from app.execution.run_storage import FakeRunStorage
from app.execution.smoke import FakeSmokeExecutor
from app.models.client import Role
from app.models.fake import FakeModelClient
from app.orchestrator.steps.smoke_testing import SmokeTestingStep
from app.storage.store import Store
from tests.steps.conftest import RUN
from tests.steps.test_smoke_testing import MNIST_SCHEMA, PASS, _setup

CASES = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "review" / "s16_scripts.json").read_text("utf-8")
)
DISTILLATION = next(c for c in CASES if c["name"] == "distillation_clips_gradients_not_weights")
SCRIPT = str(DISTILLATION["files"][DISTILLATION["script"]])
ROWS = SetupItem(
    id="s1", name="training cases", kind=SetupKind.NUMBER, paper="60000", planned="60000",
    source_ref="Sec. 3",
)  # fmt: skip


def _finish(value: str) -> tuple[str, dict[str, Any]]:
    return "finish", {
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
        "setup": [
            {"id": "s1", "value": value, "where": "workspace/train.py", "as_paper": True},
        ],
    }


def _write(content: str) -> tuple[str, dict[str, Any]]:
    return "write_file", {"path": "workspace/train.py", "content": content}


SMOKE = ("run_smoke", {"script": "train.py"})


async def _run(
    store: Store, tmp_path: Path, turns: list[tuple[str, dict[str, Any]]], rows: int, smokes: int
) -> tuple[dict[str, Any], list[str], list[str]]:
    folder = tmp_path / "m" / "coder" / "coder_system"
    folder.mkdir(parents=True)
    calls = [
        {"tool_calls": [{"id": f"call_{i}", "name": name, "arguments": json.dumps(args)}]}
        for i, (name, args) in enumerate(turns)
    ]
    (folder / "default.json").write_text(json.dumps(calls), encoding="utf-8")
    mnist = DatasetReq(kind="hf", id="ylecun/mnist")
    report = {"dataset_schemas": [{**MNIST_SCHEMA, "rows": rows}]}
    ctx, artifacts = await _setup(
        store, tmp_path / "a", datasets=[mnist], report=report, setup=[ROWS]
    )
    models = FakeModelClient(tmp_path / "m")
    smoke = FakeSmokeExecutor([PASS] * smokes)
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    result = await step.run(ctx)
    assert result.next is StepName.EXECUTING and result.output_ref is not None
    coder = [m for role, m in models.requests if role is Role.CODER][-1]
    errors = [str(m.content) for m in coder if m.role == "tool"]
    warned = [e.payload for e in await store.events_after(RUN, 0)]
    codes = [w.code for w in warned if isinstance(w, WarningPayload)]
    return (
        artifacts.get_json(result.output_ref),
        [e for e in errors if e.startswith("ERROR: setup")],
        codes,
    )


async def test_the_distillation_script_is_refused_and_the_honest_number_is_reduced_scale(
    store: Store, tmp_path: Path
) -> None:
    """The planned 60,000 is not asked for again: no script can train on it here."""
    honest = SCRIPT.replace("TRAIN_CASES = 60000", "TRAIN_CASES = 50000").replace(
        "n_train = n - n_test\n", "n_train = min(TRAIN_CASES, n - n_test)\n"
    )
    turns = [_write(SCRIPT), SMOKE, _finish("60000"), _write(honest), SMOKE, _finish("50000")]
    stored, errors, codes = await _run(store, tmp_path, turns, rows=60_000, smokes=2)
    [error] = errors
    assert "setup s1" in error and "The only split on disk has 60000" in error
    [record] = stored["setup"]
    assert (record["used"], record["matches_paper"]) == ("50000", False)
    assert codes.count("SETUP_DEVIATION") == 1


async def test_an_impossible_number_finished_twice_is_never_full_scale(
    store: Store, tmp_path: Path
) -> None:
    read = SCRIPT.replace("def main", "print(TRAIN_CASES)\n\n\ndef main", 1)
    assert read != SCRIPT
    turns = [_write(read), SMOKE, _finish("60000"), _finish("60000")]
    stored, errors, codes = await _run(store, tmp_path, turns, rows=60_000, smokes=1)
    assert len(errors) == 1
    [record] = stored["setup"]
    assert record["matches_paper"] is False and record["used"].startswith("fewer than 60000")
    assert codes.count("SETUP_DEVIATION") == 1


async def test_with_enough_rows_an_unused_constant_is_still_refused(
    store: Store, tmp_path: Path
) -> None:
    used = SCRIPT.replace("n_train = n - n_test\n", "n_train = min(TRAIN_CASES, n - n_test)\n")
    turns = [_write(SCRIPT), SMOKE, _finish("60000"), _write(used), SMOKE, _finish("60000")]
    stored, errors, codes = await _run(store, tmp_path, turns, rows=70_000, smokes=2)
    [error] = errors
    assert "60000 is only given to TRAIN_CASES in workspace/train.py, which nothing reads" in error
    assert stored["setup"][0]["matches_paper"] is True and "SETUP_DEVIATION" not in codes

"""SMOKE_TESTING, ANALYZING and VERDICT on a run whose training schedule we chose (A-85)."""

from pathlib import Path
from typing import Any

import pytest

from app.domain.events import VerdictReadyPayload
from app.domain.models import DatasetReq, PlanSchedule, VerdictKind
from app.orchestrator.steps.smoke_testing import _rows_of_the_training_split
from app.storage.store import Store
from tests.steps import test_execute_to_verdict as verdicts
from tests.steps.test_declared_numbers import SCRIPT, SMOKE, _finish, _run, _write
from tests.steps.test_two_splits import CIFAR, TEST, TEST_SCHEMA, TRAIN, TRAIN_SCHEMA, _plan

TWO = [DatasetReq(kind="hf", id="ylecun/mnist", split=s) for s in ("train", "test")]
USED = "n_train = min(TRAIN_CASES, n - n_test)\n"
HOLDS_OUT = SCRIPT.replace("n_train = n - n_test\n", f"{USED}        n_val = n_train // 10\n")
FOLDERS = '\nSPLITS = ("train/", "test/")\n'  # the script names both, as A-75 asks


def test_the_training_split_is_counted_when_the_test_rows_come_from_another() -> None:
    schemas = [TRAIN_SCHEMA, TEST_SCHEMA]
    assert _rows_of_the_training_split(_plan(TRAIN, TEST), schemas) == TRAIN_SCHEMA["rows"]
    assert _rows_of_the_training_split(_plan(TRAIN), schemas[:1]) is None  # the A-76 rule's case
    assert _rows_of_the_training_split(_plan(TRAIN, CIFAR), schemas) is None
    assert _rows_of_the_training_split(_plan(TRAIN, TEST), []) is None


async def test_the_finish_records_what_the_paper_does_not_give(
    store: Store, tmp_path: Path
) -> None:
    turns = [_write(SCRIPT), SMOKE, _finish("60000"), _finish("60000")]
    stored, _, _ = await _run(store, tmp_path, turns, 70000, 1)
    assert stored["unstated_schedule"] == ["training length", "learning rate"]


async def test_validation_rows_are_told_once_and_then_judged_at_reduced_scale(
    store: Store, tmp_path: Path
) -> None:
    turns = [_write(HOLDS_OUT + FOLDERS), SMOKE, _finish("60000"), _finish("60000")]
    stored, told, _ = await _run(
        store, tmp_path, turns, 60000, 1, datasets=TWO, splits=("train", "test")
    )
    assert any("takes validation rows out of them (workspace/train.py:" in t for t in told)
    [record] = stored["setup"]
    assert record["matches_paper"] is False and "validation" in record["used"]


def test_a_validation_split_of_its_own_takes_no_training_rows() -> None:
    own = TEST.model_copy(update={"split": "validation"})
    schemas = [TRAIN_SCHEMA, {**TEST_SCHEMA, "split": "validation"}]
    assert _rows_of_the_training_split(_plan(TRAIN, own), schemas) is None


async def test_the_honest_number_after_the_hint_is_not_sent_back_to_the_planned_one(
    store: Store, tmp_path: Path
) -> None:
    honest = HOLDS_OUT.replace("TRAIN_CASES = 60000", "TRAIN_CASES = 54000") + FOLDERS
    turns = [
        _write(HOLDS_OUT + FOLDERS), SMOKE, _finish("60000"),
        _write(honest), SMOKE, _finish("54000"),
    ]  # fmt: skip
    stored, told, _ = await _run(
        store, tmp_path, turns, 60000, 2, datasets=TWO, splits=("train", "test")
    )
    assert len(told) == 1 and stored["setup"][0]["used"] == "54000"


async def test_a_run_planned_at_reduced_scale_keeps_its_own_reasons(
    store: Store, tmp_path: Path
) -> None:
    raw = verdicts._results([0.90, 0.91, 0.90], [0.92, 0.93, 0.92])
    _, events = await verdicts._verdict(store, tmp_path, raw, unstated=["learning rate"])
    ready = next(p for p in events if isinstance(p, VerdictReadyPayload))
    assert "Run at reduced scale: 10% of the data" in ready.explanation_md
    assert "were chosen for this run" not in ready.explanation_md


@pytest.mark.parametrize(
    ("unstated", "kind"),
    [
        (None, VerdictKind.NOT_REPRODUCED),  # a run from before the rule
        ([], VerdictKind.NOT_REPRODUCED),
        (["learning rate"], VerdictKind.INCONCLUSIVE),
        ("learning rate", VerdictKind.INCONCLUSIVE),  # not readable: fails closed
    ],
)
async def test_a_chosen_schedule_never_ends_in_not_reproduced(
    store: Store, tmp_path: Path, unstated: Any, kind: VerdictKind
) -> None:
    raw = verdicts._results([0.90, 0.91, 0.90], [0.92, 0.93, 0.92], scale=verdicts.FULL)
    verdict, events = await verdicts._verdict(store, tmp_path, raw, full=True, unstated=unstated)
    assert verdict.kind is kind
    ready = next(p for p in events if isinstance(p, VerdictReadyPayload))
    assert ("Run at reduced scale" in ready.explanation_md) is (kind is VerdictKind.INCONCLUSIVE)


async def test_the_planner_s_quotes_say_what_the_paper_gives(store: Store, tmp_path: Path) -> None:
    """A-86: the same script and conditions, with the paper's sentence on the learning rate."""
    turns = [_write(SCRIPT), SMOKE, _finish("60000"), _finish("60000")]
    quoted = PlanSchedule(learning_rate="a learning rate of 10 that decays")
    stored, _, _ = await _run(store, tmp_path, turns, 70000, 1, schedule=quoted)
    assert stored["unstated_schedule"] == ["training length"]

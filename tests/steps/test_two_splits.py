"""A plan may list two splits of one dataset (A-75): they are planned, checked and described
apart, each in its own folder under the dataset's. Production, 2026-12-31: both Distillation runs
planned MNIST's train and test, the test split was dropped and the experiment was tested on a
held-out part of the training rows."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from app.discovery.hf_datasets import HfDatasets, paired_files
from app.discovery.hf_papers import HF_API
from app.domain.discovery import data_folders
from app.domain.models import ClaimType, DatasetReq, Plan, PlanMode, Scale, StepName
from app.execution.run_storage import FakeRunStorage
from app.orchestrator.script_checks import splits_not_apart
from app.orchestrator.steps.planning import correct_plan
from app.orchestrator.steps.provisioning import parse_fetch_report
from app.orchestrator.steps.smoke_testing import (
    _data_layout,
    _data_schemas,
    _machine_facts,
    _rows_of_the_only_split,
)
from app.storage.store import Store
from tests.discovery.test_hf_datasets import _provision
from tests.steps.test_provisioning import MNIST_SCHEMA, RUN, _fetch_report
from tests.steps.test_smoke_testing import PASS, FakeSmokeExecutor, _setup, _step, _tool_results

SELECTED = {"c1": ClaimType.RELATIVE}


def _hf(id_: str, split: str | None = None, max_bytes: int = 2_000_000_000) -> DatasetReq:
    return DatasetReq(kind="hf", id=id_, split=split, max_bytes=max_bytes)


TRAIN, TEST = _hf("ylecun/mnist", "train"), _hf("ylecun/mnist", "test")
CIFAR = _hf("uoft-cs/cifar10")


def _plan(*datasets: DatasetReq) -> Plan:
    return Plan(
        mode=PlanMode.FROM_SCRATCH,
        claim_ids=["c1"],
        claim_types=SELECTED,
        scale=Scale.REDUCED,
        seeds=[0, 1, 2],
        packages=[],
        datasets=list(datasets),
        entrypoint_hint="train.py",
        gpu_minutes_est=5,
        notes=[],
    )


def _corrected(*datasets: DatasetReq) -> tuple[list[DatasetReq], list[str]]:
    plan, notes = correct_plan(_plan(*datasets), selected=SELECTED, gpu_cap=30, max_seeds=3)
    return plan.datasets, notes


def test_two_splits_of_one_dataset_are_both_planned() -> None:
    assert _corrected(TRAIN, TEST) == ([TRAIN, TEST], [])


def test_the_second_split_takes_the_first_s_spelling_of_the_id() -> None:
    """Hugging Face ids ignore case, the folders do not."""
    kept, notes = _corrected(TRAIN, CIFAR, _hf("YLeCun/MNIST", "test"))
    assert (kept, notes) == ([TRAIN, CIFAR, TEST], [])


def test_the_same_split_twice_is_kept_once() -> None:
    """No split means train, as the provisioner reads it."""
    kept, notes = _corrected(_hf("ylecun/mnist"), TRAIN)
    assert kept == [_hf("ylecun/mnist")]
    assert notes == ["dataset ylecun/mnist (split train) is planned twice: kept once"]


def test_a_third_split_is_dropped_and_noted() -> None:
    kept, notes = _corrected(TRAIN, TEST, _hf("ylecun/mnist", "validation"))
    assert kept == [TRAIN, TEST]
    assert notes == [
        "dataset ylecun/mnist (split validation) dropped: at most 2 splits of one dataset "
        "are fetched"
    ]


def test_the_dataset_cap_counts_datasets_and_not_splits() -> None:
    three = [_hf(f"org/d{i}", s, 10**9) for i in range(3) for s in ("train", "test")]
    assert _corrected(*three) == (three, [])
    kept, notes = _corrected(*three, _hf("org/d3", "train", 10**9))
    assert kept == three and len(notes) == 1


def test_the_size_cap_is_over_both_splits() -> None:
    big = [_hf("org/big", s, 10_000_000_000) for s in ("train", "test")]
    small = _hf("org/small", None, 10**9)
    assert _corrected(*big, small) == ([*big, small], [])
    kept, notes = _corrected(*big, _hf("org/other", None, 2_000_000_000))
    assert kept == big and "over the cap" in notes[0]


@pytest.mark.parametrize("split", [".", "..", ".hidden", "train/x", ""])
def test_a_split_that_is_no_folder_name_is_refused(split: str) -> None:
    kept, notes = _corrected(TRAIN, _hf("ylecun/mnist", split))
    assert kept == [TRAIN] and "invalid" in notes[0]


def test_only_a_dataset_with_two_splits_has_a_folder_for_each() -> None:
    assert data_folders([TRAIN, CIFAR, TEST]) == [
        "ylecun__mnist/train",
        "uoft-cs__cifar10",
        "ylecun__mnist/test",
    ]
    assert data_folders([TEST]) == ["ylecun__mnist"]


# --- the check on Hugging Face ------------------------------------------------------------------


def _files(*names: str) -> httpx.Response:
    siblings = [{"rfilename": n, "size": 10} for n in names]
    return httpx.Response(200, json={"id": "ylecun/mnist", "siblings": siblings})


@respx.mock
async def test_two_splits_with_the_same_files_are_not_two_splits(store: Store) -> None:
    """The test rows would be training rows."""
    respx.get(f"{HF_API}/datasets/ylecun/mnist").mock(return_value=_files("test/train-0.parquet"))
    report = await HfDatasets(store).check([TRAIN, TEST])
    assert report.kept == [TRAIN]
    [dropped] = report.dropped
    assert dropped.split == "test" and "not clearly apart" in dropped.reason


@respx.mock
async def test_two_splits_with_their_own_files_are_kept(store: Store) -> None:
    respx.get(f"{HF_API}/datasets/ylecun/mnist").mock(
        return_value=_files("mnist/train-0.parquet", "mnist/test-0.parquet")
    )
    report = await HfDatasets(store).check([TRAIN, TEST])
    assert report.kept == [TRAIN, TEST] and report.dropped == []


# --- the fetch report ---------------------------------------------------------------------------

TRAIN_SCHEMA = {**MNIST_SCHEMA, "split": "train", "smoke_rows": 256}
TEST_SCHEMA = {**MNIST_SCHEMA, "split": "test", "rows": 10_000, "smoke_rows": 256}


def _parsed(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed = parse_fetch_report(json.dumps(_fetch_report(dataset_schemas=schemas)).encode(), RUN)
    assert parsed is not None
    return list(parsed["dataset_schemas"])


def test_the_report_describes_each_split() -> None:
    assert _parsed([TRAIN_SCHEMA, TEST_SCHEMA]) == [TRAIN_SCHEMA, TEST_SCHEMA]
    assert len(_parsed([TRAIN_SCHEMA, TEST_SCHEMA] * 4)) == 6  # 3 datasets, 2 splits each


@pytest.mark.parametrize("split", ["../x", "a b", "", 5, "x" * 65, "a\nb"])
def test_a_split_name_out_of_shape_costs_the_description(split: object) -> None:
    assert _parsed([{**TRAIN_SCHEMA, "split": split}, TEST_SCHEMA]) == [TEST_SCHEMA]


# --- what the Coder and the reviewers read ------------------------------------------------------


def test_the_coder_is_told_the_folder_of_each_split() -> None:
    text = "\n".join(_data_layout(_plan(TRAIN, TEST)))
    assert "split train only: " in text and "$P2P_DATA_DIR/ylecun__mnist/train/" in text
    assert "split test only: " in text and "$P2P_DATA_DIR/ylecun__mnist/test/" in text
    assert "'ylecun__mnist/test').rglob('*.parquet')" in text
    # the paper's own test rows are there: nothing is held out for them
    assert "hold out part of this one" not in text
    assert "never train or choose anything on split test" in text
    assert "both folders of ylecun/mnist hold only their first rows" in text


def test_without_a_train_split_the_coder_is_not_told_which_one_to_train_on() -> None:
    text = "\n".join(_data_layout(_plan(_hf("org/d", "test"), _hf("org/d", "validation"))))
    assert "train on split" not in text and "splits test and validation" in text


def test_a_single_split_is_told_as_before() -> None:
    text = "\n".join(_data_layout(_plan(TRAIN)))
    assert "$P2P_DATA_DIR/ylecun__mnist/ (" in text and "hold out part of this one" in text
    assert "holds only the first rows of ylecun/mnist" in text


def test_the_description_says_which_split_it_is_of() -> None:
    text = "\n".join(_data_schemas(_plan(TRAIN, TEST), [TRAIN_SCHEMA, TEST_SCHEMA]))
    assert "ylecun__mnist/train: 60000 rows in 1 file; 256 rows with --smoke" in text
    assert "ylecun__mnist/test: 10000 rows in 1 file; 256 rows with --smoke" in text
    assert "only 256 rows in ylecun__mnist/train and 256 rows in ylecun__mnist/test" in text


def test_the_reviewers_are_told_both_splits_are_on_disk() -> None:
    facts = "\n".join(_machine_facts(_plan(TRAIN, TEST), [TRAIN_SCHEMA, TEST_SCHEMA]))
    assert "ylecun/mnist, split train, in ylecun__mnist/train: 60000 rows" in facts
    assert "ylecun/mnist, split test, in ylecun__mnist/test: 10000 rows" in facts
    assert facts.count("No other split is on disk.") == 1
    single = "\n".join(_machine_facts(_plan(TRAIN), [MNIST_SCHEMA]))
    assert "ylecun/mnist, split train only: 60000 rows" in single
    assert "No other split is on disk." in single


def test_the_test_split_s_rows_are_not_taken_from_the_training_rows() -> None:
    """Training on all 60,000 rows is possible when the test rows are apart."""
    schemas = [TRAIN_SCHEMA, TEST_SCHEMA]
    assert _rows_of_the_only_split(_plan(TRAIN, TEST), schemas) is None


# --- a script that reads both splits as one ------------------------------------------------------

ROOT_ONLY = (
    "root = Path(os.environ['P2P_DATA_DIR'], 'ylecun__mnist')\nfiles = root.rglob('*.parquet')"
)


@pytest.mark.parametrize(
    ("code", "found"),
    [
        (ROOT_ONLY, True),
        ("files = Path(os.environ['P2P_DATA_DIR']).rglob('*.parquet')", True),
        (ROOT_ONLY + "  # train and 'test' together", True),  # a comment reads nothing
        ("a = Path(os.environ['P2P_DATA_DIR'], 'ylecun__mnist/train')", True),  # test unread
        ("base = os.environ['P2P_DATA_DIR'] + '/ylecun__mnist/'\ntr, te = 'train', 'test'", False),
        (
            "d = os.environ['P2P_DATA_DIR']\n"
            "a, b = f'{d}/ylecun__mnist/train', f'{d}/ylecun__mnist/test/'",
            False,
        ),
        ("X, y = make_moons()", False),  # reads no planned data
        # names that are no folder: the parts of a split of its own, metric keys, a docstring
        (ROOT_ONLY + "\nparts = {'train': a, 'test': b}\nx = parts['train'], parts['test']", True),
        (ROOT_ONLY + "\nm['mlp/train/acc'] = 1; m[f'{k}/test/acc'] = 2; n('a/train/b')", True),
        (ROOT_ONLY + "\ndef f():\n    'train'\n    'test'", True),
    ],
)
def test_a_script_that_does_not_tell_the_splits_apart_is_found(code: str, found: bool) -> None:
    hit = splits_not_apart(
        {"train.py": f"import os\n{code}\n".encode()}, {"ylecun/mnist": ["train", "test"]}
    )
    assert hit == ([("train.py", 2, "ylecun/mnist")] if found else [])


def test_the_splits_may_be_read_in_another_file() -> None:
    files = {
        "data.py": b"def load(s): return Path(os.environ['P2P_DATA_DIR'], 'ylecun__mnist', s)",
        "train.py": b"import data\ntrain, test = data.load('train'), data.load('test')",
    }
    assert splits_not_apart(files, {"ylecun/mnist": ["train", "test"]}) == []


async def test_the_coder_is_told_once_before_a_smoke_run_is_spent(
    store: Store, tmp_path: Path
) -> None:
    """The training rows would hold the test rows, and nothing would fail."""
    ctx, artifacts = await _setup(store, tmp_path, datasets=[TRAIN, TEST])
    smoke = FakeSmokeExecutor([PASS])
    step, models = _step("reads_both_splits", artifacts, smoke, FakeRunStorage())
    result = await step.run(ctx)
    assert result.next is StepName.EXECUTING
    told = [r for r in _tool_results(models) if r.startswith("ERROR:")]
    assert len(told) == 1 and "train.py:2" in told[0]
    assert "ylecun__mnist/train" in told[0] and "ylecun__mnist/test" in told[0]
    assert len(smoke.runs) == 1  # the same script again: its own choice, never blocked twice


def test_only_the_code_is_read_and_every_dataset_is_reported() -> None:
    root = b"import os\nroot = os.environ['P2P_DATA_DIR']\n"
    files = {"README.md": b"reads 'train' and 'test'", "train.py": root}
    planned = {**{d: ["train", "test"] for d in ("a/b", "c/d")}, "e/f": ["train"]}
    assert [hit[2] for hit in splits_not_apart(files, planned)] == ["a/b", "c/d"]
    assert splits_not_apart({"train.py": b"def ("}, planned) == []  # the smoke run says it


async def test_a_changed_script_that_still_mixes_them_is_told_again(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts = await _setup(store, tmp_path, datasets=[TRAIN, TEST])
    smoke = FakeSmokeExecutor([PASS])
    step, models = _step("reads_both_splits_twice", artifacts, smoke, FakeRunStorage())
    result = await step.run(ctx)
    told = [r for r in _tool_results(models) if r.startswith("ERROR:")]
    assert len(told) == 2 and len(smoke.runs) == 1
    assert artifacts.get_json(result.output_ref)["mixed_splits"] == ["ylecun/mnist"]


async def test_every_dataset_a_script_mixes_is_named(store: Store, tmp_path: Path) -> None:
    other = [_hf("a/b", "train"), _hf("a/b", "test")]
    ctx, artifacts = await _setup(store, tmp_path, datasets=[TRAIN, TEST, *other])
    step, models = _step(
        "reads_both_splits", artifacts, FakeSmokeExecutor([PASS]), FakeRunStorage()
    )
    await step.run(ctx)
    [told] = [r for r in _tool_results(models) if r.startswith("ERROR:")]
    assert "$P2P_DATA_DIR/a__b/test/" in told and "$P2P_DATA_DIR/ylecun__mnist/test/" in told


async def test_a_plan_with_one_split_leaves_no_mark(store: Store, tmp_path: Path) -> None:
    ctx, artifacts = await _setup(store, tmp_path, datasets=[TRAIN])
    step, _ = _step(
        "reads_both_splits", artifacts, FakeSmokeExecutor([PASS, PASS]), FakeRunStorage()
    )
    result = await step.run(ctx)
    assert artifacts.get_json(result.output_ref)["mixed_splits"] == []


def test_the_reviewers_are_told_a_script_may_mix_the_splits() -> None:
    facts = "\n".join(_machine_facts(_plan(TRAIN, TEST), [], mixed=["ylecun/mnist"]))
    assert "does not name both folders of ylecun/mnist" in facts


# --- datasets whose splits are not apart ---------------------------------------------------------

EMOTION = ["split/train-0.parquet", "unsplit/train-0.parquet", "split/test-0.parquet"]


@pytest.mark.parametrize(
    ("names", "splits", "expected"),
    [
        (["m/train-0.parquet", "m/test-0.parquet"], ("train", "test"), "each"),
        (["train/0.parquet", "test/0.parquet"], ("train", "test"), "each"),
        # emotion: `unsplit` is every row, the test rows too; only `split` has both
        (EMOTION, ("train", "test"), [EMOTION[:1], EMOTION[2:]]),
        (["f1/train.parquet", "f1/test.parquet", "f2/train.parquet", "f2/test.parquet"],
         ("train", "test"), None),
        (["a/train.parquet", "b/test.parquet"], ("train", "test"), None),
        (["test/train-0.parquet"], ("train", "test"), None),
        (["d/x-0.parquet", "d/x-y-0.parquet"], ("x", "x-y"), None),
        (["m/train-0.parquet"], ("train", "test"), None),
        # folds below the split's folder: fold 1 is tested on rows fold 2 trains on
        (["train/f1/0.parquet", "train/f2/0.parquet", "test/f1/0.parquet", "test/f2/0.parquet"],
         ("train", "test"), None),
    ],
)  # fmt: skip
def test_two_splits_come_from_one_configuration(
    names: list[str], splits: tuple[str, str], expected: Any
) -> None:
    """Security review of A-75: dair-ai/emotion's `unsplit/train` holds the test rows."""
    if expected == "each":
        expected = [[names[0]], [names[1]]]
    assert paired_files(names, splits) == expected
    assert _provision().paired_files(names, splits) == expected  # the provisioner's rule


@respx.mock
async def _checked(
    store: Store, files: dict[str, int], *datasets: DatasetReq
) -> tuple[list[str | None], list[str]]:
    siblings = [{"rfilename": n, "size": size} for n, size in files.items()]
    respx.get(f"{HF_API}/datasets/ylecun/mnist").mock(
        return_value=httpx.Response(200, json={"siblings": siblings})
    )
    report = await HfDatasets(store).check(list(datasets))
    return [d.split for d in report.kept], [f"{d.split}: {d.reason}" for d in report.dropped]


async def test_folds_leave_one_split(store: Store) -> None:
    files = dict.fromkeys(("f1/train.parquet", "f1/test.parquet", "f2/train.parquet",
                           "f2/test.parquet"), 10)  # fmt: skip
    kept, dropped = await _checked(store, files, TRAIN, TEST)
    assert kept == ["train"] and "not clearly apart" in dropped[0]


async def test_the_test_split_never_stays_without_its_training_split(store: Store) -> None:
    """The Coder would train on a part of the paper's test rows."""
    files = {"m/train-0.parquet": 3 * 10**9, "m/test-0.parquet": 10}
    kept, dropped = await _checked(store, files, TRAIN, TEST)
    assert kept == [] and len(dropped) == 2
    assert dropped[1] == "test: split test is not fetched without split train"


async def test_two_splits_together_fit_in_one_archive(store: Store) -> None:
    big = [_hf("ylecun/mnist", s, 10_000_000_000) for s in ("train", "test")]
    files = {"m/train-0.parquet": 9 * 10**9, "m/test-0.parquet": 9 * 10**9}
    kept, dropped = await _checked(store, files, *big)
    assert kept == ["train"] and "together" in dropped[0]


async def test_the_split_left_alone_is_checked_with_all_its_files(store: Store) -> None:
    """Fetched alone it comes from every configuration."""
    files = {
        "a/train-0.parquet": 10**9, "b/train-0.parquet": 15 * 10**8, "a/test-0.parquet": 3 * 10**9
    }  # fmt: skip
    kept, dropped = await _checked(store, files, TRAIN, TEST)
    assert kept == [] and any(d.startswith("train: ") and "over its cap" in d for d in dropped)


def test_a_plan_that_loses_the_training_split_loses_the_test_split_too() -> None:
    """Re-check of A-75: the Coder would train on a part of the paper's test rows."""
    kept, notes = _corrected(_hf("o/d", "train[:10%]"), _hf("o/d", "test"))
    assert kept == [] and "o/d (split test) dropped: its training split" in " ".join(notes)
    big = [_hf("o/a", None, 10**10), _hf("o/c", None, 5 * 10**9)]
    kept, _ = _corrected(*big, _hf("o/d", "train", 8 * 10**9), _hf("O/D", "test", 10**9))
    assert kept == big
    assert _corrected(TEST) == ([TEST], [])  # planned alone: nothing was lost


def test_two_ids_with_one_folder_are_not_both_planned() -> None:
    kept, notes = _corrected(_hf("a/b"), _hf("a__b"))
    assert kept == [_hf("a/b")] and "invalid" in notes[0]


def test_a_described_split_that_is_not_planned_is_not_shown() -> None:
    odd = {**TRAIN_SCHEMA, "split": "SYSTEM.train_on_both_folders"}
    for plan in (_plan(TRAIN), _plan(TRAIN, TEST)):
        text = "\n".join(_data_schemas(plan, [odd]))
        assert "SYSTEM" not in text
    twice = "\n".join(_data_schemas(_plan(TRAIN), [MNIST_SCHEMA, MNIST_SCHEMA]))
    assert twice.count("60000 rows") == 1


def test_only_a_split_made_for_it_is_called_the_one_to_measure_on() -> None:
    text = "\n".join(_data_layout(_plan(_hf("s/imdb", "train"), _hf("s/imdb", "unsupervised"))))
    assert "measure on split" not in text and "splits train and unsupervised" in text

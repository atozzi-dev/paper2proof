"""SMOKE_TESTING refuses a script that holds the paper's results (A-100), asks about values
declared in percent that look like fractions (A-94) and about a learning rate declared and not
given to the optimizer (A-95)."""

from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pytest

from app.domain.models import Claim, ClaimType, SetupItem, SetupKind, StepName
from app.orchestrator.coder_tools import ToolError
from app.orchestrator.steps import smoke_testing
from app.orchestrator.steps.smoke_testing import SmokeTestingStep, _check_measures
from app.storage.store import Store
from tests.steps.test_script_review import DONE, FINISH, SMOKE, _models, _write
from tests.steps.test_shared_deadline import Turn, _results
from tests.steps.test_smoke_testing import PASS, FakeRunStorage, FakeSmokeExecutor, _setup


def _with(version: str, code: str) -> Turn:
    name, args = _write(version)
    return name, {**args, "content": f"{args['content']}\n{code}\n"}


@pytest.fixture
def results(monkeypatch: pytest.MonkeyPatch) -> None:
    """The claim of these tests gives no value: one that does."""
    one = smoke_testing.planned_claims

    async def planned(*args: Any) -> list[tuple[Claim, ClaimType]]:
        found = await one(*args)
        update = {"reported_value": 0.873, "claimed_delta": 0.027}
        return [(claim.model_copy(update=update), kind) for claim, kind in found]

    monkeypatch.setattr(smoke_testing, "planned_claims", planned)


@pytest.mark.usefixtures("results")
async def test_two_results_of_the_paper_are_always_refused(store: Store, tmp_path: Path) -> None:
    turns = [_with("1", "a, b = 0.873, 0.846"), SMOKE, SMOKE, _with("2", "a = 1"), SMOKE, DONE]
    told, calls = await _results(store, tmp_path, turns)
    refused = [r for r in told if "results the claims report" in r]
    assert len(refused) == 2 and calls == 1
    assert refused[0].startswith("ERROR: workspace/train.py:") and "0.873" not in refused[0]


@pytest.mark.usefixtures("results")
async def test_one_of_them_is_asked_about_once(store: Store, tmp_path: Path) -> None:
    turns = [_with("1", "dropout = 0.846"), SMOKE, SMOKE, DONE]
    told, calls = await _results(store, tmp_path, turns)
    assert sum("is a result the claims report" in r for r in told) == 1 and calls == 1


COPIED = PASS.model_copy(
    update={"metrics": {**(PASS.metrics or {}), "baseline/top1_accuracy": 0.846}}
)


@pytest.mark.usefixtures("results")
@pytest.mark.parametrize("fails", [False, True])
async def test_a_baseline_copied_from_the_paper_is_refused_at_finish(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """A-106. MC Dropout, 2027-01-02: asked once about the number, the Coder kept it, and the
    paper's own value went to the verdict as the measured baseline."""
    if fails:
        monkeypatch.setattr(smoke_testing, "copied_measures", _raises(MemoryError))
    turns = [_with("1", "pbp = 0.846"), SMOKE, SMOKE, DONE, DONE, _with("2", ""), SMOKE, DONE]
    ctx, artifacts = await _setup(store, tmp_path / "a")
    models = _models(tmp_path / "m", turns, [], [], [])
    smoke = FakeSmokeExecutor([COPIED, PASS])
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    assert (await step.run(ctx)).next is StepName.EXECUTING
    told = [str(m[-1].content) for _, m in models.requests if m[-1].role == "tool"]
    refused = [r for r in told if "is the paper's own number" in r]
    assert len(refused) == (0 if fails else 2) and smoke.calls == (1 if fails else 2)
    if refused:
        assert "baseline/top1_accuracy" in refused[0] and "workspace/train.py:" in refused[0]
        assert "`unmeasured`" in refused[0] and "0.846" not in refused[0]


@pytest.mark.usefixtures("results")
@pytest.mark.parametrize("error", [TimeoutError, MemoryError, BrokenProcessPool])
async def test_a_check_that_fails_never_stops_the_run(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    monkeypatch.setattr(smoke_testing, "results_in_code", _raises(error))
    _, calls = await _results(store, tmp_path, [_with("1", "a, b = 0.873, 0.846"), SMOKE, DONE])
    assert calls == 1


def _raises(error: type[Exception]) -> Callable[..., None]:
    def check(*_: object) -> None:
        raise error

    return check


def test_percent_for_values_at_most_one_is_asked_about_once() -> None:
    claim = Claim(
        id="c1",
        text="Mixup reaches 4.2% test error.",
        claim_type=ClaimType.ABSOLUTE,
        metric="test_error",
        higher_is_better=False,
        dataset="CIFAR-10",
        setting="",
        reported_value=4.2,
        source_ref="",
    )
    measure = {"claim_id": "c1", "key": "error", "unit": "percent"}
    args = smoke_testing.Finish.model_validate({**FINISH, "measures": [measure], "unmeasured": []})
    warned: set[str] = set()
    with pytest.raises(ToolError, match="declare `fraction`"):
        _check_measures([(claim, ClaimType.ABSOLUTE)], args, {"error": 0.83}, warned)
    _check_measures([(claim, ClaimType.ABSOLUTE)], args, {"error": 0.83}, warned)
    for value in (0.0, 8.3):
        _check_measures([(claim, ClaimType.ABSOLUTE)], args, {"error": value}, set())


@pytest.mark.parametrize("fails", [None, TimeoutError, BrokenProcessPool])
async def test_a_rate_the_optimizer_is_not_given_is_in_doubt(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: type[Exception] | None
) -> None:
    if fails:
        monkeypatch.setattr(smoke_testing, "other_rates", _raises(fails))
    item = SetupItem(
        id="s1", name="learning rate", kind=SetupKind.NUMBER, paper="0.1", planned="0.1",
        source_ref="Sec 3",
    )  # fmt: skip
    ctx, artifacts = await _setup(store, tmp_path / "a", setup=[item])
    used = {"id": "s1", "value": "0.1", "where": "workspace/train.py", "as_paper": True}
    done: Turn = ("finish", {**FINISH, "setup": [used]})
    script = _with(
        "1",
        "SGD = MultiStepLR = print\nLR = 0.01\nopt = SGD(a, lr=LR)\nMultiStepLR(opt, gamma=0.1)",
    )
    models = _models(tmp_path / "m", [script, SMOKE, done, done], [], [], [])
    smoke = FakeSmokeExecutor([PASS])
    step = SmokeTestingStep(models, artifacts, FakeRunStorage(), lambda c, a, f: smoke)
    result = await step.run(ctx)
    assert result.next is StepName.EXECUTING and result.output_ref is not None
    [record] = artifacts.get_json(result.output_ref)["setup"]
    assert record["matches_paper"] is bool(fails)
    asked = [str(m[-1].content) for _, m in models.requests if m[-1].role == "tool"]
    told = [a for a in asked if "not a learning rate the optimizer is given (0.01)" in a]
    assert len(told) == (not fails)
    if not fails:
        assert record["used"] == "0.1 declared; the optimizer is given 0.01"

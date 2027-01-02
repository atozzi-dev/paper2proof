"""A script that softens probabilities again is told before its smoke run (A-91)."""

from pathlib import Path

import pytest

from app.orchestrator.steps import smoke_testing
from app.storage.store import Store
from tests.steps.test_script_review import DONE, SMOKE, _write
from tests.steps.test_shared_deadline import Turn, _broken, _results

TWICE = (
    "\nimport torch.nn.functional as F\nx = s = logits = T = 1\nteacher = kl = print"
    "\nsoft = F.softmax(teacher(x) / T, 1)\nloss = kl(s, F.softmax({again} / T, 1))\n"
)


def _script(version: str, again: str) -> Turn:
    name, args = _write(version)
    return name, {**args, "content": args["content"] + TWICE.replace("{again}", again)}


async def test_a_double_softmax_is_told_once_at_no_cost(store: Store, tmp_path: Path) -> None:
    turns = [_script("1", "soft"), SMOKE, _script("2", "logits"), SMOKE, DONE]
    results, calls = await _results(store, tmp_path, turns)
    told = [r for r in results if "softmax again" in r]
    assert len(told) == 1 and "no smoke run was spent" in told[0]
    assert calls == 1


async def test_the_last_turns_are_left_for_finishing(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke_testing, "FINISH_BELOW", 2.0)  # more than any budget has left
    results, _ = await _results(store, tmp_path, [_script("1", "soft"), SMOKE, DONE])
    assert not any("softmax again" in r for r in results)


async def test_sent_again_unchanged_it_runs(store: Store, tmp_path: Path) -> None:
    results, calls = await _results(store, tmp_path, [_script("1", "soft"), SMOKE, SMOKE, DONE])
    assert sum("softmax again" in r for r in results) == 1
    assert calls == 1


async def test_a_check_that_fails_never_stops_the_run(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke_testing, "softmax_twice", _broken)
    results, calls = await _results(store, tmp_path, [_script("1", "soft"), SMOKE, DONE])
    assert not any("softmax again" in r for r in results)
    assert calls == 1

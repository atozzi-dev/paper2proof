"""A dead CPU worker never stops the service (A-99)."""

import multiprocessing
import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

from app.orchestrator.cpu_pool import CpuPool


def double(x: int) -> int:
    return 2 * x


def die() -> None:
    os._exit(1)


def die_once(mark: str) -> str:
    """Kills the worker the first time only, as a kill for lack of memory does."""
    path = Path(mark)
    if not path.exists():
        path.touch()
        os._exit(1)
    return "done"


def slow_double(x: int, started: str, go: str) -> int:
    Path(started).touch()
    while not Path(go).exists():
        time.sleep(0.02)
    return 2 * x


def count_starts(mark: str, go: str) -> int:
    with Path(mark).open("a") as file:
        file.write("x")
    while not Path(go).exists():
        time.sleep(0.02)
    return len(Path(mark).read_text())


def refuse() -> None:
    raise ValueError("no")


def hang() -> None:
    time.sleep(60)


def _workers(count: int) -> ProcessPoolExecutor:
    from app.main import pool_start_method  # the workers import this module: kept light

    context = multiprocessing.get_context(pool_start_method())
    return ProcessPoolExecutor(max_workers=count, mp_context=context)


@pytest.fixture
def pool() -> Iterator[CpuPool]:
    made = CpuPool(_workers, size=2)
    yield made
    made.shutdown(wait=False, cancel_futures=True)


def test_a_call_that_kills_its_worker_fails_alone(pool: CpuPool) -> None:
    with pytest.raises(BrokenProcessPool):
        pool.submit(die).result(60)
    assert pool.submit(double, 21).result(60) == 42
    assert [f.result(60) for f in [pool.submit(double, n) for n in range(5)]] == [0, 2, 4, 6, 8]


def test_a_worker_killed_once_costs_nothing(pool: CpuPool, tmp_path: Path) -> None:
    assert pool.submit(die_once, str(tmp_path / "mark")).result(60) == "done"


def _start_both(pool: CpuPool, tmp_path: Path) -> None:
    go, marks = tmp_path / "both", [tmp_path / "one", tmp_path / "two"]
    calls = [pool.submit(slow_double, 1, str(mark), str(go)) for mark in marks]
    while not all(mark.exists() for mark in marks):
        time.sleep(0.02)
    go.touch()
    assert [call.result(60) for call in calls] == [2, 2]


def test_the_work_next_to_a_dead_worker_is_done_again(pool: CpuPool, tmp_path: Path) -> None:
    """The second worker is started for the call that kills it: Python 3.12 alone misses it."""
    started, go = tmp_path / "started", tmp_path / "go"
    beside = pool.submit(slow_double, 4, str(started), str(go))
    while not started.exists():
        time.sleep(0.02)
    with pytest.raises(BrokenProcessPool):
        pool.submit(die).result(60)
    go.touch()
    assert beside.result(60) == 8


def test_an_error_of_the_function_is_its_own(pool: CpuPool) -> None:
    with pytest.raises(ValueError, match="no"):
        pool.submit(refuse).result(60)
    assert pool.submit(double, 1).result(60) == 2


def test_a_worker_busy_far_too_long_is_ended() -> None:
    made = CpuPool(_workers, size=1, limit_s=3)
    try:
        with pytest.raises(TimeoutError):
            made.submit(hang).result(30)
        assert made.submit(double, 3).result(60) == 6
    finally:
        made.shutdown(wait=False, cancel_futures=True)


def test_a_call_given_up_does_not_break_the_next(pool: CpuPool, tmp_path: Path) -> None:
    go = tmp_path / "go"
    waiting = [pool.submit(slow_double, n, str(tmp_path / f"s{n}"), str(go)) for n in range(8)]
    assert waiting[-1].cancel()
    go.touch()
    assert [f.result(60) for f in waiting[:-1]] == [2 * n for n in range(7)]
    assert pool.submit(double, 1).result(60) == 2


def test_work_nobody_waits_for_does_not_hold_the_pool(tmp_path: Path) -> None:
    made = CpuPool(_workers, size=2, grace_s=1)
    try:
        never = str(tmp_path / "never")
        given_up = [made.submit(slow_double, n, str(tmp_path / f"g{n}"), never) for n in (1, 2)]
        while not all((tmp_path / f"g{n}").exists() for n in (1, 2)):
            time.sleep(0.02)
        assert all(call.cancel() for call in given_up)
        assert made.submit(double, 4).result(30) == 8  # LIMIT_S, 15 minutes, before
    finally:
        made.shutdown(wait=False, cancel_futures=True)


def test_a_call_given_up_in_line_ends_nobody(tmp_path: Path) -> None:
    """A pool says "running" of a call in line too: the two before it would be killed."""
    made = CpuPool(_workers, size=2, grace_s=0.3)
    try:
        go, marks = str(tmp_path / "go"), [tmp_path / "h1", tmp_path / "h2"]
        honest = [made.submit(count_starts, str(mark), go) for mark in marks]
        while not all(mark.exists() for mark in marks):
            time.sleep(0.02)
        made.submit(slow_double, 1, str(tmp_path / "late"), go).cancel()
        time.sleep(1.5)
        Path(go).touch()
        assert [call.result(30) for call in honest] == [1, 1]
    finally:
        made.shutdown(wait=False, cancel_futures=True)


def test_a_call_refused_for_lack_of_threads_leaves_nothing_behind(
    pool: CpuPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*_: object) -> None:
        raise RuntimeError("can't start new thread")

    assert pool.submit(double, 1).result(30) == 2
    with monkeypatch.context() as patched:
        patched.setattr("app.orchestrator.cpu_pool.threading.Timer.start", refused)
        with pytest.raises(RuntimeError, match="new thread"):
            pool.submit(double, 1)
    assert pool.submit(double, 2).result(30) == 4
    end = time.monotonic() + 10
    while pool._at_work and time.monotonic() < end:
        time.sleep(0.02)
    assert not pool._at_work


def test_no_thread_left_for_the_second_try_is_an_error(
    pool: CpuPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*_: object) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(CpuPool, "_start", refused)
    with pytest.raises(RuntimeError, match="new thread"):
        pool.submit(die).result(30)


def test_a_closed_pool_takes_no_work(pool: CpuPool) -> None:
    pool.shutdown(wait=False)
    with pytest.raises(RuntimeError):
        pool.submit(double, 1)


def test_a_pool_used_by_many_threads_loses_nothing(pool: CpuPool, tmp_path: Path) -> None:
    _start_both(pool, tmp_path)
    with ThreadPoolExecutor(8) as threads:
        calls = [
            threads.submit(pool.submit, die)
            if n in (5, 17)
            else threads.submit(pool.submit, double, n)
            for n in range(40)
        ]
        futures = [call.result(60) for call in calls]
    for n, future in enumerate(futures):
        if n in (5, 17):
            with pytest.raises(BrokenProcessPool):
                future.result(60)
        else:
            assert future.result(60) == 2 * n

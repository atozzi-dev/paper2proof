"""The CPU workers, replaced when one dies (A-99). A ProcessPoolExecutor whose worker is killed
(out of memory, a crash in a parser) refuses everything from then on: every run failed until
the service was restarted.

Each call the dead worker took down is done once more, alone in a worker of its own: the one that
kills its worker again fails by itself, the others succeed. A worker that is still busy after
`limit_s`, or `grace_s` after its caller gave up, is ended the same way, because two of them would
hold the whole pool; what it was doing is not done again. Only pure functions run here, so doing
one twice is harmless.

A pool calls back with its own lock held: nothing here calls a pool from a callback, nor with
this class's lock held (making a new one is no call)."""

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from typing import Any

log = logging.getLogger(__name__)

LIMIT_S = 900.0  # the longest wait a caller sets is far below
GRACE_S = 20.0  # most calls given up are nearly done, and ending a worker costs its neighbour


class CpuPool(Executor):
    def __init__(
        self,
        workers: Callable[[int], ProcessPoolExecutor],
        *,
        size: int,
        limit_s: float = LIMIT_S,
        grace_s: float = GRACE_S,
    ) -> None:
        self._workers = workers
        self._size = size
        self._limit_s = limit_s
        self._grace_s = grace_s
        self._lock = threading.Lock()
        self._pool = workers(size)
        self._closed = False
        self._at_work: dict[Future[Any], ProcessPoolExecutor] = {}  # in the order they came
        self._seats = threading.Semaphore(size)  # no more workers alone than in the pool

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        def call(pool: ProcessPoolExecutor) -> Future[T]:
            inner = pool.submit(fn, *args, **kwargs)
            _notice(pool)
            return inner

        pool = self._current()
        try:
            inner = call(pool)
        except RuntimeError:  # broken (a RuntimeError too) or being ended: nothing ran
            pool = self._current(instead_of=pool)
            inner = call(pool)
        outer: Future[T] = Future()
        self._follow(outer, inner, pool, call)
        return outer

    def _current(self, instead_of: ProcessPoolExecutor | None = None) -> ProcessPoolExecutor:
        """The pool in use: a new one if it is still the broken one."""
        with self._lock:
            if self._closed:
                raise RuntimeError("the CPU pool is closed")
            if instead_of is not None and self._pool is instead_of:
                log.error("cpu_pool_replaced: a worker died")
                self._pool = self._workers(self._size)
            return self._pool

    def _follow[T](
        self,
        outer: Future[T],
        inner: Future[T],
        pool: ProcessPoolExecutor,
        call: Callable[[ProcessPoolExecutor], Future[T]],
    ) -> None:
        late, over = threading.Event(), threading.Event()
        with self._lock:
            self._at_work[inner] = pool

        def end() -> None:
            if inner.running():
                late.set()
                log.error("cpu_worker_ended: busy too long, or nobody waits for it")
                _kill(pool)

        def unwanted() -> None:
            """Ends a call nobody waits for, once it had `grace_s` in a worker."""
            started = self._started(inner)
            while not over.wait(self._grace_s):
                if started:
                    end()
                    return
                started = self._started(inner)

        limit = threading.Timer(self._limit_s, end)
        limit.daemon = True

        def done(finished: Future[T]) -> None:
            limit.cancel()
            over.set()
            with self._lock:
                self._at_work.pop(inner, None)
            if late.is_set():
                _fail(outer, TimeoutError("the CPU work took too long"))
            elif _broke(finished) and not outer.cancelled():
                try:
                    self._start(outer, pool, call)
                except RuntimeError as err:  # no thread left
                    _fail(outer, err)
            else:
                _settle(outer, finished)

        def dropped(given_up: Future[T]) -> None:
            if given_up.cancelled() and not inner.cancel() and not inner.done():
                threading.Thread(target=unwanted, daemon=True).start()

        inner.add_done_callback(done)  # first: it clears up even when no thread is left
        limit.start()
        outer.add_done_callback(dropped)

    def _started(self, inner: Future[Any]) -> bool:
        """In a worker, not only in line: a pool calls both running. Work is taken in order."""
        with self._lock:
            pool = self._at_work.get(inner)
            beside = [future for future, its in self._at_work.items() if its is pool]
        return inner in beside[: self._size]

    def _start[T](
        self,
        outer: Future[T],
        broken: ProcessPoolExecutor,
        call: Callable[[ProcessPoolExecutor], Future[T]],
    ) -> None:
        threading.Thread(target=self._once_more, args=(outer, broken, call), daemon=True).start()

    def _once_more[T](
        self,
        outer: Future[T],
        broken: ProcessPoolExecutor,
        call: Callable[[ProcessPoolExecutor], Future[T]],
    ) -> None:
        with self._seats:
            self._alone(outer, broken, call)

    def _alone[T](
        self,
        outer: Future[T],
        broken: ProcessPoolExecutor,
        call: Callable[[ProcessPoolExecutor], Future[T]],
    ) -> None:
        try:
            self._current(instead_of=broken)
            if outer.cancelled():
                return
            alone = self._workers(1)
        except Exception as err:  # in a thread: nobody else would hear of it
            _fail(outer, err)
            return
        try:
            inner = call(alone)
            if not self._finishes(outer, inner):
                _kill(alone)
                _fail(outer, TimeoutError("the CPU work took too long"))
            else:
                _settle(outer, inner)
        except Exception as err:
            _fail(outer, err)
        finally:
            alone.shutdown(wait=False, cancel_futures=True)

    def _finishes(self, outer: Future[Any], inner: Future[Any]) -> bool:
        """Waits for the call, and only a little longer once its caller gave up."""
        end, given_up = time.monotonic() + self._limit_s, False
        while (left := end - time.monotonic()) > 0:
            if wait([inner], min(left, 1.0)).done:
                return True
            if outer.cancelled() and not given_up:
                given_up, end = True, min(end, time.monotonic() + self._grace_s)
        return False

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)


def _broke(future: Future[Any]) -> bool:
    return not future.cancelled() and isinstance(future.exception(), BrokenProcessPool)


def _settle(outer: Future[Any], finished: Future[Any]) -> None:
    """Gives the outcome to the caller, unless it gave up."""
    if finished.cancelled():
        outer.cancel()
    elif (error := finished.exception()) is not None:
        _fail(outer, error)
    elif outer.set_running_or_notify_cancel():
        outer.set_result(finished.result())


def _fail(outer: Future[Any], error: BaseException) -> None:
    if outer.set_running_or_notify_cancel():
        outer.set_exception(error)


def _notice(pool: ProcessPoolExecutor) -> None:
    """Python 3.12 wakes the thread that watches the workers before it starts a new one, so a
    worker that died at once was not seen until the next call. Woken again, it sees it; without
    this attribute (another Python) `limit_s` still ends the wait."""
    with contextlib.suppress(Exception):
        pool._executor_manager_thread_wakeup.wakeup()


def _kill(pool: ProcessPoolExecutor) -> None:
    """Ends the workers: the pool is then broken, and replaced by what each call follows."""
    for process in list((getattr(pool, "_processes", None) or {}).values()):
        process.kill()

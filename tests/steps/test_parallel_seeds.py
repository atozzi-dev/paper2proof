"""A-67: EXECUTING splits a CPU attempt's seeds over parallel Sandboxes, ANALYZING joins them."""

import asyncio
import json
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.domain.contracts import ExecManifest
from app.domain.errors import P2PError
from app.domain.events import JobLogPayload
from app.domain.models import ErrorCode, RunStatus, StepName
from app.execution.backend import JobHandle, JobSpec, JobState
from app.execution.run_storage import FakeRunStorage
from app.orchestrator.budget import Budget, BudgetExceeded, SpendKind
from app.orchestrator.context import RunContext
from app.orchestrator.steps.analyzing import AnalyzingStep
from app.orchestrator.steps.executing import ExecutingStep
from app.storage.artifacts import LocalArtifactStore
from app.storage.store import Store
from tests.steps.conftest import RUN
from tests.steps.test_executing import (
    NOW,
    SLUG,
    ScriptedBackend,
    _events,
    _manifest_of,
    _setup,
    _step,
    _with,
)

OK = [JobState.RUNNING, JobState.SUCCEEDED]
SHARDS_KEY = f"runs/{RUN}/exec_shards_1.json"


class TaskClock:
    """Each task has its own time: jobs watched at once do not add their waits up."""

    def __init__(self, start: float = 0.0) -> None:
        self._t: ContextVar[float] = ContextVar("t", default=start)

    def __call__(self) -> datetime:
        return NOW + timedelta(seconds=self._t.get())

    async def sleep(self, seconds: float) -> None:
        self._t.set(self._t.get() + seconds)


class _NoJobs:
    """The store before any job of the attempt was recorded."""

    def __init__(self, store: Store) -> None:
        self._store = store
        self._seen: set[str] = set()

    async def get_job(self, name: str) -> Any:
        return await self._store.get_job(name) if name in self._seen else None

    async def record_job(self, run_id: str, kind: str, name: str, *args: Any, **kw: Any) -> None:
        self._seen.add(name)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def _results(manifest: ExecManifest, seeds: list[int], **changes: Any) -> bytes:
    claims = [
        {
            **c.model_dump(mode="json", include={"claim_ref", "metric", "metric_key"}),
            "claim_type": c.claim_type.value,
            "higher_is_better": c.higher_is_better,
            "per_seed": [{"seed": s, "value": 0.9 + s / 100, "ok": True} for s in seeds],
            "baseline": {
                "name": c.baseline_name,
                "key": c.baseline_key,
                "per_seed": [{"seed": s, "value": 0.8} for s in seeds],
            },
        }
        for c in manifest.claims
    ]
    data = {
        "schema": "p2p.results/v2", "run_id": RUN, "attempt": manifest.attempt,
        "scale": manifest.scale.model_dump(), "claims": claims, "wall_clock_s": 700.0,
        "gpu": "cpu", "exit_reason": "completed",
    }  # fmt: skip
    return json.dumps({**data, **changes}).encode()


class Shards(ScriptedBackend):
    """Each job leaves the results of its own manifest's seeds, unless `silent` names it."""

    def __init__(
        self, storage: FakeRunStorage, scripts: dict[int, list[JobState]] | None = None
    ) -> None:
        super().__init__(scripts or {k: OK for k in (1, 2, 3)})
        self.storage = storage
        self.silent: set[int] = set()
        self.refused: set[int] = set()

    async def submit(self, spec: JobSpec) -> JobHandle:
        k = int(spec.name.rsplit("-", 1)[1])
        if k in self.refused:
            self.no_capacity = {"sandbox": 1}
        handle = await super().submit(spec)
        manifest = _manifest_of(spec)
        if k not in self.silent:
            leaf = manifest.paths.results.removeprefix("/mnt/run/")
            self.storage.objects[(RUN, f"{leaf}/results.json")] = _results(manifest, manifest.seeds)
        return handle


async def _parallel(
    store: Store, tmp_path: Path, n: int = 3
) -> tuple[RunContext, LocalArtifactStore, FakeRunStorage]:
    ctx, artifacts, storage = await _setup(store, tmp_path)
    return _limit(ctx, n), artifacts, storage


def _limit(ctx: RunContext, n: int) -> RunContext:
    per_run = ctx.limits.per_run.model_copy(update={"cpu_parallel": n})
    limits = ctx.limits.model_copy(update={"per_run": per_run})
    return RunContext(**{**ctx.__dict__, "limits": limits})


def _exec(
    artifacts: LocalArtifactStore, storage: FakeRunStorage, start: float = 0.0
) -> ExecutingStep:
    return _step(artifacts, storage, TaskClock(start), sandbox=True)  # type: ignore[arg-type]


async def test_each_sandbox_gets_a_slice_of_the_seeds(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage)
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.next is StepName.ANALYZING and result.output_ref is not None
    specs = sorted(backend.specs, key=lambda s: s.name)
    assert [s.name for s in specs] == [f"p2p-exec-{SLUG}-1-{k}" for k in (1, 2, 3)]
    manifests = [_manifest_of(s) for s in specs]
    assert [m.seeds for m in manifests] == [[0], [1], [2]]
    assert {(m.attempt, m.budget_seconds, m.seed_seconds) for m in manifests} == {(1, 2700, 2600)}
    assert not any(s.preemptible for s in specs)
    # the attempt's record: every seed, no job received it; what each job received next to it
    whole = ExecManifest.model_validate(artifacts.get_json(f"runs/{RUN}/exec_manifest_1.json"))
    assert whole.seeds == [0, 1, 2] and whole.seed_seconds == 2600
    kept = artifacts.get_json(SHARDS_KEY)["shards"]
    assert [ExecManifest.model_validate(m) for m in kept] == manifests
    stored = artifacts.get_json(result.output_ref)
    assert [s["results_key"] for s in stored["shards"]] == [
        f"results/1/shard-{k}/results.json" for k in (1, 2, 3)
    ]
    assert stored["job_state"] == "SUCCEEDED" and stored["hardware"]["platform"] == "sandbox"


async def test_every_instance_pays_its_own_minutes(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage, {k: [JobState.RUNNING] * 20 + OK for k in (1, 2, 3)})
    await _exec(artifacts, storage).run(_with(ctx, backend))
    minutes = 21 * 30 / 60  # 21 polls of 30 s before the last one, for each job
    spent = await ctx.budget.run_spend(RUN, SpendKind.CPU_INSTANCE_MINUTES)
    assert spent == pytest.approx(3 * minutes)
    assert await ctx.budget.run_spend(RUN, SpendKind.GPU_MINUTES) == 0
    rows = await store.list_jobs(RUN)
    assert len(rows) == 3 and all(r.status == "SUCCEEDED" and r.cost_usd for r in rows)
    usd = await ctx.budget.run_spend(RUN, SpendKind.CLOUD_USD)
    assert usd == pytest.approx(sum(r.cost_usd or 0 for r in rows), abs=1e-5)


async def test_one_sandbox_is_the_job_as_before(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path, n=1)
    backend = ScriptedBackend({1: OK})
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    [spec] = backend.specs
    assert spec.name == f"p2p-exec-{SLUG}-1" and _manifest_of(spec).seeds == [0, 1, 2]
    assert result.output_ref is not None and "shards" not in artifacts.get_json(result.output_ref)
    with pytest.raises(FileNotFoundError):
        artifacts.get_json(SHARDS_KEY)
    assert await ctx.budget.run_spend(RUN, SpendKind.CPU_INSTANCE_MINUTES) > 0


async def test_a_gpu_attempt_never_splits(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = ScriptedBackend({1: [JobState.SUCCEEDED]})
    await _step(artifacts, storage, TaskClock()).run(_with(ctx, backend))  # type: ignore[arg-type]
    assert [s.name for s in backend.specs] == [f"p2p-exec-{SLUG}-1"]


async def test_a_resumed_step_reattaches_every_job(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage)
    await _exec(artifacts, storage).run(_with(ctx, backend))
    first = artifacts.get_json(SHARDS_KEY)
    # the setting changed meanwhile: the attempt keeps the split it was submitted with
    await _exec(artifacts, storage, start=600).run(_with(_limit(ctx, 1), backend))
    assert backend.created == 3
    assert artifacts.get_json(SHARDS_KEY) == first


async def test_a_deploy_between_two_submissions_names_each_job_s_own_runner(
    store: Store, tmp_path: Path
) -> None:
    """The control plane stopped after creating job 1 and came back with another runner: job 1
    keeps the image it got, the others name (and run) the new one."""
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    await _exec(artifacts, storage).run(_with(ctx, Shards(storage)))
    kept = artifacts.get_json(SHARDS_KEY)
    old = "sha256:" + "1" * 64
    for part in kept["shards"]:
        part["image_digest"] = old
    artifacts.put_json(SHARDS_KEY, kept)
    backend = Shards(storage)

    async def only_the_first(name: str) -> bool:
        return name.endswith("-1-1")

    backend.knows = only_the_first  # type: ignore[attr-defined]
    # the first pass only built the records: its minutes are not what this test is about
    per_run = ctx.limits.per_run.model_copy(update={"cpu_instance_minutes": 200})
    limits = ctx.limits.model_copy(update={"per_run": per_run})
    budget = Budget(store, limits, env="test")
    forget = RunContext(
        **{**ctx.__dict__, "limits": limits, "budget": budget, "store": _NoJobs(store)}
    )
    await _exec(artifacts, storage, start=600).run(_with(forget, backend))
    new = "sha256:" + "c" * 64
    assert [m["image_digest"] for m in artifacts.get_json(SHARDS_KEY)["shards"]] == [old, new, new]


async def test_a_split_left_by_a_crash_before_the_manifest_is_not_used(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    await _exec(artifacts, storage).run(_with(ctx, Shards(storage)))
    (tmp_path / f"runs/{RUN}/exec_manifest_1.json").unlink()
    backend = ScriptedBackend({1: OK})
    await _exec(artifacts, storage).run(_with(_limit(ctx, 1), backend))
    assert [s.name for s in backend.specs] == [f"p2p-exec-{SLUG}-1"]


async def test_a_job_with_no_room_leaves_its_seeds_out(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage)
    backend.refused = {2}
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.output_ref is not None
    shards = artifacts.get_json(result.output_ref)["shards"]
    assert [(s["results_key"] is None, s["exit_reason"]) for s in shards] == [
        (False, None), (True, "capacity"), (False, None),
    ]  # fmt: skip


async def test_no_room_for_any_job_is_no_capacity(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage)
    backend.refused = {1, 2, 3}
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.output_ref is not None
    stored = artifacts.get_json(result.output_ref)
    assert (stored["hardware"], stored["job_state"]) == (None, None)
    assert {s["exit_reason"] for s in stored["shards"]} == {"capacity"}


async def test_a_job_that_died_leaves_its_seeds_out(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage, {1: OK, 2: [JobState.FAILED], 3: OK})
    backend.silent = {2}
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.output_ref is not None
    stored = artifacts.get_json(result.output_ref)
    assert stored["shards"][1]["exit_reason"] == "experiment_error"
    assert stored["shards"][1]["results_key"] is None and stored["job_state"] == "FAILED"


async def test_a_job_killed_for_its_memory_says_so_and_the_others_count(
    store: Store, tmp_path: Path
) -> None:
    class Killed(Shards):
        async def failure_reason(self, handle: JobHandle) -> str | None:
            return "out_of_memory"  # A-81

    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Killed(storage, {1: OK, 2: [JobState.FAILED], 3: OK})
    backend.silent = {2}
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.output_ref is not None
    shards = artifacts.get_json(result.output_ref)["shards"]
    assert [s["exit_reason"] for s in shards] == [None, "experiment_error", None]
    codes = [getattr(e.payload, "code", None) for e in await store.events_after(ctx.run_id, 0)]
    assert codes.count("OUT_OF_MEMORY") == 1


async def test_stale_files_never_stand_for_a_job_s_results(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    storage.objects[(RUN, "results/1/shard-2/results.json")] = b"planted by a smoke job"
    backend = Shards(storage, {1: OK, 2: [JobState.FAILED], 3: OK})
    backend.silent = {2}
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.output_ref is not None
    assert artifacts.get_json(result.output_ref)["shards"][1]["results_key"] is None


async def test_a_cancelled_run_stops_every_job(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage, {k: [JobState.RUNNING] for k in (1, 2, 3)})
    await store.set_run_status(RUN, RunStatus.CANCELLED)
    result = await _exec(artifacts, storage).run(_with(ctx, backend))
    assert result.next is RunStatus.CANCELLED
    assert sorted(set(backend.cancelled)) == [f"p2p-exec-{SLUG}-1-{k}" for k in (1, 2, 3)]


async def test_a_stuck_job_times_the_run_out(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage, {1: OK, 2: [JobState.RUNNING], 3: OK})
    with pytest.raises(P2PError) as err:
        await _exec(artifacts, storage).run(_with(ctx, backend))
    assert err.value.code is ErrorCode.TIMEOUT
    assert backend.cancelled == [f"p2p-exec-{SLUG}-1-2"]


async def test_an_error_on_one_job_stops_the_others(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)

    class Breaks(Shards):
        async def status(self, handle: JobHandle) -> JobState:
            if handle.name.endswith("-1-2") and handle.name not in self.cancelled:
                raise RuntimeError("status broke")
            return await super().status(handle)

    backend = Breaks(storage, {k: [JobState.RUNNING] for k in (1, 2, 3)})
    backend.final_state = JobState.RUNNING  # as the listing sees them
    with pytest.raises(RuntimeError, match="status broke"):
        await _exec(artifacts, storage).run(_with(ctx, backend))
    assert set(backend.jobs) == set(backend.cancelled)  # whatever was created is stopped


async def test_log_lines_say_which_job_wrote_them(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    storage.objects[(RUN, "results/1/shard-1/live.log")] = b"planted\n"  # cleared first
    backend = Shards(storage)

    def write(name: str, n: int) -> None:
        k = name.rsplit("-", 1)[1]
        storage.objects[(RUN, f"results/1/shard-{k}/live.log")] = f"epoch of job {k}\n".encode()

    backend.on_status = write
    await _exec(artifacts, storage).run(_with(ctx, backend))
    lines = [x for p in await _events(store) if isinstance(p, JobLogPayload) for x in p.lines]
    assert sorted(lines) == [f"[job {k} of 3] epoch of job {k}" for k in (1, 2, 3)]


async def _analyze(
    store: Store, ctx: RunContext, artifacts: LocalArtifactStore, storage: FakeRunStorage,
    backend: Shards,
) -> dict[str, Any]:  # fmt: skip
    executed = await _exec(artifacts, storage).run(_with(ctx, backend))
    await store.transition(
        RUN, StepName.EXECUTING, 1, "SUCCEEDED", output_ref=executed.output_ref,
        next_step=(StepName.ANALYZING, 1),
    )  # fmt: skip
    actx = RunContext(**{**ctx.__dict__, "step": StepName.ANALYZING})
    analyzed = await AnalyzingStep(artifacts, storage).run(actx)
    assert analyzed.next is StepName.VERDICT and analyzed.output_ref is not None
    stored: dict[str, Any] = artifacts.get_json(analyzed.output_ref)
    return stored


async def test_the_results_are_joined_by_seed(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    stored = await _analyze(store, ctx, artifacts, storage, Shards(storage))
    claim = stored["analysis"]["claims"]["c1"]
    assert claim["used_seeds"] == [0, 1, 2]
    assert claim["measurements"]["per_seed"] == [0.9, 0.91, 0.92]
    assert stored["manifest"]["seeds"] == [0, 1, 2]
    merged = artifacts.get_json(f"runs/{RUN}/merged_results_1.json")
    assert [e["seed"] for e in merged["claims"][0]["per_seed"]] == [0, 1, 2]


async def test_a_dead_job_s_seeds_are_missing_from_the_join(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage, {1: OK, 2: [JobState.FAILED], 3: OK})
    backend.silent = {2}
    stored = await _analyze(store, ctx, artifacts, storage, backend)
    assert stored["analysis"]["claims"]["c1"]["used_seeds"] == [0, 2]
    assert stored["analysis"]["exit_reason"] == "experiment_error"


async def test_no_job_with_room_is_analyzed_as_no_capacity(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage)
    backend.refused = {1, 2, 3}
    stored = await _analyze(store, ctx, artifacts, storage, backend)
    assert stored["analysis"]["exit_reason"] == "capacity"
    with pytest.raises(FileNotFoundError):
        artifacts.get_json(f"runs/{RUN}/merged_results_1.json")


async def test_a_job_that_says_it_succeeded_without_results_is_a_contract_error(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage)
    backend.silent = {3}
    with pytest.raises(P2PError) as err:
        await _analyze(store, ctx, artifacts, storage, backend)
    assert err.value.code is ErrorCode.CONTRACT_ERROR and "job 3" in str(err.value)


class Together(Shards):
    """Every job's status breaks at once; the first cancel ends while the others still wait."""

    def __init__(self, storage: FakeRunStorage) -> None:
        super().__init__(storage)
        self.cancelling: set[str] = set()
        self.all_cancelling = asyncio.Event()

    async def status(self, handle: JobHandle) -> JobState:
        if handle.name in self.cancelled:
            return JobState.CANCELLED
        await asyncio.sleep(0)
        raise RuntimeError("status broke")

    async def cancel(self, handle: JobHandle) -> None:
        self.cancelling.add(handle.name)
        if len(self.cancelling) == 3:
            self.all_cancelling.set()
        await self.all_cancelling.wait()
        await asyncio.sleep(0 if handle.name.endswith("-1-1") else 0.1)
        await super().cancel(handle)


async def _held(ctx: RunContext) -> int:
    """Reservations still in flight once the shielded settles had time to end."""
    await asyncio.sleep(0.3)
    return len(ctx.budget._inflight)


async def test_jobs_that_fail_together_release_every_reservation(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Together(storage)
    backend.final_state = JobState.RUNNING
    with pytest.raises(RuntimeError, match="status broke"):
        await _exec(artifacts, storage).run(_with(ctx, backend))
    assert await _held(ctx) == 0
    assert set(backend.jobs) == set(backend.cancelled)


async def test_a_job_the_budget_refuses_stops_the_ones_that_started(
    store: Store, tmp_path: Path
) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    per_run = ctx.limits.per_run.model_copy(update={"cpu_instance_minutes": 100})
    limits = ctx.limits.model_copy(update={"per_run": per_run})
    budget = Budget(store, limits, env="test")  # room for two jobs of 50 minutes
    ctx = RunContext(**{**ctx.__dict__, "limits": limits, "budget": budget})
    backend = Shards(storage, {k: [JobState.RUNNING] for k in (1, 2, 3)})
    backend.final_state = JobState.RUNNING
    with pytest.raises(BudgetExceeded):
        await _exec(artifacts, storage).run(_with(ctx, backend))
    assert len(backend.jobs) <= 2 and set(backend.jobs) == set(backend.cancelled)
    assert await _held(ctx) == 0


async def test_the_run_ends_with_the_error_that_came_first(store: Store, tmp_path: Path) -> None:
    """Job 1's bookkeeping also fails, while job 3's error stops it: job 3's is the cause."""
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    step = _exec(artifacts, storage)

    async def scripted(*args: Any, shard: int, **kwargs: Any) -> Any:
        if shard == 3:
            raise BudgetExceeded("cloud_usd_per_day")
        try:
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("the ledger write failed")

    step._place = scripted  # type: ignore[method-assign,assignment]
    with pytest.raises(BudgetExceeded):
        await step.run(_with(ctx, Shards(storage)))


async def test_a_gpu_attempt_clears_a_split_left_by_a_crash(store: Store, tmp_path: Path) -> None:
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    await _exec(artifacts, storage).run(_with(ctx, Shards(storage)))
    (tmp_path / f"runs/{RUN}/exec_manifest_1.json").unlink()
    for _ in range(2):  # and the resumed step does not mistake it for a split attempt
        backend = ScriptedBackend({1: OK})
        step = _step(artifacts, storage, TaskClock(600))  # type: ignore[arg-type]
        await step.run(_with(ctx, backend))
    assert artifacts.get_json(SHARDS_KEY)["shards"] == []


async def test_a_shutdown_leaves_every_job_running(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when a job's bookkeeping fails on the way out: the resumed step finds the jobs."""
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    backend = Shards(storage, {k: [JobState.RUNNING] for k in (1, 2, 3)})
    backend.final_state = JobState.RUNNING
    watching = asyncio.Event()

    def seen(name: str, n: int) -> None:
        if len(backend.jobs) == 3:
            watching.set()

    backend.on_status = seen

    async def forever(seconds: float) -> None:
        await asyncio.Event().wait()

    step = _step(artifacts, storage, TaskClock(), sandbox=True)  # type: ignore[arg-type]
    step._sleep = forever
    task = asyncio.create_task(step.run(_with(ctx, backend)))
    await asyncio.wait_for(watching.wait(), 10)

    async def disk_full(*args: Any) -> None:
        raise RuntimeError("the ledger write failed")

    monkeypatch.setattr(store, "add_ledger_entry", disk_full)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert backend.cancelled == [] and len(backend.jobs) == 3


async def test_a_split_attempt_never_moves_to_a_gpu(store: Store, tmp_path: Path) -> None:
    """The exec backend changed under a run that already split its seeds."""
    ctx, artifacts, storage = await _parallel(store, tmp_path)
    await _exec(artifacts, storage).run(_with(ctx, Shards(storage)))
    backend = ScriptedBackend({1: OK})
    with pytest.raises(P2PError, match="exec backend changed"):
        await _step(artifacts, storage, TaskClock()).run(_with(ctx, backend))  # type: ignore[arg-type]
    assert backend.specs == []

import asyncio
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.domain.events import CostUpdatePayload
from app.orchestrator.budget import (
    Budget,
    BudgetExceeded,
    BudgetLimits,
    KillSwitchActive,
    SpendKind,
    load_budget_limits,
)
from app.storage.store import Store

ROOT = Path(__file__).resolve().parents[2]
RUN = "r_01jb7z00000000000000000000"
RUN2 = "r_01jb7z00000000000000000001"
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=UTC)


def _limits() -> BudgetLimits:
    return load_budget_limits(ROOT / "config" / "budgets.yaml")


def _budget(store: Store, env: str = "test", now: datetime = NOW) -> Budget:
    return Budget(store, _limits(), env=env, now=lambda: now)  # type: ignore[arg-type]


async def _runs(store: Store) -> None:
    for run_id in (RUN, RUN2):
        await store.create_run(run_id, "2106.09685", created_by=None, claim_hint=None, budget={})


def test_limits_load_from_the_config_file() -> None:
    limits = _limits()
    assert limits.per_run.inference_usd == 1.00
    assert limits.global_.cloud_usd_per_day == 15.00
    assert limits.per_run.tavily_credits == 20


def test_the_seed_policy_loads_with_the_per_run_limits() -> None:
    """Up to 10 seeds, the ones after the minimum while the experiment has time (A-46, A-105)."""
    per_run = _limits().per_run
    assert (per_run.max_seeds, per_run.seed_target_s) == (10, 2700)


@pytest.mark.parametrize(
    "change", [{"max_seeds": 2}, {"max_seeds": 21}, {"seed_target_s": 59}, {"seed_target_s": 3601}]
)
def test_a_seed_policy_out_of_range_is_refused(change: dict[str, int]) -> None:
    raw = _limits().model_dump(by_alias=True)
    raw["per_run"].update(change)
    with pytest.raises(ValueError):
        BudgetLimits.model_validate(raw)


def test_the_gpu_policy_loads_with_the_per_run_limits() -> None:
    """GPU when needed (A-47): fifty minutes on CPU (A-105), ten to get a GPU, and a CPU plan over
    half its time goes to the GPU."""
    per_run = _limits().per_run
    assert per_run.cpu_minutes == 50
    assert (per_run.gpu_wait_s, per_run.gpu_when_cpu_estimate_over) == (600, 0.5)


@pytest.mark.parametrize(
    "change",
    [
        {"cpu_minutes": 0},
        {"cpu_minutes": 54},  # a Sandbox runs 60 min
        {"gpu_wait_s": 59},
        {"gpu_wait_s": 1201},  # the queue allowance
        {"gpu_when_cpu_estimate_over": 0},
        {"gpu_when_cpu_estimate_over": 1.5},
    ],
)
def test_a_gpu_policy_out_of_range_is_refused(change: dict[str, float]) -> None:
    raw = _limits().model_dump(by_alias=True)
    raw["per_run"].update(change)
    with pytest.raises(ValidationError) as refused:
        BudgetLimits.model_validate(raw)
    assert [e["type"] for e in refused.value.errors()] != ["extra_forbidden"]  # a known key


def test_parallel_seeds_ship_off_with_a_cap_on_instance_minutes() -> None:
    """A-67: three Sandboxes at once count three times; off until the invoice is checked."""
    per_run = _limits().per_run
    assert (per_run.cpu_parallel, per_run.cpu_instance_minutes) == (1, 150)
    assert per_run.model_copy(update={"cpu_parallel": 3}).cpu_total_minutes == 150


@pytest.mark.parametrize(
    "change",
    [
        {"cpu_parallel": 0},
        {"cpu_parallel": 6},
        {"cpu_parallel": 4},  # 4 x 50 minutes are over the 150 instance minutes
        {"cpu_instance_minutes": 49},  # not even one job
    ],
)
def test_parallel_seeds_must_fit_their_instance_minutes(change: dict[str, int]) -> None:
    raw = _limits().model_dump(by_alias=True)
    raw["per_run"].update(change)
    with pytest.raises(ValidationError) as refused:
        BudgetLimits.model_validate(raw)
    assert [e["type"] for e in refused.value.errors()] != ["extra_forbidden"]


async def test_cpu_instance_minutes_have_their_own_run_cap(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    for _ in range(3):
        await budget.check_and_reserve(RUN, SpendKind.CPU_INSTANCE_MINUTES, 50)
    with pytest.raises(BudgetExceeded) as err:
        await budget.check_and_reserve(RUN, SpendKind.CPU_INSTANCE_MINUTES, 1)
    assert err.value.limit_name == "cpu_instance_minutes"
    await budget.check_and_reserve(RUN, SpendKind.GPU_MINUTES, 1)  # GPU minutes are separate


async def test_the_kill_switch_stops_cpu_instances_too(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    await budget.set_kill_switch(True)
    with pytest.raises(KillSwitchActive):
        await budget.check_and_reserve(RUN, SpendKind.CPU_INSTANCE_MINUTES, 1)


async def test_reservation_over_the_run_inference_cap_raises(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    with pytest.raises(BudgetExceeded) as err:
        await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 1.01)
    assert err.value.limit_name == "inference_usd"


async def test_in_flight_reservations_count_against_the_cap(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.6)
    with pytest.raises(BudgetExceeded):
        await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.6)


async def test_commit_below_the_reserve_frees_the_difference(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    reservation = await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.9)
    await budget.commit(reservation, 0.1)
    await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.85)  # 0.1 + 0.85 <= 1.0
    assert await budget.run_spend(RUN, SpendKind.INFERENCE_USD) == pytest.approx(0.1)
    with pytest.raises(BudgetExceeded):
        await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.1)


async def test_committed_spend_survives_a_restart(store: Store) -> None:
    await _runs(store)
    first_process = _budget(store)
    spent = _limits().per_run.gpu_minutes - 5
    reservation = await first_process.check_and_reserve(RUN, SpendKind.GPU_MINUTES, spent)
    await first_process.commit(reservation, spent)
    with pytest.raises(BudgetExceeded) as err:
        await _budget(store).check_and_reserve(RUN, SpendKind.GPU_MINUTES, 6)  # new process
    assert err.value.limit_name == "gpu_minutes"


async def test_per_run_caps_are_per_run(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    await budget.commit(
        await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, 1_500_000), 1_500_000
    )
    await budget.check_and_reserve(RUN2, SpendKind.TOKENS_IN, 1_000_000)
    with pytest.raises(BudgetExceeded) as err:
        await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, 1)
    assert err.value.limit_name == "tokens_in"


async def test_daily_cloud_cap_flips_the_kill_switch(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    reservation = await budget.check_and_reserve(RUN, SpendKind.CLOUD_USD, 14.0)
    await budget.commit(reservation, 15.0)  # actual above the reserve still counts
    assert await budget.kill_switch_active()
    with pytest.raises(KillSwitchActive):
        await budget.check_and_reserve(RUN2, SpendKind.GPU_MINUTES, 1)
    with pytest.raises(KillSwitchActive):
        await budget.check_and_reserve(RUN2, SpendKind.CLOUD_USD, 0.01)
    # Model calls for runs already in flight still pass.
    await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.1)
    # The switch is per UTC day and persisted.
    assert await _budget(store).kill_switch_active()
    tomorrow = _budget(store, now=datetime(2026, 10, 21, 0, 1, tzinfo=UTC))
    assert not await tomorrow.kill_switch_active()


async def test_reservation_over_the_daily_cloud_cap_raises(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    with pytest.raises(BudgetExceeded) as err:
        await budget.check_and_reserve(None, SpendKind.CLOUD_USD, 15.5)
    assert err.value.limit_name == "cloud_usd_per_day"


async def test_manual_kill_switch(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    await budget.set_kill_switch(True)
    with pytest.raises(KillSwitchActive):
        await budget.check_and_reserve(RUN, SpendKind.GPU_MINUTES, 1)
    await budget.set_kill_switch(False)
    await budget.check_and_reserve(RUN, SpendKind.GPU_MINUTES, 1)


async def test_dev_inference_cap_applies_only_in_dev(store: Store) -> None:
    await _runs(store)
    for env in ("test", "prod"):
        await _budget(store, env=env).check_and_reserve(None, SpendKind.INFERENCE_USD, 2.5)
    with pytest.raises(BudgetExceeded) as err:
        await _budget(store, env="dev").check_and_reserve(None, SpendKind.INFERENCE_USD, 2.5)
    assert err.value.limit_name == "dev_inference_usd_per_day"


async def test_daily_inference_cap_sums_all_runs(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    for run_id in (RUN, RUN2):
        for _ in range(3):
            await budget.commit(
                await budget.check_and_reserve(run_id, SpendKind.INFERENCE_USD, 0.3), 0.3
            )
    assert await budget.day_spend(SpendKind.INFERENCE_USD) == pytest.approx(1.8)
    await budget.commit(await budget.check_and_reserve(None, SpendKind.INFERENCE_USD, 4.0), 4.0)
    with pytest.raises(BudgetExceeded) as err:
        await budget.check_and_reserve(None, SpendKind.INFERENCE_USD, 0.3)
    assert err.value.limit_name == "inference_usd_per_day"


async def test_tavily_credits_are_capped_per_run(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    with pytest.raises(BudgetExceeded) as err:
        await budget.check_and_reserve(RUN, SpendKind.TAVILY_CREDITS, 21)
    assert err.value.limit_name == "tavily_credits"


async def test_concurrent_reservations_never_overshoot(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)

    async def take() -> bool:
        try:
            await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.3)
        except BudgetExceeded:
            return False
        return True

    granted = await asyncio.gather(*(take() for _ in range(10)))
    assert sum(granted) == 3  # 3 x 0.3 <= 1.0 < 4 x 0.3


async def test_negative_amounts_are_rejected(store: Store) -> None:
    budget = _budget(store)
    with pytest.raises(ValueError):
        await budget.check_and_reserve(None, SpendKind.INFERENCE_USD, -1)


async def test_commit_is_single_use(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    reservation = await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.2)
    await budget.commit(reservation, 0.2)
    with pytest.raises(ValueError):
        await budget.commit(reservation, 0.2)


async def test_spend_is_attributed_to_the_utc_day(store: Store) -> None:
    await _runs(store)
    late_evening_utc_minus_2 = datetime(2026, 10, 20, 23, 30, tzinfo=timezone(timedelta(hours=-2)))
    budget = _budget(store, now=late_evening_utc_minus_2)
    reservation = await budget.check_and_reserve(RUN, SpendKind.CLOUD_USD, 1.0)
    assert reservation.day == date(2026, 10, 21)


async def test_enforce_daily_cloud_cap_trips_the_kill_switch(store: Store) -> None:
    """Spend written outside a reservation (the reaper settling a job) still trips the switch."""
    await _runs(store)
    budget = _budget(store)
    await store.add_ledger_entry(RUN, NOW.date(), SpendKind.CLOUD_USD.value, 14.0)
    await budget.enforce_daily_cloud_cap(NOW.date())
    assert not await budget.kill_switch_active()
    await store.add_ledger_entry(RUN, NOW.date(), SpendKind.CLOUD_USD.value, 2.0)
    await budget.enforce_daily_cloud_cap(NOW.date())
    assert await budget.kill_switch_active()


# --- cost.update (docs/specs/api-and-events.md) -------------------------------------------


async def _cost_updates(store: Store, run_id: str = RUN) -> list[CostUpdatePayload]:
    return [
        e.payload
        for e in await store.events_after(run_id, 0)
        if isinstance(e.payload, CostUpdatePayload)
    ]


async def test_committed_spend_emits_the_run_cost(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    await budget.commit(await budget.check_and_reserve(RUN, SpendKind.INFERENCE_USD, 0.2), 0.05)
    await budget.commit(await budget.check_and_reserve(RUN, SpendKind.CLOUD_USD, 1.0), 0.4)
    updates = await _cost_updates(store)
    assert [(u.inference_usd, u.cloud_usd) for u in updates] == [
        (pytest.approx(0.05), 0.0),
        (pytest.approx(0.05), pytest.approx(0.4)),
    ]
    assert updates[-1].total_usd == pytest.approx(0.45)
    assert await _cost_updates(store, RUN2) == []  # per run


async def test_only_money_spent_by_a_run_emits_a_cost_update(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    await budget.commit(await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, 100), 100)
    await budget.commit(await budget.check_and_reserve(RUN, SpendKind.GPU_MINUTES, 5), 5)
    await budget.commit(await budget.check_and_reserve(RUN, SpendKind.CLOUD_USD, 1.0), 0)
    await budget.commit(await budget.check_and_reserve(None, SpendKind.INFERENCE_USD, 0.1), 0.1)
    assert await _cost_updates(store) == []


async def test_publish_run_cost_reports_ledger_entries_written_outside_a_reservation(
    store: Store,
) -> None:
    await _runs(store)
    await store.add_ledger_entry(RUN, NOW.date(), SpendKind.CLOUD_USD.value, 0.25)
    await _budget(store).publish_run_cost(RUN)
    (update,) = await _cost_updates(store)
    assert (update.inference_usd, update.cloud_usd, update.total_usd) == (0.0, 0.25, 0.25)


async def test_a_failing_cost_update_never_fails_the_commit(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _runs(store)
    budget = _budget(store)

    async def broken(*args: object, **kwargs: object) -> int:
        raise RuntimeError("events table unavailable")

    monkeypatch.setattr(store, "append_event", broken)
    await budget.commit(await budget.check_and_reserve(RUN, SpendKind.CLOUD_USD, 1.0), 0.4)
    assert await budget.run_spend(RUN, SpendKind.CLOUD_USD) == pytest.approx(0.4)


async def test_settle_books_each_actual_once_and_releases_the_rest(store: Store) -> None:
    """A retried model call holds one reservation per attempt and kind: the actual is booked
    once per kind, the other reservations are released at 0."""
    await _runs(store)
    budget = _budget(store)
    held = [
        await budget.check_and_reserve(RUN, kind, 100.0)
        for _ in range(2)
        for kind in (SpendKind.TOKENS_IN, SpendKind.TOKENS_OUT)
    ]
    await budget.settle(held, {SpendKind.TOKENS_IN: 30.0, SpendKind.TOKENS_OUT: 7.0})
    assert await budget.run_spend(RUN, SpendKind.TOKENS_IN) == 30.0
    assert await budget.run_spend(RUN, SpendKind.TOKENS_OUT) == 7.0
    assert budget._inflight == {}


async def test_settle_without_actuals_books_each_reservation_in_full(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    held = [await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, n) for n in (10.0, 5.0)]
    await budget.settle(held)
    assert await budget.run_spend(RUN, SpendKind.TOKENS_IN) == 15.0


async def test_settle_goes_on_past_a_failed_write_and_raises_it(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _runs(store)
    budget = _budget(store)
    held = [
        await budget.check_and_reserve(RUN, kind, 100.0)
        for _ in range(2)
        for kind in (SpendKind.TOKENS_IN, SpendKind.TOKENS_OUT)
    ]
    real, failed = store.add_ledger_entry, []

    async def first_fails(*args: object, **kwargs: object) -> None:
        if not failed:
            failed.append(args)
            raise OSError("disk full")
        await real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "add_ledger_entry", first_fails)
    with pytest.raises(OSError, match="disk full"):
        await budget.settle(held, {SpendKind.TOKENS_IN: 30.0, SpendKind.TOKENS_OUT: 7.0})
    # the unwritten 30 stay held in memory (counted once, never booked twice); the rest is out
    assert await budget.run_spend(RUN, SpendKind.TOKENS_IN) == 0.0
    assert budget._inflight_total(SpendKind.TOKENS_IN, RUN, None) == 30.0
    assert await budget.run_spend(RUN, SpendKind.TOKENS_OUT) == 7.0
    assert budget._inflight_total(SpendKind.TOKENS_OUT, RUN, None) == 0.0


async def test_a_failed_ledger_write_still_counts_against_the_caps(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed: spend that could not be written is held, never forgotten by the caps."""
    await _runs(store)
    budget = _budget(store)
    cap = _limits().per_run.tokens_in
    reservation = await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, 100.0)

    async def fails(*args: object, **kwargs: object) -> None:
        raise OSError("database is locked")

    monkeypatch.setattr(store, "add_ledger_entry", fails)
    with pytest.raises(OSError, match="locked"):
        await budget.commit(reservation, 40.0)
    with pytest.raises(BudgetExceeded):
        await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, cap - 40.0 + 1.0)
    await budget.check_and_reserve(RUN, SpendKind.TOKENS_IN, cap - 40.0)


async def test_settle_refuses_actuals_missing_a_held_kind(store: Store) -> None:
    await _runs(store)
    budget = _budget(store)
    held = [await budget.check_and_reserve(RUN, SpendKind.TOKENS_OUT, 10.0)]
    with pytest.raises(ValueError, match="tokens_out"):
        await budget.settle(held, {SpendKind.TOKENS_IN: 1.0})
    assert len(budget._inflight) == 1  # untouched: the caller still settles it

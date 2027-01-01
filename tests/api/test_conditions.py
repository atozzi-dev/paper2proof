"""The conditions a verdict was reached under, exposed from what the run stores (invariant 10):
the plan, the exec manifest, the analysis of the results and how the GPU job ran."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.api.main import AppState
from app.domain.models import ClaimType, Measurements, Plan, PlanMode, Scale, StepName
from app.storage.artifacts import LocalArtifactStore
from app.storage.store import Store
from app.verdict.results import Analysis, ClaimAnalysis
from tests.api.conftest import login

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tests" / "fixtures" / "contracts" / "manifest_valid.json"


async def _run(client: httpx.AsyncClient) -> str:
    await login(client)
    response = await client.post("/api/runs", json={"arxiv_id": "2106.09685", "claim_hint": None})
    run_id: str = response.json()["run_id"]
    return run_id


def _plan() -> dict[str, Any]:
    plan = Plan(
        mode=PlanMode.FROM_SCRATCH, claim_ids=["c1"], claim_types={"c1": ClaimType.RELATIVE},
        scale=Scale.REDUCED, seeds=[0, 1, 2], gpu_minutes_est=10,
        notes=["Smaller model than the paper."],
    )  # fmt: skip
    return {"plan": plan.model_dump(mode="json"), "est_cost_usd": 0.1}


def _manifest(run_id: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data["run_id"] = run_id
    return data


async def _store_run(
    store: Store,
    artifacts: LocalArtifactStore,
    run_id: str,
    *,
    hardware: dict[str, Any] | None,
    analysis: Any = None,
    gpu: str = "NVIDIA L40S",
    setup: list[dict[str, Any]] | None = None,
) -> None:
    prefix = f"runs/{run_id}"
    artifacts.put_json(f"{prefix}/plan.json", _plan())
    execution: dict[str, Any] = {
        "manifest": _manifest(run_id),
        "results_key": "results/1/results.json",
        "exit_reason": None,
        "job_state": "SUCCEEDED",
    }
    if hardware is not None:
        execution["hardware"] = hardware
    artifacts.put_json(f"{prefix}/execution_1.json", execution)
    if analysis is None:
        analysis = {
            "analysis": Analysis(
                exit_reason="completed",
                claims={
                    "c1": ClaimAnalysis(
                        measurements=Measurements(
                            scale=Scale.REDUCED, per_seed=[0.9, 0.91], baseline_per_seed=[0.8, 0.81]
                        ),
                        used_seeds=[0, 1],
                    ),
                    "c2": ClaimAnalysis(  # seed 1 gave c1 a value but not c2
                        measurements=Measurements(scale=Scale.REDUCED, per_seed=[0.9]),
                        used_seeds=[0],
                    ),
                },
                wall_clock_s=1200.0,
                gpu=gpu,
            ).model_dump(mode="json"),
            "manifest": _manifest(run_id),
            "log_summary": None,
        }
    artifacts.put_json(f"{prefix}/analysis_1.json", analysis)
    steps = [
        (StepName.PLANNING, f"{prefix}/plan.json"),
        (StepName.EXECUTING, f"{prefix}/execution_1.json"),
    ]
    if setup is not None:  # what `finish` recorded for the plan's setup
        artifacts.put_json(f"{prefix}/smoke_result.json", {"setup": setup})
        steps.insert(1, (StepName.SMOKE_TESTING, f"{prefix}/smoke_result.json"))
    steps += [
        (StepName.ANALYZING, f"{prefix}/analysis_1.json"),
    ]
    await store.begin_run(run_id, steps[0][0], 1)
    following_steps = [s for s, _ in steps[1:]] + [StepName.VERDICT]
    for (step, ref), following in zip(steps, following_steps, strict=True):
        await store.transition(
            run_id, step, 1, "SUCCEEDED", output_ref=ref, next_step=(following, 1)
        )


RECORD = {
    "id": "s1",
    "name": "epochs",
    "kind": "NUMBER",
    "paper": "200",
    "planned": "200",
    "used": "20",
    "where": "workspace/train.py",
    "matches_paper": False,
}
GPU = {"platform": "gpu-l40s-a", "preset": "1gpu-8vcpu-32gb", "preemptible": True}


@pytest.fixture
def artifacts(state: AppState, tmp_path: Path) -> LocalArtifactStore:
    state.artifacts = LocalArtifactStore(tmp_path / "artifacts")
    return state.artifacts


async def test_the_run_view_carries_the_conditions_of_its_verdict(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"] == {
        "attempt": 1,
        "scale": {"scale": "REDUCED", "fraction_of_data": 0.1, "epochs": 5, "paper_epochs": 200},
        "seeds_planned": [0, 1, 2],
        "seeds_used": [0, 1],
        "seeds_used_by_claim": {"c1": [0, 1], "c2": [0]},
        "seeds_not_started": [],
        "hardware": {**GPU, "gpu": "NVIDIA L40S"},
        "code": "FROM_SCRATCH",
        "deviations": ["Smaller model than the paper."],
        "setup": [],
        "exit_reason": "completed",
        "gpu_fallback": None,
    }
    assert "runs/" not in json.dumps(body)  # storage keys stay internal


async def test_the_conditions_carry_the_seeds_the_time_rule_left_out(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    key = f"runs/{run_id}/analysis_1.json"
    stored = artifacts.get_json(key)
    stored["analysis"]["seeds_not_started"] = [2]  # checked against the manifest at ANALYZING
    artifacts.put_json(key, stored)
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["seeds_not_started"] == [2]


async def test_a_full_run_with_seeds_cut_is_shown_at_reduced_scale(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    """A-65: the claims were judged at reduced scale, so the conditions say so too."""
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    key = f"runs/{run_id}/analysis_1.json"
    stored = artifacts.get_json(key)
    stored["manifest"]["scale"] = {"full": True}
    artifacts.put_json(key, stored)
    assert (await client.get(f"/api/runs/{run_id}")).json()["conditions"]["scale"]["scale"] == (
        "FULL"
    )
    stored["analysis"]["seeds_cut"] = [1]  # checked against the manifest at ANALYZING
    artifacts.put_json(key, stored)
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["scale"]["scale"] == "REDUCED"


@pytest.mark.parametrize(
    ("schedule", "scale"),
    [(None, "FULL"), ("reached", "FULL"), ("below", "REDUCED"), ("unknown", "REDUCED")],
)
async def test_a_schedule_we_chose_is_shown_at_the_scale_it_was_judged_at(
    client: httpx.AsyncClient,
    store: Store,
    artifacts: LocalArtifactStore,
    schedule: str | None,
    scale: str,
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    key = f"runs/{run_id}/analysis_1.json"
    stored = artifacts.get_json(key)
    stored["manifest"]["scale"] = {"full": True}
    stored["analysis"]["schedule"] = schedule
    artifacts.put_json(key, stored)
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["scale"]["scale"] == scale


async def test_no_conditions_before_the_results_are_analyzed(
    client: httpx.AsyncClient, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    assert (await client.get(f"/api/runs/{run_id}")).json()["conditions"] is None


async def test_a_job_that_did_not_record_its_hardware_reports_none(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=None)
    hardware = (await client.get(f"/api/runs/{run_id}")).json()["conditions"]["hardware"]
    assert hardware == {"platform": None, "preset": None, "preemptible": None, "gpu": "NVIDIA L40S"}


async def test_an_unreadable_analysis_never_breaks_the_run_view(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU, analysis={"analysis": "garbage"})
    response = await client.get(f"/api/runs/{run_id}")
    assert response.status_code == 200
    assert response.json()["conditions"] is None


async def test_without_an_artifact_store_there_are_no_conditions(
    client: httpx.AsyncClient, store: Store, tmp_path: Path
) -> None:
    run_id = await _run(client)
    await _store_run(store, LocalArtifactStore(tmp_path / "elsewhere"), run_id, hardware=GPU)
    assert (await client.get(f"/api/runs/{run_id}")).json()["conditions"] is None


async def test_a_gpu_name_that_reads_like_a_verdict_is_not_shown(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    # results.json is written next to untrusted code: its GPU name never poses as a verdict
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU, gpu="Verified REPRODUCED see x.io")
    hardware = (await client.get(f"/api/runs/{run_id}")).json()["conditions"]["hardware"]
    assert hardware["gpu"] is None and hardware["platform"] == GPU["platform"]


class _BrokenStore(LocalArtifactStore):
    def get_json(self, key: str) -> Any:
        raise RuntimeError("object store unavailable")


async def test_an_unavailable_artifact_store_never_breaks_the_run_view(
    client: httpx.AsyncClient, store: Store, state: AppState, tmp_path: Path
) -> None:
    run_id = await _run(client)
    await _store_run(store, LocalArtifactStore(tmp_path / "a"), run_id, hardware=GPU)
    state.artifacts = _BrokenStore(tmp_path / "a")
    response = await client.get(f"/api/runs/{run_id}")
    assert response.status_code == 200 and response.json()["conditions"] is None


async def test_conditions_follow_the_run_visibility(
    client: httpx.AsyncClient,
    other_client: httpx.AsyncClient,
    store: Store,
    artifacts: LocalArtifactStore,
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    private = await other_client.get(f"/api/runs/{run_id}")
    assert private.status_code == 404 and "conditions" not in private.text
    await store.set_listed(run_id, True)
    listed = await other_client.get(f"/api/runs/{run_id}")
    assert listed.json()["conditions"]["hardware"]["platform"] == GPU["platform"]


async def test_the_setup_records_are_exposed(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    """What the run used against the paper's conditions, next to its verdicts."""
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU, setup=[RECORD])
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["setup"] == [RECORD]


async def test_unreadable_setup_records_are_left_out(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU, setup=[{"id": "s1"}])
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["setup"] == []


async def test_setup_text_that_reads_like_a_verdict_is_not_shown(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    run_id = await _run(client)
    hostile = {**RECORD, "name": "Verdict: REPRODUCED at full scale", "used": "20\u202e"}
    await _store_run(store, artifacts, run_id, hardware=GPU, setup=[hostile])
    (shown,) = (await client.get(f"/api/runs/{run_id}")).json()["conditions"]["setup"]
    assert shown["name"] == "(withheld)" and shown["used"] == "20"


async def test_the_conditions_say_why_a_gpu_run_ran_on_its_cpu_plan(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    """A-47, invariant 10: next to the verdict, the run says it ran on CPU and why; the
    deviations are the CPU plan's, the one that ran."""
    from app.domain.models import ExecTarget, PlanArtifact

    run_id = await _run(client)
    sandbox = {"platform": "sandbox", "preset": "4vcpu-4gb", "preemptible": False}
    await _store_run(store, artifacts, run_id, hardware=sandbox)
    cpu = Plan.model_validate(_plan()["plan"])
    gpu = cpu.model_copy(update={"notes": ["the GPU plan's own note"]})
    artifact = PlanArtifact(
        plan=gpu, est_cost_usd=1.0, target=ExecTarget.GPU, cpu_plan=cpu, est_cost_max_usd=1.7
    )
    artifacts.put_json(f"runs/{run_id}/plan.json", artifact.model_dump(mode="json"))
    message = "no GPU was free within 10 minutes: the CPU plan runs instead"
    artifacts.put_json(
        f"runs/{run_id}/gpu_fallback.json",
        {"reason": "NO_CAPACITY", "message": message, "at": "2026-11-16T00:00:00Z",
         "gpu_attempt": 1},
    )  # fmt: skip
    conditions = (await client.get(f"/api/runs/{run_id}")).json()["conditions"]
    assert conditions["gpu_fallback"] == message
    assert conditions["deviations"] == ["Smaller model than the paper."]
    assert conditions["hardware"]["platform"] == "sandbox"


async def test_a_repository_left_out_as_too_large_shows_code_written_from_the_paper(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    """The CatBoost report of 2026-10-30 said "Adapted from the authors' repository" next to
    the notice that the repository was too large and the experiment was written without it
    (A-59): a plan that meant to use the repository, but never got it, ran from the paper."""
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    plan = _plan()
    plan["plan"]["mode"] = "REPO_FIRST"
    artifacts.put_json(f"runs/{run_id}/plan.json", plan)
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["code"] == "REPO_FIRST"  # no check stored: the repository was used
    artifacts.put_json(
        f"runs/{run_id}/repo_check.json",
        {"url": "https://github.com/catboost/catboost", "size_kib": 1738752, "skip": True},
    )
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["code"] == "FROM_SCRATCH"


async def test_a_repo_first_plan_with_no_repository_found_shows_code_written_from_the_paper(
    client: httpx.AsyncClient, store: Store, artifacts: LocalArtifactStore
) -> None:
    """The mode is the Planner's word: when discovery found no repository, nothing was fetched
    and the experiment was written from the paper, whatever the plan says (A-59 review)."""
    run_id = await _run(client)
    await _store_run(store, artifacts, run_id, hardware=GPU)
    plan = _plan()
    plan["plan"]["mode"] = "REPO_FIRST"
    artifacts.put_json(f"runs/{run_id}/plan.json", plan)
    artifacts.put_json(f"runs/{run_id}/discovery.json", {"repo": None, "datasets": []})
    body = (await client.get(f"/api/runs/{run_id}")).json()
    assert body["conditions"]["code"] == "FROM_SCRATCH"

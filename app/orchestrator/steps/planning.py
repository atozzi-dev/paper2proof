"""PLANNING: the Planner proposes an experiment; deterministic code corrects it to the
budget and invariants, estimates the cost and decides auto-approval (architecture §6, A-18)."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from app.discovery.hf_datasets import DatasetProblem, DatasetReport, RunCpu
from app.discovery.known_datasets import KnownDataset, named_in
from app.discovery.pypi_project import authors_package
from app.domain.contracts import MAX_SEED  # numpy, torch and random all take it
from app.domain.discovery import (
    DEFAULT_SPLIT,
    HF_DATASET_ID,
    HF_SPLIT,
    MAX_DATASETS,
    MAX_DATASETS_BYTES,
    MAX_SPLITS,
    Discovery,
    dataset_folder,
)
from app.domain.errors import P2PError
from app.domain.events import EventType
from app.domain.models import (
    Claim,
    ClaimType,
    DatasetReq,
    ExecTarget,
    PackageReq,
    Plan,
    PlanArtifact,
    PlanMode,
    PlanSchedule,
    Scale,
    StepName,
)
from app.execution.config import ExecutionConfig
from app.execution.package_policy import (
    PACKAGE_NAME,
    PACKAGE_SPECIFIER,
    load_policy_config,
    normalize,
)
from app.execution.sandbox_jobs import SANDBOX_PLATFORM
from app.models.client import Message, ModelClient, Role
from app.models.pricing import CloudPrices
from app.models.prompt_files import load_prompt
from app.models.untrusted import UNTRUSTED_NOTICE, wrap_untrusted
from app.orchestrator.budget import PerRunLimits, SpendKind
from app.orchestrator.context import RunContext
from app.orchestrator.cost_estimate import EXEC_PLATFORM, EXEC_PRESET, estimate_plan_cost
from app.orchestrator.fsm import StepResult
from app.orchestrator.schedule_quotes import checked_schedule
from app.orchestrator.setup_check import correct_setup, reduced_by
from app.orchestrator.steps.common import (
    PAPER_EXCERPT_CHARS,
    ingested_paper,
    output_of,
    paper_excerpt,
)
from app.storage.artifacts import ArtifactStore

log = logging.getLogger(__name__)
MIN_SEEDS = 3
PackageCheck = Callable[[list[PackageReq]], Awaitable[list[PackageReq]]]
DatasetCheck = Callable[[list[DatasetReq], RunCpu], Awaitable[DatasetReport]]


def gpu_hardware(minutes: float) -> str:
    """What a GPU target runs on, as the Planner reads it (one L40S job on Nebius)."""
    return (
        "one NVIDIA L40S GPU (48 GB, CUDA) with 8 vCPUs and 32 GB of RAM, offline while the "
        "experiment runs (provisioning fetches packages, the repository and data before), the "
        f"experiment at most {minutes:g} minutes in all"
    )


def needs_gpu(plan: Plan, limits: PerRunLimits) -> bool:
    """Whether a CPU plan should get a GPU plan (A-47): code reads two validated fields of it,
    never a model's choice of hardware. Cut to REDUCED, or estimated over a fraction of the CPU
    minutes (its estimate is a guess: a margin before the CPU's limit)."""
    return (
        plan.scale is Scale.REDUCED
        or plan.gpu_minutes_est > limits.gpu_when_cpu_estimate_over * limits.cpu_total_minutes
    )


GPU_SKIPPED_NO_QUOTA = (
    "a GPU would help this experiment, but this invite has no GPU runs left today"
)
GPU_SKIPPED_NO_PLAN = "the GPU plan could not be made: the CPU plan runs"
GPU_SKIPPED_NOT_ENABLED = "a GPU would help this experiment, but this invite has no GPU runs"


@dataclass(frozen=True)
class PlanTargets:
    """Where a run's experiment may execute (A-47), as (platform, preset): `cpu` in Sandboxes,
    `gpu` on Nebius. With both, PLANNING plans for CPU and adds a GPU plan when it is needed."""

    cpu: tuple[str, str] | None
    gpu: tuple[str, str] | None


DESIGNED = PlanTargets(cpu=None, gpu=(EXEC_PLATFORM, EXEC_PRESET))  # P2P_EXEC_BACKEND=gpu


def planning_targets(execution: ExecutionConfig) -> PlanTargets:
    """sandboxes: CPU only; gpu (the designed deploy): GPU only; auto: both."""
    exec_on = (execution.exec_platform, execution.exec_preset)
    if execution.cpu_exec is not None:
        return PlanTargets(cpu=execution.cpu_exec, gpu=exec_on)
    if execution.exec_platform == SANDBOX_PLATFORM:
        return PlanTargets(cpu=exec_on, gpu=None)
    return PlanTargets(cpu=None, gpu=exec_on)


# the hybrid deploy without GPU capacity (docs/specs/hybrid-deploy.md)
def cpu_hardware(minutes: float, parallel: int = 1) -> str:
    """What a CPU target runs on, as the Planner reads it (the hybrid deploy's Sandboxes):
    `minutes` for each of the `parallel` microVMs the seeds are split over (A-67)."""
    seeds = (
        f" (the first {parallel} seeds run at the same time, each on its own such microVM: "
        f"no seed over {minutes:g} minutes)"
        if parallel > 1
        else ""
    )
    return (
        "a CPU only (no GPU): one Token Factory Sandboxes microVM with 4 vCPUs and 4 GB of RAM, "
        "offline while the experiment runs (provisioning fetches packages, the repository and "
        f"data before), the experiment at most {minutes * parallel:g} minutes in all{seeds}; "
        "scale down only "
        "GPU-sized training that this CPU and memory cannot finish in that time"
    )


def _problems(dropped: list[DatasetProblem]) -> str:
    """Code-written lines; the ids already match HF_DATASET_ID (correct_plan)."""
    return "\n".join(f"- {d.id} (split {d.split or 'train'}): {d.reason}" for d in dropped)


def _named(
    claim_ids: Sequence[str], named: Mapping[str, Sequence[KnownDataset]]
) -> list[KnownDataset]:
    """The known datasets the planned claims name, once each, in claim order."""
    found: dict[str, KnownDataset] = {}
    for claim_id in claim_ids:
        for known in named.get(claim_id, ()):
            found.setdefault(known.hf_id, known)
    return list(found.values())


def _split(dataset: DatasetReq) -> str:
    return dataset.split or DEFAULT_SPLIT


def _fits(dataset: DatasetReq, datasets: Sequence[DatasetReq]) -> bool:
    """Whether it fits the provisioner's caps next to `datasets`: the splits of one dataset count
    as one dataset, and their bytes together."""
    ids = {d.id for d in datasets} | {dataset.id}
    total = sum(d.max_bytes for d in datasets) + dataset.max_bytes
    return len(ids) <= MAX_DATASETS and total <= MAX_DATASETS_BYTES


def _without_training(
    datasets: Sequence[DatasetReq], asked: Sequence[DatasetReq]
) -> tuple[list[DatasetReq], list[str]]:
    """`datasets` minus the splits whose training split was `asked` for and is not there (A-75):
    alone, the test split would be trained on. With the notes that say so."""
    trained = {d.id.lower() for d in datasets if _split(d) == DEFAULT_SPLIT}
    lost = {  # a slice ("train[:10%]") asks for the training split too
        d.id.lower() for d in asked if _split(d).split("[")[0] == DEFAULT_SPLIT
    } - trained
    return [d for d in datasets if d.id.lower() not in lost], [
        f"dataset {d.id} (split {_split(d)}) dropped: its training split cannot be fetched"
        for d in datasets
        if d.id.lower() in lost
    ]


def correct_plan(
    plan: Plan,
    *,
    selected: Mapping[str, ClaimType],
    gpu_cap: float,
    max_seeds: int,
    named: Mapping[str, Sequence[KnownDataset]] | None = None,
) -> tuple[Plan, list[str]]:
    """Deterministic post-checks. Returns the corrected plan and what was changed. `selected`
    maps each selected claim to the type the paper gives it: the Planner picks which claims to
    test, never their type (the verdict judges the claim as extracted). `named` maps a claim to
    the known datasets it names (`named_in`): the plan gets their Hugging Face copies when it
    has none of them and they fit the caps. The plan lists `max_seeds` seeds, the Planner's
    first: how many of them run is the runner's time rule (A-46), never the Planner's."""
    notes: list[str] = []
    claim_ids = [c for c in plan.claim_ids if c in selected]
    if len(claim_ids) != len(plan.claim_ids):
        notes.append("dropped claims that were not selected")
    retyped = [c for c in claim_ids if plan.claim_types.get(c, selected[c]) is not selected[c]]
    if retyped:
        notes.append(
            "claim types follow the paper: "
            + ", ".join(f"{c} is tested as {selected[c].value}" for c in retyped)
        )
    # a policy, not a deviation from the paper: no note
    seeds = [s for s in plan.seeds if s <= MAX_SEED][:max_seeds]
    seeds += [s for s in range(max_seeds + len(seeds)) if s not in seeds][: max_seeds - len(seeds)]
    datasets: list[DatasetReq] = []
    noted = 0
    for dataset in plan.datasets:  # the provisioner would refuse anything else (fail early)
        same = [d for d in datasets if d.id.lower() == dataset.id.lower()]
        folders = {dataset_folder(d.id).lower() for d in datasets}
        valid = (
            HF_DATASET_ID.fullmatch(dataset.id) is not None
            and (dataset.split is None or HF_SPLIT.fullmatch(dataset.split) is not None)
            # "a/b" and "a__b" would share one folder
            and (bool(same) or dataset_folder(dataset.id).lower() not in folders)
        )
        if valid and same:  # another split of it (A-75), under the same id: one archive for both
            dataset = dataset.model_copy(update={"id": same[0].id})
            split = _split(dataset)
            if split in {_split(d) for d in same}:
                noted += 1
                notes.append(f"dataset {dataset.id} (split {split}) is planned twice: kept once")
                continue
            if len(same) >= MAX_SPLITS:
                noted += 1
                notes.append(
                    f"dataset {dataset.id} (split {split}) dropped: at most {MAX_SPLITS} splits "
                    "of one dataset are fetched"
                )
                continue
        if valid and _fits(dataset, datasets):
            datasets.append(dataset)
    if len(datasets) + noted != len(plan.datasets):
        notes.append(
            f"dropped datasets that are invalid or over the cap ({MAX_DATASETS} datasets, "
            f"{MAX_DATASETS_BYTES // 2**30} GiB in total)"
        )
    datasets, lost = _without_training(datasets, plan.datasets)
    notes += lost
    for known in _named(claim_ids, named or {}):  # the experiment runs offline: no downloads
        if any(d.id.lower() in known.ids for d in datasets):
            continue
        test = known.test_split  # without it the script tests on held-out training rows (A-82)
        copy = DatasetReq(kind="hf", id=known.hf_id, split=DEFAULT_SPLIT if test else None)
        if not _fits(copy, datasets):
            notes.append(f"dataset {known.hf_id} for {known.name} not added: over the cap")
            continue
        datasets.append(copy)
        splits, left_out = f"split {_split(copy)}", ""
        if test:
            held_out = copy.model_copy(update={"split": test})
            if _fits(held_out, datasets):
                datasets.append(held_out)
                splits = f"splits {DEFAULT_SPLIT} and {test}"
            else:
                left_out = f"; its split {test} is over the cap"
        notes.append(
            f"dataset {known.hf_id} ({splits}) added: a claim is on {known.name}{left_out}"
        )
    gpu, scale = plan.gpu_minutes_est, plan.scale
    if gpu > gpu_cap:
        gpu, scale = gpu_cap, Scale.REDUCED
        notes.append(f"GPU estimate clamped to the {gpu_cap:g}-minute budget: scale REDUCED")
    # Full scale is derived, never a label (execution-contracts §6.1): it needs conditions of
    # the paper to check, every one planned at the paper's value. Code never raises the scale.
    setup, dropped = correct_setup(plan.setup)
    why = reduced_by(setup, listed=plan.setup)  # a dropped reduction still reduces
    if not setup and scale is Scale.REDUCED:
        why = []  # reduced already: a missing list changes nothing
    if why:
        scale = Scale.REDUCED
    notes += [note for note in (*dropped, *why) if note not in plan.notes]
    corrected = plan.model_copy(
        update={
            "claim_ids": claim_ids,
            "claim_types": {c: selected[c] for c in claim_ids},
            "seeds": seeds,
            "datasets": datasets,
            "gpu_minutes_est": gpu,
            "scale": scale,
            "setup": setup,
            "notes": [*plan.notes, *notes],
        }
    )
    return Plan.model_validate(corrected.model_dump()), notes


NAMED_CHARS = 4096  # of a claim's dataset and text fields, matched against the known datasets
# The package policy's popular names: an authors' package found by its PyPI links is added
# only if it is one of them (its links are self-declared, a squatter can copy them).
POPULAR = load_policy_config(Path(__file__).resolve().parents[3] / "config").popular


REFUSED_SHOWN = 10


def plain_specifiers(packages: Sequence[PackageReq]) -> tuple[list[PackageReq], list[str]]:
    """A planned version the policy cannot parse ("0.7.3", "latest") would refuse the whole
    package: the version is the Planner's guess, so the package goes on without it. Returns the
    packages and the names unpinned this way (valid names only: an invalid one is the policy's
    to refuse)."""
    kept, unpinned = [], []
    for p in packages:
        bad = p.specifier is not None and not PACKAGE_SPECIFIER.fullmatch(p.specifier)
        if bad and PACKAGE_NAME.fullmatch(p.name):
            kept.append(PackageReq(name=p.name))
            unpinned.append(p.name)
        else:
            kept.append(p)
    return kept, unpinned


def unpinned_note(unpinned: Sequence[str], accepted: Sequence[PackageReq]) -> str | None:
    """The plan note for unpinned packages the policy then accepted, at most REFUSED_SHOWN."""
    allowed = {normalize(p.name) for p in accepted}
    names = [n for n in unpinned if normalize(n) in allowed]
    if not names:
        return None
    more = len(names) - REFUSED_SHOWN
    return (
        f"no plain version was given for {', '.join(names[:REFUSED_SHOWN])}"
        + (f" and {more} more" if more > 0 else "")
        + ": the newest compatible versions are used"
    )


def refused_note(names: Sequence[str]) -> str:
    """The plan note for packages the policy refused. The names are the Planner's: only those
    the policy can parse are quoted, and at most REFUSED_SHOWN of them."""
    valid = [n for n in names if PACKAGE_NAME.fullmatch(n)]
    invalid = len(names) - len(valid)
    shown = [f"{invalid} invalid name{'s' if invalid != 1 else ''}"] if invalid else []
    shown += valid[:REFUSED_SHOWN]
    more = len(valid) - REFUSED_SHOWN
    return (
        "refused by the package policy: "
        + ", ".join(shown)
        + (f" and {more} more" if more > 0 else "")
    )


class PlanningStep:
    name = StepName.PLANNING

    def __init__(
        self,
        models: ModelClient,
        artifacts: ArtifactStore,
        cloud: CloudPrices,
        *,
        preemptible: bool,
        package_check: PackageCheck | None = None,
        dataset_check: DatasetCheck | None = None,
        targets: PlanTargets = DESIGNED,
        http: httpx.AsyncClient | None = None,
        popular: frozenset[str] | None = None,
    ) -> None:
        self._models = models
        self._artifacts = artifacts
        self._cloud = cloud
        self._preemptible = preemptible
        self._package_check = package_check
        self._dataset_check = dataset_check
        self._targets = targets  # where an experiment may run (A-47): the estimate's prices too
        self._http = http  # PyPI (the authors' package); None: a short-lived client per lookup
        self._popular = POPULAR if popular is None else popular

    async def run(self, ctx: RunContext) -> StepResult:
        claims = [c for c, selected in await ctx.store.get_claims(ctx.run_id) if selected]
        discovery_key = await output_of(ctx, StepName.DISCOVERING)
        discovery = Discovery.model_validate(
            await asyncio.to_thread(self._artifacts.get_json, discovery_key)
        )
        paper = await ingested_paper(ctx, self._artifacts)
        excerpt = (
            await ctx.run_cpu(paper_excerpt, paper, PAPER_EXCERPT_CHARS)
            if paper is not None
            else None
        )
        inputs = _Inputs(
            claims=claims,
            discovery=discovery,
            paper=None if paper is None else (paper.arxiv_id, excerpt or ""),
        )
        limits = ctx.limits.per_run
        targets = self._targets
        if targets.cpu is None:  # the designed deploy (P2P_EXEC_BACKEND=gpu): GPU only
            assert targets.gpu is not None  # noqa: S101 (PlanTargets has at least one)
            plan = await self._plan_for(
                ctx, inputs, gpu_hardware(limits.gpu_minutes), limits.gpu_minutes
            )
            artifact = await self._priced(ctx, plan, ExecTarget.GPU, targets.gpu)
        else:
            hardware = cpu_hardware(limits.cpu_minutes, limits.cpu_parallel)
            plan = await self._plan_for(ctx, inputs, hardware, limits.cpu_total_minutes)
            artifact = await self._priced(ctx, plan, ExecTarget.CPU, targets.cpu)
            if targets.gpu is not None and needs_gpu(plan, limits):
                artifact = await self._with_gpu(ctx, inputs, artifact, targets.gpu)
        plan = artifact.plan

        if plan.scale is Scale.REDUCED and all(
            t is ClaimType.ABSOLUTE for t in plan.claim_types.values()
        ):
            await ctx.emit(
                EventType.WARNING,
                {
                    "code": "ABSOLUTE_AT_REDUCED_SCALE",
                    "message": "only ABSOLUTE claims at reduced scale: the verdict will be "
                    "inconclusive; prefer a RELATIVE comparison",
                },
            )

        needs_approval = artifact.est_cost_usd >= ctx.limits.approval.auto_approve_below_usd
        key = f"runs/{ctx.run_id}/plan.json"
        await asyncio.to_thread(self._artifacts.put_json, key, artifact.model_dump(mode="json"))
        await ctx.emit(
            EventType.PLAN_READY,
            {
                "plan": _shown(plan),
                "est_cost_usd": artifact.est_cost_usd,
                "needs_approval": needs_approval,
                "target": artifact.target.value,
                "cpu_plan": None if artifact.cpu_plan is None else _shown(artifact.cpu_plan),
                "est_cost_max_usd": artifact.est_cost_max_usd,
                "gpu_skipped": artifact.gpu_skipped,
            },
        )
        target = StepName.AWAITING_APPROVAL if needs_approval else StepName.PROVISIONING
        return StepResult(next=target, output_ref=key)

    async def _with_gpu(
        self, ctx: RunContext, inputs: "_Inputs", cpu: PlanArtifact, gpu: tuple[str, str]
    ) -> PlanArtifact:
        """A GPU plan with the CPU one as its fallback, for a CPU plan that needs a GPU (A-47),
        while the run's invite has a GPU run left today; else the CPU plan, saying why."""
        if not await ctx.store.consume_gpu_run(ctx.run_id, datetime.now(UTC)):  # once per run
            none = await ctx.store.gpu_quota(ctx.run_id) == 0
            skipped = GPU_SKIPPED_NOT_ENABLED if none else GPU_SKIPPED_NO_QUOTA
            return cpu.model_copy(update={"gpu_skipped": skipped})
        limits = ctx.limits.per_run
        try:
            plan = await self._plan_for(
                ctx, inputs, gpu_hardware(limits.gpu_minutes), limits.gpu_minutes
            )
        except P2PError as err:
            log.warning(
                "no GPU plan: the CPU plan runs", extra={"run_id": ctx.run_id, "code": err.code}
            )
            return cpu.model_copy(update={"gpu_skipped": GPU_SKIPPED_NO_PLAN})
        return await self._priced(ctx, plan, ExecTarget.GPU, gpu, cpu_plan=cpu.plan)

    async def _priced(
        self,
        ctx: RunContext,
        plan: Plan,
        target: ExecTarget,
        on: tuple[str, str],
        *,
        cpu_plan: Plan | None = None,
    ) -> PlanArtifact:
        """The plan.json of this plan on `on`: its estimate and, for a GPU target, its worst
        case (the whole GPU allowance: the runner's own budget and the watchdog bound it)."""
        spent = await ctx.budget.run_spend(ctx.run_id, SpendKind.INFERENCE_USD)

        def cost(of: Plan) -> float:
            return estimate_plan_cost(
                of, self._cloud, inference_so_far=spent, preemptible=self._preemptible, exec_on=on
            )

        maximum = None
        if target is ExecTarget.GPU:
            whole = plan.model_copy(update={"gpu_minutes_est": ctx.limits.per_run.gpu_minutes})
            maximum = cost(whole)
        return PlanArtifact(
            plan=plan,
            est_cost_usd=cost(plan),
            target=target,
            cpu_plan=cpu_plan,
            est_cost_max_usd=maximum,
        )

    async def _plan_for(
        self, ctx: RunContext, inputs: "_Inputs", hardware: str, minutes: float
    ) -> Plan:
        """The Planner's plan for this hardware and these experiment minutes, corrected and
        checked by code: claims and seeds, datasets that can be fetched, packages the policy
        accepts, the authors' package."""
        limits = ctx.limits.per_run
        prompt = load_prompt("planner_experiment_plan")
        budget = json.dumps({"experiment_minutes": minutes, "min_seeds": MIN_SEEDS})
        claims = inputs.claims
        user = prompt.render(
            hardware=hardware,
            budget=budget,
            claims=wrap_untrusted(
                json.dumps([c.model_dump(mode="json") for c in claims], indent=1),
                source="claims",
                max_chars=30_000,
            ),
            discovery=wrap_untrusted(
                inputs.discovery.model_dump_json(indent=1), source="discovery", max_chars=10_000
            ),
            paper=wrap_untrusted(
                inputs.paper[1],
                source=f"arxiv:{inputs.paper[0]}",
                max_chars=PAPER_EXCERPT_CHARS,
            )
            if inputs.paper is not None
            else "(not available)",
        )
        messages = [
            Message(role="system", content=UNTRUSTED_NOTICE),
            Message(role="user", content=user),
        ]
        proposed = await self._models.structured(
            Role.PLANNER, messages, Plan, run_id=ctx.run_id, step=ctx.step.value, prompt=prompt.name
        )
        selected = {c.id: c.claim_type for c in claims}
        named = {  # curated names only; paper text, so bounded before the regexes
            c.id: named_in(c.dataset[:NAMED_CHARS], c.text[:NAMED_CHARS]) for c in claims
        }
        plan, _ = correct_plan(
            proposed,
            selected=selected,
            gpu_cap=minutes,
            max_seeds=limits.max_seeds,
            named=named,
        )
        if self._dataset_check is not None and plan.datasets:
            history = [*messages, _said(proposed)]
            plan = await self._fetchable(
                ctx, self._dataset_check, plan, history, selected, named, minutes
            )
        plan = await self._packaged(ctx, plan, inputs.discovery)
        text = inputs.paper[1] if inputs.paper is not None else None  # what the Planner read
        try:
            schedule = await ctx.run_cpu(checked_schedule, plan.schedule, text, timeout_s=10)
        except TimeoutError:  # not checked: nothing counts as stated by the paper
            log.warning("schedule_quotes_check_timed_out")
            schedule = PlanSchedule()
        return plan.model_copy(update={"schedule": schedule})

    async def _packaged(self, ctx: RunContext, plan: Plan, discovery: Discovery) -> Plan:
        """The plan's packages through the policy, with the authors' package and notes."""
        authors = await self._authors_package(ctx, plan, discovery)
        unknown = authors is not None and normalize(authors.name) not in self._popular
        if authors is not None and not unknown:  # first: the per-request quota never cuts it
            plan = plan.model_copy(update={"packages": [authors, *plan.packages]})
        if self._package_check is not None:
            packages, unpinned = plain_specifiers(plan.packages)
            plan = plan.model_copy(update={"packages": packages})
            accepted = await self._package_check(plan.packages)
            allowed = {normalize(p.name) for p in accepted}
            refused = [
                p.name
                for p in plan.packages
                if normalize(p.name) not in allowed and (authors is None or p.name != authors.name)
            ]
            notes = [refused_note(refused)] if refused else []
            unpinned_text = unpinned_note(unpinned, accepted)
            notes += [unpinned_text] if unpinned_text else []
            plan = plan.model_copy(update={"packages": accepted, "notes": [*plan.notes, *notes]})
        else:
            plan = plan.model_copy(
                update={"notes": [*plan.notes, "packages are validated at provisioning"]}
            )
        if authors is not None and unknown:  # its PyPI links are self-declared
            note = (
                f"the authors' package {authors.name} was not added: it links to the "
                "repository, but such links are self-declared and it is not a known popular "
                "package"
            )
            plan = plan.model_copy(update={"notes": [*plan.notes, note]})
        elif authors is not None:
            kept = authors.name in {normalize(p.name) for p in plan.packages}
            note = (
                f"the authors' package {authors.name} was added (its PyPI page links to the "
                "repository)"
                if kept
                else f"the authors' package {authors.name} links to the repository but the "
                "package policy refused it"
            )
            plan = plan.model_copy(update={"notes": [*plan.notes, note]})
        return plan

    async def _authors_package(
        self, ctx: RunContext, plan: Plan, discovery: Discovery
    ) -> PackageReq | None:
        """The authors' PyPI package, when the plan runs the discovered repository and the
        Planner did not plan it (InterpretML: the sources need a compiled library the package
        ships). A repository found by search could be anybody's, but only a package whose
        PyPI page links to that very repository is found, and run() adds it only when it is
        a known popular one: then it is the project's own package."""
        repo = discovery.repo
        if plan.mode is not PlanMode.REPO_FIRST or repo is None:
            return None
        planned = {normalize(p.name) for p in plan.packages}
        name = await authors_package(
            repo.url, planned=planned, http=self._http, run_cpu=ctx.run_cpu
        )
        return None if name is None else PackageReq(name=name)

    async def _fetchable(
        self,
        ctx: RunContext,
        check: DatasetCheck,
        plan: Plan,
        history: list[Message],
        selected: Mapping[str, ClaimType],
        named: Mapping[str, Sequence[KnownDataset]],
        minutes: float,
    ) -> Plan:
        """Datasets that cannot be fetched (a made-up id, gated, no parquet for the split, over
        the cap) get the Planner one more try with code-written reasons; whatever still fails
        is dropped, noted and warned about. Never a loop: one retry at most."""
        gpu_cap = minutes  # the target's experiment minutes
        report = await check(plan.datasets, ctx.run_cpu)
        notes: list[str] = []
        if report.dropped:
            feedback = load_prompt("planner_dataset_feedback")
            try:
                retried = await self._models.structured(
                    Role.PLANNER,
                    [
                        *history,
                        Message(
                            role="user", content=feedback.render(problems=_problems(report.dropped))
                        ),
                    ],
                    Plan,
                    run_id=ctx.run_id,
                    step=ctx.step.value,
                    prompt=feedback.name,
                )
            except P2PError:  # no usable second plan: keep the first, minus what cannot run
                plan = plan.model_copy(update={"datasets": report.kept})
            else:
                before = report.dropped
                plan, _ = correct_plan(
                    retried,
                    selected=selected,
                    gpu_cap=gpu_cap,
                    max_seeds=ctx.limits.per_run.max_seeds,
                    named=named,
                )
                splits = {(d.id.lower(), _split(d)) for d in plan.datasets}
                names = {d.id.lower() for d in plan.datasets}
                left, lost = _without_training(
                    plan.datasets, [DatasetReq(kind="hf", id=d.id, split=d.split) for d in before]
                )
                plan = plan.model_copy(update={"datasets": left})
                notes += lost
                notes += dict.fromkeys(  # both splits of a dataset may have one reason
                    f"dataset {d.id} replaced: {d.reason}"
                    for d in before  # still planned: noted as dropped below, never as fixed
                    if d.id.lower() not in names
                )
                left_out = [  # a split the Planner gave up: missing, not replaced (A-75)
                    d
                    for d in before
                    if d.id.lower() in names
                    and (d.id.lower(), d.split or DEFAULT_SPLIT) not in splits
                ]
                report = await check(plan.datasets, ctx.run_cpu)
                plan = plan.model_copy(update={"datasets": report.kept})
                report = report.model_copy(update={"dropped": [*left_out, *report.dropped]})
            still = {d.id for d in plan.datasets}  # its other split can be fetched (A-75)
            for d in {(d.id, d.reason): d for d in report.dropped}.values():
                notes.append(f"dataset {d.id} dropped: {d.reason}")
                without = "that split" if d.id in still else "it"
                await ctx.emit(
                    EventType.WARNING,
                    {
                        "code": "DATASET_UNAVAILABLE",
                        "message": f"dataset {d.id} cannot be fetched ({d.reason}): the "
                        f"experiment runs without {without}",
                    },
                )
        if report.unchecked:
            notes.append(
                "datasets that could not be checked on Hugging Face (checked again at "
                f"provisioning): {', '.join(report.unchecked)}"
            )
        return plan.model_copy(update={"notes": [*plan.notes, *notes]})


@dataclass(frozen=True)
class _Inputs:
    """What both plans (CPU, then GPU) are made from: read once."""

    claims: list[Claim]
    discovery: Discovery
    paper: tuple[str, str] | None  # (arXiv ID, excerpt); None: not ingested


def _said(plan: Plan) -> Message:
    """The Planner's first plan, as it proposed it, for the retry's conversation."""
    return Message(role="assistant", content=plan.model_dump_json())


def _shown(plan: Plan) -> dict[str, Any]:
    """The plan as the PLAN_READY event has it: without the paper's sentences, which no reader of
    the event uses and a release from before A-86 refuses."""
    return plan.model_dump(mode="json", exclude={"schedule"})

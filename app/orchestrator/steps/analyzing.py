"""ANALYZING: read results.json from the run bucket and turn it into Measurements, treating it
as untrusted input (execution-contracts §7.1). A broken contract fails the run with
CONTRACT_ERROR; every other exit reason goes on to VERDICT, which accounts for it.

The Utility model may summarize the end of live.log for display; the summary is stored next to
the analysis and never feeds the verdict (invariant 2).

An attempt split over parallel jobs (A-67) has one results.json per job: each is checked
against its own manifest, then they are joined by seed (app/verdict/shards.py)."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.domain.contracts import ExecManifest
from app.domain.errors import P2PError
from app.domain.models import ErrorCode, StepName
from app.execution.run_storage import RunStorage
from app.models.client import Message, ModelClient, Role
from app.models.prompt_files import load_prompt
from app.models.untrusted import UNTRUSTED_NOTICE, wrap_untrusted
from app.orchestrator.budget import BudgetExceeded, KillSwitchActive
from app.orchestrator.context import RunContext
from app.orchestrator.fsm import StepResult
from app.orchestrator.shards import shard_leaf
from app.orchestrator.steps.common import output_of
from app.orchestrator.steps.executing import printable
from app.storage.artifacts import ArtifactStore
from app.verdict.calibration import judge_schedule, read_unstated
from app.verdict.config import DEFAULT_PATH, load_verdict_config
from app.verdict.explanation import mentions_verdict
from app.verdict.results import (
    MAX_RESULTS_BYTES,
    Analysis,
    ExitReason,
    analyze_results,
    no_results,
)
from app.verdict.shards import ShardResult, merge_shards

MAX_LOG_BYTES = 512 * 1024  # live.log: the runner's last 200 lines
LOG_CHARS = 12_000
SUMMARY_CHARS = 1_000


class AnalyzingStep:
    name = StepName.ANALYZING

    def __init__(
        self,
        artifacts: ArtifactStore,
        storage: RunStorage,
        models: ModelClient | None = None,
        *,
        config_path: Path = DEFAULT_PATH,
    ) -> None:
        self._config = load_verdict_config(config_path)
        self._artifacts = artifacts
        self._storage = storage
        self._models = models

    async def _log_tail(self, ctx: RunContext, leaf: str, chars: int) -> str:
        try:
            raw = await self._storage.get_bytes(
                ctx.run_id, f"{leaf}/live.log", max_bytes=MAX_LOG_BYTES
            )
        except ValueError:
            return ""
        return (raw or b"").decode("utf-8", "replace")[-chars:]

    async def _log_summary(self, ctx: RunContext, leaves: Sequence[str]) -> str | None:
        """`leaves`: where the attempt's job, or each of its parallel jobs, wrote its log."""
        if self._models is None:
            return None
        chars = LOG_CHARS // len(leaves)
        tails = [await self._log_tail(ctx, leaf, chars) for leaf in leaves]
        text = "\n".join(tail for tail in tails if tail)
        if not text:
            return None
        prompt = load_prompt("utility_parse_log").render(
            log=wrap_untrusted(text, source="job log", max_chars=LOG_CHARS),
            untrusted_notice=UNTRUSTED_NOTICE,
        )
        try:
            completion = await self._models.complete(
                Role.UTILITY,
                [Message(role="user", content=prompt)],
                run_id=ctx.run_id,
                step=ctx.step.value,
                prompt="utility_parse_log",
            )
        except (P2PError, BudgetExceeded, KillSwitchActive):
            return None  # display only: it never costs the measurement
        summary = printable(completion.content or "").strip()[:SUMMARY_CHARS]
        return None if not summary or mentions_verdict(summary) else summary

    async def run(self, ctx: RunContext) -> StepResult:
        execution: dict[str, Any] = await asyncio.to_thread(
            self._artifacts.get_json, await output_of(ctx, StepName.EXECUTING)
        )
        manifest = ExecManifest.model_validate(execution["manifest"])  # written by us
        shards: list[dict[str, Any]] = execution.get("shards") or []
        if shards:
            analysis = await self._join(ctx, manifest, shards)
        elif execution.get("results_key") is None:  # EXECUTING found no results to read
            reason = execution.get("exit_reason")
            analysis = no_results(
                manifest,
                reason if reason in ("budget_timeout", "capacity") else "experiment_error",
            )
        else:
            analysis = await self._analyze(ctx, manifest, str(execution["results_key"]))
        if analysis.exit_reason == "contract_error":
            raise P2PError(ErrorCode.CONTRACT_ERROR, analysis.problem or "results.json is invalid")
        if manifest.scale.full:  # a run planned smaller has its own reasons
            analysis = await self._at_scale(ctx, analysis)
        key = f"runs/{ctx.run_id}/analysis_{manifest.attempt}.json"
        jobs = range(1, len(shards) + 1)
        leaves = [shard_leaf(manifest.attempt, k) for k in jobs or [None]]
        await asyncio.to_thread(
            self._artifacts.put_json,
            key,
            {
                "analysis": analysis.model_dump(mode="json"),
                "manifest": execution["manifest"],
                "hardware": execution.get("hardware"),  # where the judged job ran (EXECUTING)
                "log_summary": await self._log_summary(ctx, leaves),
            },
        )
        return StepResult(next=StepName.VERDICT, output_ref=key)

    async def _at_scale(self, ctx: RunContext, analysis: Analysis) -> Analysis:
        """A-85: a training schedule we chose is full scale only if the comparison models show
        that it trains enough."""
        smoke = await asyncio.to_thread(
            self._artifacts.get_json, await output_of(ctx, StepName.SMOKE_TESTING)
        )
        unstated = read_unstated(smoke)
        if not unstated:
            return analysis
        measures = smoke.get("measures") if isinstance(smoke, dict) else None
        units = {
            str(m.get("claim_id")): str(m.get("unit"))
            for m in (measures if isinstance(measures, list) else [])
            if isinstance(m, dict)
        }
        claims = [claim for claim, _ in await ctx.store.get_claims(ctx.run_id)]
        return judge_schedule(analysis, claims, units, unstated, self._config)

    async def _results(self, ctx: RunContext, key: str) -> bytes:
        try:
            raw = await self._storage.get_bytes(ctx.run_id, key, max_bytes=MAX_RESULTS_BYTES)
        except ValueError:
            raw = b"x" * (MAX_RESULTS_BYTES + 1)  # over the cap: a contract error
        return raw or b""

    async def _analyze(self, ctx: RunContext, manifest: ExecManifest, key: str) -> Analysis:
        raw = await self._results(ctx, key)
        analysis: Analysis = await ctx.run_cpu(analyze_results, raw, manifest)
        return analysis

    async def _join(
        self, ctx: RunContext, manifest: ExecManifest, shards: list[dict[str, Any]]
    ) -> Analysis:
        """The parallel jobs' results as one (A-67). The joined document is kept as our own
        artifact, for the Proof Bundle: nothing in the run bucket can change it."""
        parts = []
        for shard in shards:
            key = shard["results_key"]
            ending: ExitReason = (
                "capacity" if shard["exit_reason"] == "capacity" else "experiment_error"
            )
            parts.append(
                ShardResult(
                    manifest=ExecManifest.model_validate(shard["manifest"]),
                    raw=None if key is None else await self._results(ctx, str(key)),
                    ending=ending,
                )
            )
        analysis: Analysis
        analysis, document = await ctx.run_cpu(merge_shards, parts, manifest)
        if document is not None:
            await asyncio.to_thread(
                self._artifacts.put_json,
                f"runs/{ctx.run_id}/merged_results_{manifest.attempt}.json",
                document,
            )
        return analysis

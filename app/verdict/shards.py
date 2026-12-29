"""The results of an attempt's parallel jobs, joined by seed (execution-contracts §7.2, A-67).

Each job's results.json is untrusted and is checked against its own manifest first, with the
rules of a single job (app/verdict/results.py); only checked parts are joined. Pure (runs in
the CPU pool).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.domain.contracts import ExecManifest
from app.domain.models import ClaimType, Measurements, Scale
from app.verdict.results import (
    Analysis,
    ClaimAnalysis,
    ExitReason,
    analyze_results,
    no_results,
)

# the worst first: what best explains too few seeds
_WORST: tuple[ExitReason, ...] = (
    "contract_error",
    "experiment_error",
    "budget_timeout",
    "capacity",
    "completed",
)


@dataclass(frozen=True)
class ShardResult:
    manifest: ExecManifest
    raw: bytes | None  # its results.json; None: it left none
    ending: ExitReason  # why it left none


def merge_shards(
    parts: Sequence[ShardResult], manifest: ExecManifest
) -> tuple[Analysis, dict[str, Any] | None]:
    """The attempt's analysis and its joined `p2p.results/v2` document (None without any
    results). `manifest` is the attempt's, with every seed."""
    analyses = []
    for k, part in enumerate(parts, start=1):
        analysis = (
            no_results(part.manifest, part.ending)
            if part.raw is None
            else analyze_results(part.raw, part.manifest)
        )
        if analysis.exit_reason == "contract_error":
            problem = f"job {k}: {analysis.problem or 'the runner reported a contract error'}"
            return analysis.model_copy(update={"claims": {}, "problem": problem}), None
        analyses.append(analysis)
    order = {seed: i for i, seed in enumerate(manifest.seeds)}
    exit_reason = min((a.exit_reason for a in analyses), key=_WORST.index)
    walls = [a.wall_clock_s for a in analyses if a.wall_clock_s is not None]
    gpus = [a.gpu for a in analyses if a.gpu is not None]
    joined = Analysis(
        exit_reason=exit_reason,
        claims={
            spec.claim_ref: _claim(
                [a.claims[spec.claim_ref] for a in analyses],
                relative=spec.claim_type is ClaimType.RELATIVE,
            )
            for spec in manifest.claims
        },
        wall_clock_s=max(walls, default=None),
        gpu=next((g for g in gpus if g != "unknown"), gpus[0] if gpus else None),
        seeds_not_started=sorted(
            (s for a in analyses for s in a.seeds_not_started), key=order.__getitem__
        ),
        seeds_cut=sorted(s for a in analyses for s in a.seeds_cut),
    )
    documents = [json.loads(part.raw) for part in parts if part.raw is not None]
    return joined, _document(documents, joined, order) if documents else None


def _claim(parts: list[ClaimAnalysis], *, relative: bool) -> ClaimAnalysis:
    values: dict[int, float] = {}
    base: dict[int, float] = {}
    for part in parts:
        measured = part.measurements
        values.update(zip(part.used_seeds, measured.per_seed, strict=True))
        base.update(zip(part.used_seeds, measured.baseline_per_seed or [], strict=relative))
    used = sorted(values)
    full = all(p.measurements.scale is Scale.FULL for p in parts)
    return ClaimAnalysis(
        measurements=Measurements(
            scale=Scale.FULL if full else Scale.REDUCED,
            per_seed=[values[s] for s in used],
            baseline_per_seed=[base[s] for s in used] if relative else None,
        ),
        used_seeds=used,
    )


def _document(
    documents: list[dict[str, Any]], joined: Analysis, order: dict[int, int]
) -> dict[str, Any]:
    """The checked documents as one: the entries of every job, in the attempt's seed order."""

    def entries(lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        return sorted((e for one in lists for e in one), key=lambda e: order[e["seed"]])

    claims = []
    for i, first in enumerate(documents[0]["claims"]):
        same = [d["claims"][i] for d in documents]
        claim = {**first, "per_seed": entries([c["per_seed"] for c in same])}
        if first["baseline"] is not None:
            per_seed = entries([c["baseline"]["per_seed"] for c in same])
            claim["baseline"] = {**first["baseline"], "per_seed": per_seed}
        claims.append(claim)
    # `capacity` is the control plane's word: the document keeps the runner's vocabulary
    ending = "experiment_error" if joined.exit_reason == "capacity" else joined.exit_reason
    document = {
        **documents[0],
        "claims": claims,
        "wall_clock_s": joined.wall_clock_s,
        "gpu": joined.gpu,
        "exit_reason": ending,
    }
    for key, seeds in (
        ("seeds_not_started", joined.seeds_not_started),
        ("seeds_cut", joined.seeds_cut),
    ):
        document.pop(key, None)
        if any(key in d for d in documents):
            document[key] = seeds
    return document

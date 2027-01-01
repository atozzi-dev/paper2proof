"""results.json -> Measurements (docs/specs/execution-contracts.md §7.1).

The file is written by the same job that runs untrusted code, so it is untrusted input: size
cap, schema, every identifying field equal to the stored manifest, seeds unique and from the
manifest, every claim of the manifest in the same order. Any violation turns the run into
`contract_error`. Scale and direction come from the manifest and the stored claim, never from
the file. Pure (runs in the CPU pool).
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict

from app.domain.contracts import ClaimSpec, ExecManifest
from app.domain.models import ClaimType, Measurements, Scale

MAX_RESULTS_BYTES = 256 * 1024
# images/runner/entrypoint.py: the next seed starts only if elapsed + 1.25 * longest + 10 s
# fits the limit (tests/runner pins the two copies equal)
SEED_TIME_FACTOR = 1.25
SEED_START_MARGIN_S = 10.0
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "results.schema.json"
_GPU = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()/+-]{0,63}")  # shown as hardware: plain text only
# `capacity` never comes from results.json: EXECUTING found no GPU to run the job on.
ExitReason = Literal[
    "completed", "experiment_error", "budget_timeout", "contract_error", "capacity"
]

# A training schedule the paper does not state (A-85, app/verdict/calibration.py): what the
# comparison models show about it. Only "reached" keeps the claims at full scale.
Schedule = Literal["reached", "below", "unknown"]


class ClaimAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True)

    measurements: Measurements
    used_seeds: list[int]


class Analysis(BaseModel):
    model_config = ConfigDict(frozen=True)

    exit_reason: ExitReason
    claims: dict[str, ClaimAnalysis]  # by claim_ref, in the manifest's order; empty on error
    wall_clock_s: float | None = None
    gpu: str | None = None
    problem: str | None = None
    # the manifest's tail the time rule left out (A-46): never run, so never failed
    seeds_not_started: list[int] = []
    # seeds the runner's clock stopped at their deadline (A-65): their claims are REDUCED
    seeds_cut: list[int] = []
    schedule: Schedule | None = None  # None: the paper states it, or there is none

    @property
    def lowered(self) -> bool:
        """Whether a run planned at full scale was judged, in whole or in part, at reduced
        scale: a used seed the runner's clock cut trained less than planned (A-65), or the
        script's own schedule may train too little (A-85)."""
        cut = set(self.seeds_cut) & set(self.used_seeds)
        return bool(cut) or self.schedule in ("below", "unknown")

    @property
    def used_seeds(self) -> list[int]:
        """Every seed that gave at least one claim a usable value (the run's conditions)."""
        return sorted({s for c in self.claims.values() for s in c.used_seeds})


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def _no_constants(name: str) -> float:
    raise ValueError(f"{name} is not a number")


def _contract(problem: str) -> Analysis:
    return Analysis(exit_reason="contract_error", claims={}, problem=problem)


def _seeds_ok(entries: list[dict[str, Any]], allowed: set[int]) -> bool:
    seeds = [e["seed"] for e in entries]
    return len(seeds) == len(set(seeds)) and set(seeds) <= allowed


def _not_started_problem(data: dict[str, Any], manifest: ExecManifest) -> str | None:
    """Only the time rule leaves seeds out: the manifest's tail after the minimum, in a job
    that ended and ran long enough for the rule to fire. The script runs as the runner's user
    and could rewrite the file, so this bounds what a forgery can claim; the verdict itself
    never reads the list (decide() sees per-seed values only)."""
    seeds: list[int] = data.get("seeds_not_started", [])
    if not seeds:
        return None
    if manifest.min_seeds is None or manifest.target_seconds is None:
        return "results.json lists seeds not started without a time target"
    if len(seeds) > len(manifest.seeds) - manifest.min_seeds:
        return "results.json lists more seeds not started than the time rule allows"
    if seeds != manifest.seeds[-len(seeds) :]:
        return "results.json seeds not started are not the tail of the manifest's seeds"
    endings = {"completed", "experiment_error"}
    if manifest.seed_seconds is not None and data.get("seeds_cut"):
        endings.add("budget_timeout")  # a seed killed at its own limit, then the rule (A-65)
    if data["exit_reason"] not in endings:
        return "results.json lists seeds not started in a job that did not end"
    # At the stop, elapsed + 1.25 * longest + 10 > limit, and the longest seed is part of
    # the elapsed time: a shorter job cannot have been stopped by the rule.
    limit = min(manifest.target_seconds, manifest.budget_seconds)
    if data["wall_clock_s"] * (1 + SEED_TIME_FACTOR) + SEED_START_MARGIN_S <= limit:
        return "results.json lists seeds not started in a job too short for the time rule"
    return None


def _cut_problem(
    data: dict[str, Any], manifest: ExecManifest, not_started: list[int]
) -> str | None:
    """Only a manifest with a seed deadline can have cut seeds, and only seeds that ran. A
    forgery could drop the list (as it could forge values); it can never raise the scale."""
    seeds: list[int] = data.get("seeds_cut", [])
    if not seeds:
        return None
    if manifest.seed_seconds is None:
        return "results.json lists seeds cut without a seed deadline"
    if not set(seeds) <= set(manifest.seeds) - set(not_started):
        return "results.json lists seeds cut that did not run"
    return None


def analyze_results(raw: bytes, manifest: ExecManifest) -> Analysis:
    if len(raw) > MAX_RESULTS_BYTES:
        return _contract("results.json is larger than 256 KiB")
    try:
        data: Any = json.loads(raw, parse_constant=_no_constants)
    except (ValueError, RecursionError):
        return _contract("results.json is not valid JSON")
    error = next(iter(_validator().iter_errors(data)), None)
    if error is not None:
        return _contract(f"results.json does not match its schema: {error.message[:200]}")
    for key in ("run_id", "attempt"):
        if data[key] != getattr(manifest, key):
            return _contract(f"results.json {key} does not match the manifest")
    scale = {k: v for k, v in data["scale"].items() if v is not None}
    if scale != manifest.scale.model_dump(exclude_none=True):
        return _contract("results.json scale does not match the manifest")
    if [c["claim_ref"] for c in data["claims"]] != [c.claim_ref for c in manifest.claims]:
        return _contract("results.json claims do not match the manifest")
    not_started: list[int] = data.get("seeds_not_started", [])
    problem = _not_started_problem(data, manifest) or _cut_problem(data, manifest, not_started)
    if problem is not None:
        return _contract(problem)
    cut: list[int] = sorted(data.get("seeds_cut", []))
    allowed = set(manifest.seeds) - set(not_started)  # a seed never started has no value
    claims: dict[str, ClaimAnalysis] = {}
    for spec, entry in zip(manifest.claims, data["claims"], strict=True):
        analysed = _claim(spec, entry, allowed, manifest.scale.full, set(cut))
        if isinstance(analysed, str):
            return _contract(f"results.json claim {spec.claim_ref}: {analysed}")
        claims[spec.claim_ref] = analysed
    return Analysis(
        exit_reason=data["exit_reason"],
        claims=claims,
        wall_clock_s=float(data["wall_clock_s"]),
        gpu=data["gpu"] if _GPU.fullmatch(data["gpu"]) else "unknown",
        seeds_not_started=not_started,
        seeds_cut=cut,
    )


def _claim(
    spec: ClaimSpec, entry: dict[str, Any], allowed: set[int], full: bool, cut: set[int]
) -> ClaimAnalysis | str:
    """One claim's measurements, or what does not match its manifest entry."""
    expected = {
        "claim_type": spec.claim_type.value,
        "metric": spec.metric,
        "metric_key": spec.metric_key,
        "higher_is_better": spec.higher_is_better,
    }
    for key, value in expected.items():
        if entry[key] != value:
            return f"{key} does not match the manifest"
    relative = spec.claim_type is ClaimType.RELATIVE
    baseline = entry["baseline"]
    if relative != isinstance(baseline, dict):
        return "baseline does not match the claim type"
    if relative and (baseline["name"], baseline["key"]) != (spec.baseline_name, spec.baseline_key):
        return "baseline does not match the manifest"
    if not _seeds_ok(entry["per_seed"], allowed) or (
        relative and not _seeds_ok(baseline["per_seed"], allowed)
    ):
        return "seeds are duplicated, not in the manifest or listed as not started"
    try:  # a JSON integer can be too large for a float: the runner never writes one
        values = {
            e["seed"]: float(e["value"])
            for e in entry["per_seed"]
            if e.get("ok") is not False and e["value"] is not None
        }
        base = (
            {e["seed"]: float(e["value"]) for e in baseline["per_seed"] if e["value"] is not None}
            if relative
            else {}
        )
    except OverflowError:
        return "a value is out of range"
    used = sorted(s for s in values if not relative or s in base)
    full = full and not cut & set(used)  # a seed the clock cut trained less than planned
    return ClaimAnalysis(
        measurements=Measurements(
            scale=Scale.FULL if full else Scale.REDUCED,
            per_seed=[values[s] for s in used],
            baseline_per_seed=[base[s] for s in used] if relative else None,
        ),
        used_seeds=used,
    )


def no_results(manifest: ExecManifest, exit_reason: ExitReason) -> Analysis:
    """The exec job ended without a results.json (preempted with no retry, it died before
    writing one, or it never ran for lack of GPU capacity): no seed counts for any claim, and
    the ending explains why (VERDICT adjusts the reason)."""
    scale = Scale.FULL if manifest.scale.full else Scale.REDUCED
    claims = {
        spec.claim_ref: ClaimAnalysis(
            measurements=Measurements(
                scale=scale,
                per_seed=[],
                baseline_per_seed=[] if spec.claim_type is ClaimType.RELATIVE else None,
            ),
            used_seeds=[],
        )
        for spec in manifest.claims
    }
    return Analysis(exit_reason=exit_reason, claims=claims)

"""Deterministic resource names (invariant 9). Bucket and job names can't contain underscores,
so they are always built from the run slug."""

import re

from app.execution.backend import JobKind

MAX_SHARDS = 9  # one digit in the job name
_RUN_ID = re.compile(r"^r_([0-9a-z]{26})$")


def run_slug(run_id: str) -> str:
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        raise ValueError(f"not a run id: {run_id!r}")
    return match.group(1)


def job_name(kind: JobKind, run_id: str, attempt: int, shard: int | None = None) -> str:
    """`p2p-<kind>-<slug>-<attempt>` (attempt is the iteration for smoke jobs), with `-<k>`
    for one of an exec attempt's parallel jobs (A-67)."""
    if attempt < 1:
        raise ValueError("attempt starts at 1")
    if shard is not None and (kind is not JobKind.EXEC or not 1 <= shard <= MAX_SHARDS):
        raise ValueError(f"only an exec job has shards, from 1 to {MAX_SHARDS}")
    suffix = "" if shard is None else f"-{shard}"
    return f"p2p-{kind.value}-{run_slug(run_id)}-{attempt}{suffix}"


def bucket_name(run_id: str) -> str:
    return f"p2p-run-{run_slug(run_id)}"

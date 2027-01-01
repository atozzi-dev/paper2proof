"""One exec attempt's seeds split over parallel Sandboxes (execution-contracts §7.2, A-67).
Pure: EXECUTING keeps the manifests before it submits anything."""

from app.domain.contracts import ExecManifest

MIN_SEED_SECONDS = 60  # schemas/manifest.schema.json seed_seconds (A-65)
SETUP_ALLOWANCE_S = 60  # the runner's setup (extraction, inventory) spends the same budget
SEED_KILL_S = 40  # a killed seed's grace (30 s) and log joins (2 x 5 s), in the runner


def seed_share(budget_s: int, min_seeds: int) -> int:
    """What each of the minimum seeds may use of a job's budget (A-65), so one heavy seed cannot
    spend it all, even if every one is killed at its limit. Never less than a minute, and never
    absent: without it the runner reads no shortened schedule (A-70)."""
    share = (budget_s - SETUP_ALLOWANCE_S) // min_seeds - SEED_KILL_S
    return max(share, MIN_SEED_SECONDS)


def shard_leaf(attempt: int, shard: int | None) -> str:
    """Where a job writes its results, under the run bucket."""
    return f"results/{attempt}" if shard is None else f"results/{attempt}/shard-{shard}"


def shard_manifests(manifest: ExecManifest, n: int) -> list[ExecManifest]:
    """The manifests of the attempt's parallel jobs (job k is the k-th, from 1), or none when
    one job is enough. Round robin: the first seeds, the verdict's minimum, start at once."""
    n = min(n, len(manifest.seeds))
    if n < 2:
        return []
    needed = set(manifest.seeds[: manifest.min_seeds])
    shards = []
    for k in range(1, n + 1):
        seeds = manifest.seeds[k - 1 :: n]
        min_seeds = max(1, len(needed & set(seeds)))
        results = f"/mnt/run/{shard_leaf(manifest.attempt, k)}"
        shard = manifest.model_copy(
            update={
                "seeds": seeds,
                "min_seeds": min_seeds,
                "seed_seconds": seed_share(manifest.budget_seconds, min_seeds),
                "paths": manifest.paths.model_copy(update={"results": results}),
            }
        )
        shards.append(ExecManifest.model_validate(shard.model_dump(by_alias=True)))
    return shards

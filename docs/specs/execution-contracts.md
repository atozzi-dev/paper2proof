# Spec — Execution plane contracts

Source: architecture §7, §8, §9 (v0.2). Normative. Anything marked **[S-n]** depends on a day-1 spike: check `docs/spikes/RESULTS.md` before implementing.

## 1. Two-phase model

| | PROVISION | SMOKE | EXECUTE |
|---|---|---|---|
| Who chooses the commands | Deterministic code only | Coder (LLM), constrained | Runner entrypoint (ours) calling the Coder's script |
| Network | Allowlisted egress via the gateway (`provision` subnet) | **None** (Sandboxes `networking.enabled=false`) | Object Storage + Registry only (`exec` subnet) **[S-5]** |
| Where | Serverless Jobs, CPU: a provision job, then a fetch job (§5) | Token Factory Sandboxes (fallback: Serverless Job CPU in `exec`) | Serverless Job, GPU |
| Secrets | None (optional read-only HF token) | None | None |

## 2. Naming (deterministic, idempotent)

| Resource | Name | Notes |
|---|---|---|
| Run ID | `r_` + ULID, lowercase (e.g. `r_01jb7z…`) | Used in the DB, events and bundles |
| Run slug | `run_slug(run_id)` = the 26-char ULID part, lowercase, no `r_` | **Bucket and job names can't contain underscores**: always build them from the slug |
| Per-run bucket | `p2p-run-<slug>` (34 chars) | **[S-11]** confirm length limits and uniqueness scope |
| Provision job | `p2p-prov-<slug>-<attempt>` | Packages only: the one job that writes `p2p-cache` |
| Fetch job | `p2p-fetch-<slug>-<attempt>` | Repository and datasets; never mounts `p2p-cache` |
| Exec job | `p2p-exec-<slug>-<attempt>` | |
| Parallel exec job (A-67) | `p2p-exec-<slug>-<attempt>-<k>` | `k` from 1, one per slice of the seeds |
| CPU smoke job (fallback) | `p2p-smoke-<slug>-<iteration>` | |

Before creating, call get-by-name. If the resource exists and is not terminal, reuse it. If it's terminal and failed, increment `attempt`.

## 3. Bucket layout (per-run bucket)

```
staging/
  lock.txt                     # uv pip compile output with hashes (full lock, for the bundle)
  overlay.tar.zst              # `uv pip install --target` dir: only packages the runner lacks
  repo.tar.zst                 # official repo, cloned, NOT installed
  repo_files.json              # bounded text snapshot of the clone for the Coder's read_file
  data/<name>.tar.zst          # datasets as archives (never many small files)
  data/smoke.tar.zst           # ≤ 50 MB subset for smoke tests
  packages_report.json         # lock and overlay digests (provision job)
  fetch_report.json            # repository and data digests and metadata (fetch job)
  provision_error.json         # the provisioner's own error message on failure (either job)
  workspace.tar                # the Coder's workspace at `finish` (plain tar, the bytes of the
                               # last passing smoke run): sha256 in the exec manifest
smoke/<iteration>/
  workspace.tar                # the Coder's workspace, sha256 in the injected smoke manifest
  result.json                  # exit code, output tails, metrics, the manifest's nonce
results/<attempt>/
  results.json                 # see schemas/results.schema.json
  live.log                     # flushed every 10 s by the runner
  stdout.log, stderr.log
  env.json                     # python, image digest, GPU name, NVIDIA driver, installed
                               # packages (name==version, overlay first, read before
                               # the experiment runs, cut at 128 KiB with
                               # packages_truncated; code vendored in the repository or
                               # the workspace is not listed)
  seeds/<seed>/metrics.json    # produced by the experiment script
  shard-<k>/                   # seeds in parallel (§7.2): the same files, one set per job
```

Shared cache bucket `p2p-cache` (read-write only for the provision job, never mounted by the
fetch job, read-only for smoke and exec): `overlays/<key>.tar.zst` with key = sha256(install lock
+ cache salt + constraints sha256). A hit is served only when the control plane trusts the digest
(`overlay_digests` table, first writer wins, sent in the manifest as `trusted_overlays`); the
bucket itself is never the authority.

A digest becomes trusted only from the report of a provision job, whose inputs are the package
list and PyPI wheels (installed, never built or run). The repository clone and the parquet
parsing for the smoke subset run later, in the fetch job, which has no cache mount: a dataset or
repository that gets code execution there reaches its own run bucket only, never the cache or the
trust table. The control plane reads `packages_report.json` and records the digest **before** it
submits the fetch job, and no other job of the run is running while the provision job does
(leftover smoke, fetch and exec jobs are stopped first), so nothing untrusted can write that
report. The provision job publishes to the cache from its local archive, never from the run
bucket. Old digests, recorded while one job did both, are dropped (migration 0006).

This holds as long as jobs reach buckets only through their mounts: all jobs share one platform
identity, so a container that could obtain object-storage credentials (to check in S-5/S-11)
could write `p2p-cache` directly. The trust table would still hold (hits are served only for
digests from provision-job reports, checked on local disk), but the cache could be corrupted
(rebuilds, not poisoning). Per-kind job identities are the follow-up.

Every file in this bucket can be written by an earlier smoke job (it mounts the bucket
read-write until S-11 shows a read-only/prefix mount works), so the control plane reads it as
untrusted input and the jobs check digests that travel in their injected manifests.

## 4. Package policy (`app/execution/package_policy.py`)

`validate_packages(requested: list[PackageReq], context: PolicyContext) -> PolicyDecision`, where each package is accepted or rejected with a reason code.

Rules, in order:

1. Name matches PEP 508 name regex; specifier optional; no URLs, no `git+`, no local paths, no `--index-url` (`REJECT_SYNTAX`).
2. Not in `config/allowlist.yaml: packages.denylist` (`REJECT_DENYLIST`).
3. Exists on PyPI (JSON API `https://pypi.org/pypi/<name>/json`, cached 24 h) (`REJECT_NOT_FOUND`), with at least one wheel in some release (`REJECT_NO_WHEEL`: the provisioner never builds an sdist, so a package that ships only sdists, like `lime`, would fail the lock later as a version conflict). Repository requirements are not exempt.
4. **Typosquat check:** if the edit distance (optimal string alignment: Levenshtein where an adjacent swap is one edit) to any name in the file at `packages.popular_list` (top ~500, `config/pypi_top500.txt`) is at most the threshold, and not an exact match, reject (`REJECT_TYPOSQUAT`). The threshold scales with length: 1 when the shorter of the two names has fewer than 5 characters, 2 otherwise (a fixed 2 flags most 2–4 letter names, e.g. `mlx` against `jax`). Packages the official repository declares are exempt (rule 5).
5. Accept if the package appears in the official repo's requirements (`requirements*.txt`, `pyproject.toml`, `setup.cfg`, `environment.yml`), **or** has ≥ `packages.min_releases` releases **and** its first release is older than `packages.min_age_days` (`REJECT_UNPOPULAR` otherwise).
6. At most `packages.max_per_request` (`config/allowlist.yaml`) per request and `per_run.package_requests` (`config/budgets.yaml`) requests per run (`REJECT_QUOTA`).

**CPU substitutes (A-51).** When the active plan runs on CPU, a request without a version
specifier for a name in `config/allowlist.yaml: packages.cpu_substitutes` is replaced, before the
rules above, by its CPU build: the same library under the same import name, without what a CPU
run cannot use (`xgboost` → `xgboost-cpu`, without the GPU build and its NCCL dependency;
`interpret` → `interpret-core`, without the dashboards and notebook extras). The substitute
passes every rule itself. A request with a specifier is kept as asked (the substitute's versions
are not the original's). Each substitution emits a `PACKAGE_SUBSTITUTED` warning; it is not a
deviation from the paper's setup. A Token Factory Sandbox has a small disk: InterpretML's
overlay filled it before the script started (2026-10-30).

The provisioner installs with: `uv pip install --only-binary=:all: --require-hashes -r lock.txt --target <overlay>`. **No sdists, ever.**

## 5. Manifests

PROVISIONING runs two jobs of the provisioner image, one after the other. Each gets its manifest
injected at `/etc/p2p/provision.json` (read-only, ≤ 64 KiB), never written to the bucket, with a
`phase` that selects what it does; a field of the other phase is rejected.

The provision job (`phase: "packages"`, mounts the run bucket and `p2p-cache` read-write) locks,
installs and packs the overlay and writes `lock.txt`, `overlay.tar.zst` and
`packages_report.json`:

```json
{
  "schema": "p2p.provision/v2",
  "phase": "packages",
  "run_id": "r_01jb7z...",
  "packages": ["timm==1.0.9", "einops"],
  "cache_salt": "sha256:<runner>+sha256:<provisioner>+py3.12+x86_64-manylinux_2_28",
  "policy": {"denylist": ["pip", "..."], "popular": ["numpy", "..."]},
  "trusted_overlays": {"<cache key>": "<sha256>"},
  "deadline_unix": 1792000000.0
}
```

`packages_report.json`: `{schema: "p2p.packages-report/v1", run_id, lock_sha256,
overlay_cache_key, overlay_cache_hit, overlay_sha256}`.

The fetch job (`phase: "fetch"`, mounts the run bucket only; it refuses to start when a cache
directory is present) clones the repository and downloads the datasets, and writes
`repo.tar.zst`, `repo_files.json`, `data/*.tar.zst` and `fetch_report.json`:

```json
{
  "schema": "p2p.provision/v2",
  "phase": "fetch",
  "run_id": "r_01jb7z...",
  "repo": {"url": "https://github.com/org/repo", "ref": null},
  "datasets": [{"kind": "hf", "id": "uoft-cs/cifar10", "split": "train", "max_bytes": 2000000000}],
  "smoke_subset": {"dataset": "uoft-cs/cifar10", "rows": 512},
  "hf_token_secret": null,
  "deadline_unix": 1792000000.0
}
```

`datasets` lists at most 3 datasets with at most 2 splits each, one entry per split (A-75). An
entry without a split means `train`, no split is listed twice, and `max_bytes` caps each entry and,
at 20 GiB, all of them together. Each dataset is one archive, `data/<name>.tar.zst`:

| Planned splits of the dataset | Files in the archive, and under `$P2P_DATA_DIR/<name>/` |
|---|---|
| One | the repository's parquet files, at the top |
| Two | a folder per split, `<split>/`, with that split's parquet files |

With several datasets `smoke_subset` has `"all": true` (A-101): the subset is cut from each, its
`rows` are shared between them, its archive has a folder per dataset (`<name>/`), and the report
says `smoke_all: true`. A provisioner from before A-101 ignores the key and cuts the first
dataset's only, so a script that reads two cannot pass a smoke run. Unless the provisioner and
runner-cpu images in use are both listed under `several_datasets` in `config/runner_images.yaml`,
PLANNING keeps the dataset that serves most of the selected claims and leaves the others' claims
out (`ONE_DATASET_PER_RUN`).

The smoke subset has the same folders, with a `smoke.parquet` in each, and `rows` is shared
between them (256 each of 512).
Each dataset has an equal share of the 50 MB. One whose rows take more is cut again, to fewer rows
and never under 16, instead of failing the fetch.

The two splits must be apart, or the test rows would be training rows. Both come from the one
configuration (folder of the repository) that has them, and only from it: `dair-ai/emotion` keeps
every row, the test rows too, in `unsplit/train`. When no configuration or several have both
(folds), PLANNING keeps the training split alone, and the provisioner refuses the pair. The
provisioner also refuses two splits with a file of the same content. The test split is never
fetched without its training split. Two splits are at most 11 GiB together, since a Sandbox takes
an archive up to 12 GiB. At the end of PROVISIONING the archives must be the planned datasets, one
each.

A script that names only one of the two folders is sent back before a smoke run, and again after
each change that leaves it so; sent again unchanged, it goes on. `smoke_result.json` then lists the
dataset in `mixed_splits`, the reviewers are told, and the Limitations say it.

The runner images know nothing of this:
they extract one archive per dataset, as before. The provisioner image must be the one with A-75
before a control plane that plans two splits is deployed.

`fetch_report.json`: `{schema: "p2p.fetch-report/v1", run_id, repo, repo_commit,
requirement_files, repo_files_sha256, repo_sha256, datasets, data_archives, smoke,
dataset_schemas}`.

`dataset_schemas` (A-69, optional) says what each fetched dataset looks like, so the Coder writes
its loader without spending smoke runs to find out:

```json
[{"name": "ylecun__mnist", "files": 1, "rows": 60000, "smoke_rows": 512, "columns_total": 2,
  "columns": [
    {"name": "image", "type": "struct<bytes: binary, path: string>",
     "sample": "{bytes: <349 bytes, PNG 28x28>, path: None}", "smoke_values": null},
    {"name": "label", "type": "int64", "sample": "5", "smoke_values": 10}]}]
```

A dataset fetched in two splits has one entry for each, with the same `name` and a `split` field
(A-75), which the others do not have. `smoke_rows` is null for a dataset the smoke subset was not
cut from; `smoke_values` counts the
distinct values of an integer, boolean or text column in that subset. At most 40 columns are
listed; names, types and samples are shortened to 100, 200 and 120 printable characters. A dataset
that cannot be described is left out: that never fails the job (each is read in a child process
with its own memory and time limits), and all are left out of a report near its size cap. The
Proof Bundle's copy of the report never has this field, because samples quote a row. All of it comes from the dataset's
bytes: the control plane checks every field again and shows it to the Coder as untrusted text.

The control plane validates both reports (strict shape, whitelisted fields) and stores their
union as the `p2p.provision-report/v1` artifact that later steps and the bundle read
(`runs/<run_id>/provision_report.json`, the same fields as before the split). The repository and
the datasets don't change between attempts: an attempt after a `request_packages` call runs a
new provision job and reuses the stored fetch report (the runners check every archive digest).

Both jobs share the 20-minute provisioning budget: `deadline_unix` is 2 minutes before the
watchdog, counted from the provision job's submission (after the gateway is up), and the fetch
job's watchdog is what is left of those 20 minutes; the provisioner exits with its error file at
its deadline. The two jobs mean two cold starts (VM, image pull, mounts) in the same 20 minutes,
not measured yet (S-4/S-12): a fetch job is submitted only with at least 5 minutes left before
the deadline, otherwise the step times out without starting it. `ref: null` means the default
branch. Every resolved dependency (not only the
requested names) passes the denylist and the same typosquat check (§4 rule 4), except packages the runner image
already provides.

When a smoke run's script ends with an error about a call into an installed library (an argument
or a name the library does not have), its stderr ends with up to 5 lines that start with
`p2p-help: ` (A-73): the signature of what was called, the methods that do take the argument, or
the names the module or class has. The runner adds them with an exception hook
(`images/runner/library_help.py`, first on the script's `PYTHONPATH`), in the script's own
process: they are untrusted, like the rest of stderr. The exec job has no such hook, and a runner
from before A-73 adds nothing.

The smoke manifest (`/etc/p2p/smoke.json`, CPU smoke jobs): `{schema: "p2p.smoke/v1", run_id,
iteration, argv, timeout_s (≤ 240), workspace_sha256, nonce, archives[, smoke_folder | smoke_folders]}`. `smoke_folder`
(A-50) is the folder of the dataset the smoke subset was cut from (the provision report's first
`datasets` name, the same name as its archive): the runner extracts the subset there,
`$P2P_DATA_DIR/<smoke_folder>/smoke.parquet`, so a smoke run reads its data through the same path
as the exec job, which never has the subset. Without it (a manifest from before A-50) the subset
goes to `$P2P_DATA_DIR/smoke`. With a subset of several datasets the manifest has `smoke_folders`
instead (2 or 3 names, A-101): the archive holds those folders and is extracted at
`$P2P_DATA_DIR`. The runner echoes the field as `data_folder` (`data_folders`) in `result.json`; when
the control plane sent it and the echo is missing, the runner image predates A-50, or A-101 (it put the subset
in `$P2P_DATA_DIR/smoke`, where no script looks) and the run stops with `INTERNAL_ERROR` instead of
spending its smoke runs. `archives` (also in the exec
manifest) lists the sha256 of the overlay, repo and data archives the runner may extract, taken from
the validated provision report; the runners hash the bytes they read and discard anything that
doesn't match, and never glob `staging/data`. `argv` is
`python <script> --seed 0 --out out --smoke [args]`; args may never set or abbreviate
`--seed`, `--out` or `--smoke` (also `-s`, `-o`, clusters and `@file`), here and in the exec
manifest. A result counts only when the job SUCCEEDED and `result.json` echoes the nonce.

The exec manifest is in `schemas/manifest.schema.json` (`p2p.manifest/v2`, injected with
`--inject-file`, ≤ 64 KiB). One job measures every claim of the plan that the Coder could
measure: `claims` lists 1 to 5 of them, each with its `claim_ref`, `claim_type`, `metric`
(the claim's metric name, for the tolerances), `higher_is_better`, `metric_key` (where the value
is in `metrics.json`) and, for a RELATIVE claim, `baseline_name` and `baseline_key` (both null
for an ABSOLUTE one). `claim_ref` is unique; several claims may read the same key (an ABSOLUTE
claim and a RELATIVE one about the same method).

`seeds` lists up to `per_run.max_seeds` seeds (`config/budgets.yaml`, 10): the Planner's, in its
order, then the smallest unused integers, each from 0 to 2**31 - 1 (what numpy, torch and
`random` all take; the schema, the model and the runner refuse more). `min_seeds` and `target_seconds` (A-46, both or
neither) set the time rule of §7 step 3: `min_seeds` is the verdict's minimum (3, at most
`len(seeds)`), `target_seconds` is `per_run.seed_target_s` (2700: A-105; at most 3600), but at least 100 s before the
end of the budget, or a last seed that starts just in time would be marked as cut. A manifest without them (one
written before A-46) runs every seed within `budget_seconds`, as before, and is written without
the two keys, so a runner image from before A-46 never sees them.

`seed_seconds` (A-65, only with `min_seeds`, 60..3600) gives every seed its own time limit.
EXECUTING always writes it, on GPUs too (A-70), as `(budget_seconds - 60) // min_seeds - 40`
(840 s of 2700 s for three seeds): the 60 s are the runner's setup, the 40 s a killed seed's grace
and log joins, so the minimum seeds fit the budget even if each is killed at its limit. It is never
less than 60 s: in a budget under 400 s or so the minimum seeds fit only if they stop by their
deadline. The runner reads `p2p/schedule_fraction` only with a seed deadline, so without one a
schedule the script reported as shortened was judged at full scale. A manifest from before is written without the key and runs as before.

## 6. Experiment script contract (produced by the Coder)

```
python <entrypoint> --seed <int> --out <dir> [--smoke] [--config <path>]
```

- Writes `<dir>/metrics.json`: a flat object of finite numbers, one key per measured value,
  named by the Coder (e.g. `{"forest/accuracy": 0.97, "logreg/accuracy": 0.91}`). Keys match
  `^[A-Za-z0-9][A-Za-z0-9_./-]{0,63}$`.
- `--smoke` finishes in ≤ 120 s on CPU. Its data is read from the same dataset folder as the
  full run, which in a smoke run holds only the first rows of the plan's first dataset, of each of
  its splits when it has two (the
  plan's other datasets are not mounted); a script never names the smoke subset itself.
- No network. No writes outside `<dir>` and `/tmp`.
- Exit code 0 on success.

`finish(entrypoint, args, expected_outputs, measures, unmeasured, setup)` validates:
- the entrypoint file exists in the workspace and the last smoke run passed with `--smoke` and
  the same args, on the same workspace;
- every claim of the plan appears exactly once, either in `measures`
  (`{claim_id, key, baseline_key, unit}`: `baseline_key` for RELATIVE claims only, `unit` one
  of `fraction`, `percent`, `raw`) or in `unmeasured` (`{claim_id, reason}`, reason ≤ 200
  characters, model text shown as such); at least one claim is measured;
- the smoke `metrics.json` has every declared key, and each value fits its declared unit.
- every condition of `Plan.setup` is declared once and written in the file it cites (§6.1).

The control plane turns `measures` into the manifest's `claims` and keeps the units and the
unmeasured claims in `smoke_result.json`, with `swap_hints`: each time `finish` said a RELATIVE
claim's `key` looked like its baseline (`"<claim_id>: key <key>, baseline_key <key>"`, once per
claim and key; the claim then measures what the last `finish` declared). An unmeasured claim gets an INCONCLUSIVE verdict with
reason `NOT_MEASURED`, decided by code.

**Forced finish (A-77).** The Coder's next call is forced to be `finish` when the script passed its
last smoke run, has not changed since, and either 3 smoke runs passed since the last `finish`
(`"passes"`; not while PyTorch warns that a loss broadcasts) or less than 20% of the run's token or
inference cap is left (`"budget"`). Every check of `finish` applies; a refused one leaves the Coder
free until its next smoke run, and so does a restart of the step. Forced by `"passes"`, a finish
with unmeasured claims is refused. `smoke_result.json` keeps `finish_forced` and `loss_broadcast`,
and the timeline shows the warning `FINISH_FORCED`.

**Names (A-104).** `run_smoke` is refused, and no smoke run is spent, on a script that reads a
name nothing defines, and once in an attempt on a script that has a column's name without all its
spaces (a name may end with one). The Coder is told the line and the name. Columns with such a name are listed to
it in quotes. A script that reads names in ways the code cannot follow (`globals()`, `import *`),
or that cleans the names it reads, is left alone.

**Python's own errors, and a claim too large (A-108).** `run_smoke` is also refused, at no cost, on
a file Python cannot read and on a function that reads a local name on a line above every line
that sets it (never in a loop that sets it, nor where the error is caught). When a smoke run of
several claims ends on memory or on its time limit, the Coder is told to make `--smoke` lighter
and, if one claim's model cannot train here, to measure the others and put that one in `unmeasured`.

**No circles (A-78).** `run_smoke` is refused, and no smoke run is spent, on a workspace that
already failed with the same script and arguments, at any earlier smoke run and not only the last;
the edit that brings it back says so too. A failure with the error (numbers aside) and the line of
an earlier one says which run that was. New packages and the CPU fallback clear this memory. A
workspace that imports no library with automatic gradients and defines a backward pass of its own
is questioned once. After a reviewer's hint (§6.2), the script that had passed runs as soon as 3
smoke runs of the fix in a row failed or wrote no `metrics.json` (refused repeats count), or less
than 20% of the run's token or inference cap is left; a fix that passed has 3 more turns then to
finish. With that little left, the hint is recorded and not sent back. `smoke_result.json` says in
`kept_after` why the kept script ran.

### 6.1 The paper's setup (`Plan.setup`) and the effective scale

`scale: FULL` is a fact code derives, never a label a model writes alone.

- **The plan lists the paper's conditions.** `Plan.setup` holds up to 8 `SetupItem`s: `id`
  (`s1`, `s2`, ... renumbered by code), `name`, `kind` (`NUMBER` or `CHOICE`), `paper` (the
  value as the paper writes it), `planned` (what this run will use; left out when it is the
  paper's value, and filled in by code) and `source_ref`. Only
  what the paper states and what changes the result: training length, model size, data size
  and split, optimizer and learning rate, hyperparameter search, evaluation protocol. Never
  seeds, never the claims' own numbers. Every text field is model text read from the paper:
  untrusted, bounded at 80 characters.
- **The gate fails closed.** A `NUMBER` the paper states in words ("200 epochs") is kept
  as a `CHOICE`; conditions that plan a value other than the paper's are kept first, so
  the cap or a repeated name never drops one; and a listed condition that still cannot
  be kept but planned something else makes the plan `REDUCED` all the same. Every text
  is cleaned (one line, no control or bidi characters) before it is stored, and a record
  list whose ids are not the plan's is not full scale.
- **PLANNING corrects the list** (`app/orchestrator/setup_check.py`): the text is cleaned and
  cut to 80 characters; the kind follows the values (numbers are a `NUMBER`, anything else a
  `CHOICE`, whatever the Planner labelled it); a `CHOICE` whose value normalizes to fewer
  than two characters and a repeated name are dropped; at most 8 are kept, renumbered, and a
  missing `planned` becomes the paper's value. The plan's scale
  becomes `REDUCED` when any item has `planned` different from `paper`, or when no item is
  left (nothing to check full scale against). Code never raises `REDUCED` to `FULL`.
- **Comparison.** `NUMBER`: both parse as numbers (`2e3`, `2,000`) and are equal within
  rounding. `CHOICE`, in the plan: equal after casefolding and keeping letters and digits
  only. Papers state choices in prose ("stratified split, 30% test size") that no text
  comparison can match with code, which is why `planned` is left out when it is the paper's
  value (canary set, 2026-11-13: "GaussianNB" planned for "Gaussian naive Bayes" reduced a
  faithful run).
- **`finish` declares what the script uses**: `setup: [{id, value, where, as_paper}]`, every
  item of the plan exactly once; `where` is a `workspace/<path>` file or a `repo/<path>`
  file of the repository snapshot.
  - `NUMBER`: `value` must be a number written in the cited file as a whole numeric token: a
    text search, a tripwire and not a proof. Code compares it with the paper's value;
    `as_paper` is not read.
  - **Numbers in use (A-76).** In a Python file of the workspace the number must also be a
    literal its code uses: not in a comment or a docstring, and not only given to a name that no
    file of the workspace reads. `finish` says so once per condition; finished again unchanged,
    the record has `matches_paper: false` and `used` says the number was not found in use, so
    the run is judged at reduced scale. Not checked: a file that does not parse, a workspace
    that reads all its names at once (`globals()`, `exec`) or holds over 500,000 characters of
    Python. A constant that is only printed passes.
  - **Learning rate (A-95).** A `NUMBER` condition that names the learning rate must also be one
    that an optimizer of the workspace is given. `rate_check.optimizer_rates` follows `lr=`,
    `learning_rate=`, an optimizer's second argument and parameter groups to their numbers,
    through assignments, parameters, argparse defaults and dictionaries; what it cannot follow
    (an expression, a rate set during the training, `LambdaLR`) is left to the text search.
    `finish` says so once; finished again unchanged, the record has `matches_paper: false` and
    `used` gives both numbers.
  - **Training rows (A-76).** When the plan has one dataset, provisioning counted its rows and a
    `NUMBER` condition names the number of training rows ("training cases", "training data
    size"), a declared value of at least that count is impossible: the test rows come from the
    same split. `finish` says so once; finished again unchanged, the record has `matches_paper:
    false` and `used` gives the declared number and the rows on disk, so the run is judged at
    reduced scale. Rows the paper generates, augments or pre-trains on are not compared. The
    planned value gets no off-plan hint when it is impossible too.
  - **Validation rows (A-85).** When the plan has the training split of one dataset and another
    split of it, and the declared number of training rows is the whole training split, a script
    that sets the size of a validation set (`n_val`, `VALIDATION_FRACTION`, `val_size`) trains on
    fewer. `finish` says so once; finished again unchanged, the record has `matches_paper:
    false`. A tripwire on the names of the script's variables, not a proof.
  - `CHOICE`: `value` says what the script uses and `as_paper` whether that is the paper's
    choice. The declaration decides, as for the metric's unit: code cannot read an optimizer
    or a protocol out of a script.
  - A declaration off the plan (a number different from `planned`, a choice declared not the
    paper's when the plan follows the paper) gets one hint per item and attempt; finishing
    again unchanged accepts it.
- **`smoke_result.json` records it**: `setup` is a list of
  `{id, name, kind, paper, planned, used, where, matches_paper}`, written by code:
  `matches_paper` compares a number's `used` with `paper` (never with `planned`) and is the
  declared `as_paper` for a choice. Each record with `matches_paper: false` also emits a
  `SETUP_DEVIATION` warning.
- **The effective scale** in the exec manifest is
  `full = plan.scale is FULL and len(records) == len(plan.setup) and all(matches_paper)`.
  A plan stored before this rule has no `setup` and keeps its scale.
- **A training schedule we chose (A-85).** `Plan.setup` holds only what the paper states, so a
  guessed schedule is no difference from it. When a Python file of the workspace trains by
  gradients (`backward`, `autograd`, `torch.func`, `optim`, a `Trainer`), `finish` records in
  `smoke_result.json` `unstated_schedule`: which of `training length` and `learning rate` the
  paper does not give with a number (L-BFGS needs no learning rate). `Plan.schedule` says it
  (A-86): the Planner copies the paper's sentence for each, or null, and PLANNING keeps a quote
  only if the text the Planner read has it (letters and digits compared) and it gives a number of
  epochs, iterations or steps (not of a warm-up, a patience or a pre-training), or a number for
  the learning rate itself. The quotes are in `plan.json` only, never in the PLAN_READY event. A
  plan without it, or made without the paper's text, is read by the words of its conditions. If any is missing, ANALYZING
  looks at the comparison models: the baselines of the measured RELATIVE claims whose value the
  paper gives (verdict-engine.md, Baseline calibration). Each is read
  in the unit `finish` declared for it, against a paper value that is in percent when it is above
  1 or the claim's text says so. It shows nothing with fewer than `min_seeds` values, when the
  two units do not fit, or when it is more than `implausible_ratio` times better than the
  paper's. The claims keep full scale only if there is at least one such baseline and every one
  reaches the paper's value; otherwise every claim of the run is
  judged at `REDUCED`, so never NOT_REPRODUCED. Lowering the scale never makes a verdict more
  favourable: a claim that is INCONCLUSIVE at full scale (a method several times off the paper's
  value) stays so, with that reason. `analysis.schedule` says which: `null` (the paper
  gives the schedule, or nothing is trained by gradients), `"reached"`, `"below"` or
  `"unknown"` (no such baseline). The manifest keeps its scale, as for `seeds_cut`. A
  `smoke_result.json` without the field is from before the rule.

### 6.2 Hints on what the script measures (A-74)

**Before the smoke run, the paper's results (A-100).** `paper_numbers.results_in_code` looks for
the values the claims report (the method's and the baseline's, as a fraction or in percent, with
two significant digits or more) among the numbers of the workspace's Python. Two of them that no
setting is likely to equal (three significant digits, or 100,000 and more; not 0.99, multiples of 32
or the usual means of image datasets) are refused until they are gone; any other match is asked
about once. No smoke run is spent.

**At finish, a measure copied from the paper (A-106).** `paper_numbers.copied_measures` refuses,
every time, a declared value that in the smoke run is exactly the paper's (the method's for `key`,
the baseline's for `baseline_key`) and is written as a number in the script: the Coder measures it
or puts the claim in `unmeasured`. In production a baseline was `pbp_rmse = 5.67`, and §6.1 then
read it as a baseline that reaches the paper's value.

**Before the smoke run, a softmax of probabilities (A-91).** `script_checks.softmax_twice` follows
the output of a softmax through the names, calls and returns of one file. When it reaches a softmax
again (divided by a temperature or not), `run_smoke` says so once, and no smoke run is spent: in
production a distilled student was trained on almost uniform targets, and the experiment reviewer
did not see it. A name set in a way the check does not follow is left alone.

**Before the smoke run, one deadline for several trainings (A-88).** In 16 of 17 production
scripts that read `P2P_SEED_DEADLINE`, several models were trained one after another, each with
the seed's whole deadline: the first could take all the time, and in one run the baseline was
never trained (9,000 errors out of 10,000). `script_checks.shared_deadline` follows the deadline
through assignments, returns and calls, and looks for two calls in a row, or one in a loop over
models, of functions that train: they loop, call `fit`, or call one that does, and are given the
deadline or find it by themselves. A share (a product or quotient; `0.9 * left` is only a margin), a function that shares the
time out itself, an evaluation, a loop over epochs or batches and the two sides of an `if` do not
count. `run_smoke` then answers with the way to share the time in proportion to each model's
work, at no smoke run; the same script sent again runs, and a run is told at most 3 times, never
when less than 20% of its budget is left. A check that fails or takes over 10 s is skipped.

A script can pass every check and measure the wrong thing. Each of these stops `finish` once and
never fails a run; finishing again unchanged goes on.

- **Shapes.** `images/runner/library_help.py` watches the first subtraction between a tensor that
  needs a gradient and one that does not, with the same number of rows, where the
  output has one column and the target several ((N, 1) against (N, k)), or one has no column
  axis ((N,) against (N, 1)). Not an (N, k) output minus (N, 1) data, which is how log-softmax
  is written, and never under `torch.jit.trace`. Its `p2p-note: ` line at the
  end of stderr uses the words of PyTorch's own `mse_loss` warning, read by the same check.
- **`dtype == object`** in a file that uses pandas: since pandas 3 it finds no text column.
- **The review** (`app/orchestrator/experiment_review.py`), after every other check has passed:
  `REVIEWER` and `REVIEWER_DEEP` read the script with the claims, the paper's excerpt, the setup
  and the facts of the machine (rows, columns and the only split on disk, library versions).
  The deep reading may think for 32,000 tokens and 90 s; past either it has no answer and the
  other reading stands alone (A-84). It is not asked when it could leave the run under a fifth
  of its output tokens. `REVIEWER` then checks every defect said to invalidate a measured claim, and only those it
  confirms are kept. A review's findings go to the Coder once; the script it then changes is
  reviewed again, and what it finds on other lines goes back too (A-107). A third review reads the last
  changes, and its findings never go back. What a review confirmed and the
  Coder left in (its quoted line is still in the script) is checked again in the next review's
  confirming call (A-83): it stays open unless that call clears it, also when there is no answer.
- **A hint never costs the run.** The script a review held back last is kept: if the Coder
  then fails 3 smoke runs (A-78, "No circles" above), runs out of smoke runs, turns, packages,
  model budget or its model, or finishes measuring nothing, that script runs (the experiment has its own cloud budget check). Two
  exceptions: a package request the Coder makes after a hint drops the kept script, which never
  passed in the new environment; and a later `finish` may leave single claims `unmeasured`.
- **`smoke_result.json` records it**: `review: {answered, findings, hints}`. `findings` are open
  when the script runs (`{claim_ids, where, line, problem, fix}`, `where` written by code, the
  rest model text): a `REVIEW_FINDING` warning each, and a "To check" line in the claim's
  Limitations. `decide()` never sees them. `hints` are what the Coder was told, for the audit.

## 7. Runner entrypoint (`images/runner/entrypoint.py`)

1. Read `/etc/p2p/manifest.json`; validate against the schema; exit 30 on failure.
2. Extract the workspace archive (`paths.workspace`, checked against `workspace_sha256`), `overlay.tar.zst`, `repo.tar.zst` and exactly the `archives.data` entries to local disk under `/work` (not on the mount), hashing the bytes read; nothing else from the bucket is executed or imported.
3. For each seed in `manifest.seeds`, run the script once from the extracted workspace in its own process group within the remaining budget (SIGTERM to the group at the deadline, SIGKILL 30 s later); `seeds/<seed>/` is emptied first, then the script writes `seeds/<seed>/metrics.json`, which is read once for every claim. Until the last seed, `results.json` reports `budget_timeout` (a job stopped from outside never looks completed).
   With `min_seeds` and `target_seconds`, the first `min_seeds` seeds run as above; after them, the next seed starts only if `elapsed + 1.25 × longest seed so far + 10 s ≤ min(target_seconds, budget_seconds)`, `elapsed` counted from the runner's start like the budget. The first seed that does not fit ends the loop: it and every later seed are `seeds_not_started`. The rule reads the clock only, never a metric (verdict-engine.md, "How many seeds"). With `--seeds 0,1,2` (the Proof Bundle's `reproduce.sh`, a replay) exactly those seeds run without the time rule; they must be a prefix of `manifest.seeds` (the judged job ran a prefix: the rule only cuts a tail), and the rest are `seeds_not_started`; any other list is a contract error. `reproduce.sh` passes the flag only for a manifest with the time rule, whose runner image knows it.
4. Aggregate into `results.json` (`p2p.results/v2`): `scale`, `wall_clock_s`, `gpu`, `exit_reason` and one entry per manifest claim, in the manifest's order, with its identifying fields copied from the manifest, `per_seed` and, for a RELATIVE claim, `baseline: {name, key, per_seed}`. Every `per_seed` list holds `{seed, value}` objects so the control plane can align them by seed. A seed whose script failed has `ok: false` and `value: null` for every claim; a seed that ran but wrote no usable value under a claim's key has `ok: false` and `value: null` for that claim only. A seed the budget left unrun (the job stopped) is listed the same way; a seed the time rule left out is not in `per_seed` at all but in `seeds_not_started` (optional, `[]` when absent).
   With `seed_seconds` (A-65, replays too), each seed runs at most `min(seed_seconds, budget left)`; the script's environment has `P2P_SEED_DEADLINE`, a Unix time in whole seconds 60 s before that limit, by which it stops training, evaluates and writes `metrics.json`. A seed killed at its own limit does not end the loop: the next seed starts, unless less than 60 s of the budget is left. A seed is **cut** when it was killed at its limit, when it ran for 75% or more of the time to its deadline (monotonic clock), or when its `metrics.json` does not report `p2p/schedule_fraction` as a number of at least 1 (missing counts as shortened): the script's report can only lower the scale. SMOKE_TESTING's `finish` requires that key in the last smoke run's metrics, and refuses it as a claim's key. `results.json` then lists `seeds_cut` (sorted; written only when the manifest has `seed_seconds`). The smoke runner sets `P2P_SEED_DEADLINE` 30 s before its own timeout, so the smoke run exercises the same code path.
5. Flush `live.log` every 10 s, mirroring the last 200 lines of stdout/stderr.
6. Exit codes: `0` completed · `10` experiment error (a seed's script failed, or wrote no claim's value) · `20` budget timeout · `30` contract error. A claim missing from some seeds of a completed job is that claim's problem only: its verdict sees fewer seeds. Stopping by the time rule is not a timeout: with every other seed done the job exits `0`; `20` stays for a seed cut at the deadline or a seed never reached within the budget.

### 7.1 Trusting `results.json`

`results.json` is written by the same job that runs untrusted code, so the control plane treats it as untrusted input:

- `run_id`, `attempt` and `scale` must equal the stored manifest, and `claims` must list exactly the manifest's claims in the same order, each with the same `claim_ref`, `claim_type`, `metric`, `metric_key`, `higher_is_better` and baseline `name` and `key`; any mismatch → `exit_reason` is overridden to `contract_error` (FSM `CONTRACT_ERROR`).
- In every claim, `per_seed[].seed` values must be unique and a subset of `manifest.seeds`; the same holds for `baseline.per_seed`. `value: null` is allowed only with `ok: false`. A number too large for a float (a JSON integer of hundreds of digits) is a contract error.
- `seeds_not_started` must be a tail of `manifest.seeds` (its last k seeds, in order) with k at most `len(seeds) - min_seeds`, none of them in any `per_seed` list, in a job that ended (`completed` or `experiment_error`; `budget_timeout` too when `seeds_cut` is not empty: a seed killed at its own limit, then the rule) and ran long enough for the rule to fire: `wall_clock_s × 2.25 + 10 > min(target_seconds, budget_seconds)` (at the stop the longest seed is part of the elapsed time). A manifest without `min_seeds` allows only `[]`. Anything else is a contract error. The script runs as the runner's user and could rewrite the file, so these checks bound a forgery rather than rule it out; the verdict never reads the list (only the Limitations wording does), and a script that can forge it can as well forge values.
- The analysis is per claim: `{exit_reason, claims: {claim_ref: {measurements, used_seeds}}, wall_clock_s, gpu, seeds_not_started}`. A RELATIVE claim uses only the seeds where both values are present.
- `seeds_cut` (A-65) must be absent or `[]` unless the manifest has `seed_seconds`, and every seed in it must be in `manifest.seeds` and not in `seeds_not_started`; anything else is a contract error.
- `Measurements.scale` and `higher_is_better` come from the manifest and the stored `Claim`, never from `results.json`, with one exception that can only lower it: a claim with a used seed in `seeds_cut` is measured at REDUCED scale, whatever the manifest says. A script that rewrote the file could drop the list, as it could forge values (see `seeds_not_started` above).

### 7.2 Seeds in parallel (A-67)

With `per_run.cpu_parallel` over 1 (config/budgets.yaml; it ships at 1), a CPU attempt splits
its seeds over that many Sandboxes, never more than it has seeds. A GPU attempt never splits.
With 1, everything below is as in §5-7: one job, the same names and files.

- **Slices.** Job `k` (from 1) of `n` gets `seeds[k-1::n]`, so the first seeds, the ones the
  verdict needs, all start at once. Its manifest is the attempt's with its own `seeds`,
  `min_seeds` (its part of the run's minimum, at least 1), `seed_seconds` (the A-65 share of
  `budget_seconds` for that minimum: 2600 s of 2700 for one seed) and `paths.results`
  (`results/<attempt>/shard-<k>`). `attempt` is the same: the runner needs no change.
- **Records.** `runs/<run_id>/exec_shards_<attempt>.json` keeps every slice's manifest, written
  before the attempt's own `exec_manifest_<attempt>.json` and before any submission. A resumed
  step re-attaches each job by its name. The attempt's manifest lists every seed and is what
  the verdict's conditions show; no job receives it.
- **Endings.** The attempt ends when every job has ended. A job without results (it died, or
  the namespace had no room for it) leaves its seeds without values; the others still count. A
  job past its watchdog, or out of disk, fails the run, as a single job does. An error that
  stops one job's supervision stops the others before the run fails; a cancel the platform
  refuses is tried once more, then left to the reaper (§11). The reaper charges a stopped job's
  whole time, so the part already watched counts twice: the budget errs high. A shutdown leaves
  the jobs running for the resumed step. The exec backend can't change to a GPU in between.
- **Merge (ANALYZING).** Each `results.json` is checked against its own slice's manifest with
  the rules of §7.1, unchanged; one broken contract fails the run, as for a single job. The
  measurements are then joined by seed. `exit_reason` is the worst of the jobs' (contract,
  experiment, budget, capacity, completed) and `wall_clock_s` the longest. The joined
  `p2p.results/v2` document is kept as `runs/<run_id>/merged_results_<attempt>.json`.
- **Money.** Every job reserves its own watchdog in `cloud_usd` and `cpu_instance_minutes`
  before it is created (three jobs of 50 minutes: 150), and pays what it ran.
  `cpu_parallel × cpu_minutes` over `cpu_instance_minutes` is refused at startup. A run whose
  jobs are re-attached after more than one restart may count minutes twice and reach the cap:
  the budget errs high, as for a single job.
- **Planning.** The Planner may use `cpu_parallel × cpu_minutes` in all, no seed over
  `cpu_minutes`, and the threshold that asks for a GPU grows with it.

## 8. Job specs

| Field | Provision | Fetch | Exec | Smoke (fallback) |
|---|---|---|---|---|
| Image | `p2p-provisioner@sha256:…` | `p2p-provisioner@sha256:…` | `p2p-runner@sha256:…` | `p2p-runner-cpu@sha256:…` |
| Platform / preset | `cpu-d3` / `4vcpu-16gb` | `cpu-d3` / `4vcpu-16gb` | `gpu-l40s-a` / `1gpu-8vcpu-32gb` (fallback `gpu-l40s-d` / `1gpu-16vcpu-96gb`) | `cpu-d3` / `4vcpu-16gb` |
| Disk | 50Gi | 50Gi | 100Gi | 30Gi |
| Timeout (platform) | 1h (minimum allowed) | 1h | 1h, or 20 min of queue + the watchdog + 5 min when longer (A-47: a 60-minute GPU budget; to verify with S12, `TIMEOUT=90m`) | 1h |
| Our watchdog | 20 min from submission (provisioner deadline 18 min) | what is left of the provision job's 20 min (same deadline) | `budget_seconds + 300` from the end of the queue | `timeout_s + 300` s from the end of the queue (S12: 218 s from create to start) |
| Queue cap | none (the watchdog covers it) | none | 20 min (`QUEUE_CAP_S`); with `auto`, what is left of `gpu_wait_s` | 10 min |
| Subnet | `provision` | `provision` | `exec` | `exec` |
| Volumes | `p2p-run-…:/mnt/run:rw`, `p2p-cache:/mnt/cache:rw` | `p2p-run-…:/mnt/run:rw` only | `p2p-run-…:/mnt/run:rw`, `p2p-cache:/mnt/cache:ro` | same as exec |
| Preemptible | no | no | yes in dev/eval, **no** for demo recordings (`P2P_GPU_PREEMPTIBLE`) | no |
| Restart policy | `never` | `never` | `never` | `never` |

Retries are decided by the orchestrator, never by the platform.

**Queue and watchdog** (`app/orchestrator/steps/jobs.py::run_job`). The platform accepts a job
and may keep it in `PROVISIONING` (our `PENDING`) for a long time with no error: S4 waited about
16 minutes for an L40S. So the exec and smoke watchdogs count from the job's first state after
the queue (`STARTING`, `RUNNING` or terminal). That time is taken conservatively as the last poll
that still saw `PENDING`. When the job leaves the queue, the `jobs` row is marked `ACTIVE` and its
deadline moves to that time plus `watchdog_s`. Until then the row's deadline is submission plus
queue cap plus watchdog, so the reaper never cancels a job that is legitimately queued. A job
still `PENDING` at its queue cap is cancelled:
- an exec job ends its attempt like a refused creation (`NO_GPU_CAPACITY` warning, `exit_reason:
  "capacity"`, `INCONCLUSIVE/CAPACITY`). Its deterministic name is taken by then, so no other
  placement is tried;
- a smoke job makes the job smoke executor unavailable.

After that cancel, `run_job` polls until the job is terminal, for up to 5 minutes. The job may
have started between the last poll and the cancel. If it never stops, the outcome says so
(`stopped: false`) and the `jobs` row is left unsettled, so the reaper cancels and charges it.
An on-demand retry cancelled at its queue cap means attempt 1 is never read, stopped or not:
it may have run, and written to the bucket, between the last poll and the cancel. The attempt
ends with no results (`INCONCLUSIVE/BUDGET`).

Jobs that bake a deadline into themselves (provision, fetch) pass it as `started`, and their
watchdog counts from there as before.
- **GPU minutes** count from the end-of-queue time, or from the first `UNKNOWN` after the queue,
  since it may be running.
- **Cloud USD** counts from submission. Nobody has checked yet whether Billing charges
  PROVISIONING time, so the budget errs high, and the USD reservation covers the queue cap plus
  the watchdog.
- **Resuming after a restart**: the step charges both from submission. Unless the row is
  `ACTIVE`, the watchdog also counts from submission, because the job may have left the queue
  during the gap; the row is then marked `ACTIVE` with that deadline. Queue cap plus the longest exec watchdog (20 + 35 min) stays
under the platform's 1 h timeout, which may count the queue.

**Status outages.** Polling can fail for two different reasons.
- **An outage of the status API** (`JobStatusUnavailable` from the backend for UNAVAILABLE,
  DEADLINE_EXCEEDED, INTERNAL, UNKNOWN, RESOURCE_EXHAUSTED or ABORTED, plus timeouts and
  connection errors) that still fails after its retries is never a reason to cancel. A poll
  makes 4 attempts with 14 s of backoff between them, plus each request's own timeout.
  - It counts as `UNKNOWN` for billing (errs high), and the loop goes on.
  - While polls fail, the queue cap does not apply: a job never seen out of the queue is
    cancelled only at its latest possible deadline (submission + queue cap + watchdog).
  - A job first seen out of the queue after an outage gets its watchdog from then, but never
    past that deadline.
  - A cancel sent while polls fail, or a cancel that fails in the outage (it is tried once
    more), goes through the same stop wait as a queue timeout. That wait is bounded by wall
    time, 5 minutes. The row is left to the reaper when the job is not seen to stop.
  - When an outage hid when a new job started, its GPU time is capped at its watchdog plus one
    poll and the stop wait, because its runner stops itself within the watchdog. A job that was
    watched is billed in full.
- **Any other error** (permission, a handle naming another job, a bug) fails the step at once,
  as before.

`DELETING` maps to `CANCELLED`: a job being deleted is assumed to run no more [S-4, verify], so it
neither keeps the gateway up nor is cancelled again by the reaper. Today the only delete is of a
job left by a refused creation, which never ran.

**No GPU capacity** (architecture §15). `submit()` raises `CapacityError` when the platform refuses
to create the job for lack of capacity (gRPC `RESOURCE_EXHAUSTED` on create, or a create operation
that ends with it: GPU quota used up, "not enough resources"); no job exists afterwards and the
refused creation costs nothing (the reservation is released at 0). EXECUTING then retries the same
attempt (same job name) on `gpu-l40s-a` after 2 minutes, up to 3 times, then once on
`gpu-l40s-d` / `1gpu-16vcpu-96gb` (same preemptibility, priced from `config/pricing.yaml`). Each
retry emits a `NO_GPU_CAPACITY` warning. The fallback platform is kept in
`runs/<run_id>/exec_platform_<attempt>.json` before that submission, so a resumed step re-attaches
to the job where it was created. When neither platform has capacity, the attempt ends without a
job: `execution_<attempt>.json` has `results_key: null`, `exit_reason: "capacity"` and VERDICT
reports `INCONCLUSIVE/CAPACITY` (an on-demand retry after a preemption that finds no capacity keeps
the first attempt's outcome instead). A run cancelled during the 2-minute waits stops there.
`CapacityError` from any other job (provision, fetch, smoke) fails the run with `CAPACITY`.

**Quota used up** (S5/S6: `compute.instance.non-gpu.vcpu` was 0). Not every `RESOURCE_EXHAUSTED`
is capacity. `submit()` raises `QuotaExceeded` instead of `CapacityError` only when the refusal
names a non-GPU quota whose limit is 0. Non-GPU means a name with a `non-gpu`, `disk` or
`filesystem` part, or `compute.instance.count`. Such a quota can't hold any job until an operator
raises it. `requested` is never compared: whether it includes what is already in use is not
known [S-4]. In that case:
- no job is left behind, as with `CapacityError`;
- nothing retries it: waiting or another GPU platform never helps;
- the run fails with `CAPACITY` and a message naming the quota ("an operator must raise it");
- the log entry is an alert;
- the refused creation costs nothing.

Where the quota is read from:
- a request error: its structured `QuotaFailure` violations (`quota`, `limit`, `requested`);
- a failed create operation, which carries no parsed service errors: the first KiB of its
  message, only in the form `<service>.<name> (limit N, requested M)`, with `<service>` one of
  compute, storage, vpc, ai, mk8s or registry.

Only names matching `[a-z0-9][a-z0-9._-]{0,99}` reach the message, at most 5 of them. Everything
else stays `CapacityError`, as above:
- any other quota name, GPUs included (a GPU quota at 0 on one platform may leave the
  fallback platform);
- a nonzero limit: the quota may be only full right now (other runs, the gateway or the
  endpoint use it);
- a limit that is not plain ASCII digits;
- `not_enough_resources` or `too_many_requests` in the error;
- a message that names no quota in that form.

**GPU when needed (A-47, `P2P_EXEC_BACKEND=auto`).** PLANNING sets each run's target in
`plan.json` (`PlanArtifact`): `cpu` (a Sandboxes exec job, `budget_seconds` at most
`cpu_minutes × 60`) or `gpu` (the GPU job above, `budget_seconds` at most 3600, the manifest's
upper bound), with the CPU plan as `cpu_plan`. A GPU target's exec job has `gpu_wait_s` (600 s),
counted from its first creation and kept in `runs/<run_id>/gpu_window.json`, to leave the
platform's queue (PROVISIONING; a re-attached job after a restart counts from its first
creation too). A job seen out of the queue, pulling its image or running, is kept: its own
watchdog bounds it, so a slow pull is never read as no GPU. Whatever keeps it from leaving the
queue falls back to the CPU plan: no capacity on either platform, still queued at the end of
the window, `QuotaExceeded`, a creation the platform finished unsuccessfully or refused outright
(`JobCreateFailed`: S5's `code=13`, an invalid argument, not found, permission denied, a failed
precondition), a job that ends `FAILED` or `CANCELLED` without ever leaving the queue and with no
results, or the daily `cloud_usd` cap refusing it. An error while polling, or a creation that
may have made a job, fails the run as before; the kill switch stops it as usual. Before the fallback every
`p2p-exec-<slug>-*` job is stopped; then `runs/<run_id>/gpu_fallback.json` (`GpuFallback`: the
reason, the message shown, the attempt) is written once, a `NO_GPU_FALLBACK_CPU` warning is
emitted (an alert log for a platform error), and the run goes back to PROVISIONING and
SMOKE_TESTING on the CPU plan. Its exec job is attempt 3 (`p2p-exec-<slug>-3`), on Sandboxes,
never preemptible. A GPU job that ran and then failed (a CUDA OOM, say) is the experiment's
result, as before: no fallback.

## 9. Interfaces

```python
# app/execution/backend.py
class JobKind(StrEnum): PROVISION = "prov"; FETCH = "fetch"; EXEC = "exec"; SMOKE = "smoke"

class JobSpec(BaseModel):
    name: str
    kind: JobKind
    image_digest_ref: str            # registry/path@sha256:...
    platform: str
    preset: str
    disk_gib: int
    subnet_id: str
    volumes: list[VolumeMount]
    inject_files: dict[str, bytes]   # container path -> content (each ≤ 64 KiB)
    env: dict[str, str]              # never secrets
    preemptible: bool
    watchdog_s: int

class JobState(StrEnum): PENDING; STARTING; RUNNING; SUCCEEDED; FAILED; CANCELLED; UNKNOWN

class JobHandle(BaseModel): name: str; nebius_id: str

class CapacityError(Exception): ...  # submit(): no capacity, the job was not created

class JobBackend(Protocol):
    async def ensure_run_bucket(self, run_id: str) -> str: ...
    async def delete_run_bucket(self, run_id: str) -> None: ...
    async def submit(self, spec: JobSpec) -> JobHandle: ...           # get-by-name first; CapacityError
    async def status(self, handle: JobHandle) -> JobState: ...
    async def cancel(self, handle: JobHandle) -> None: ...
    async def ensure_gateway_up(self) -> None: ...                    # start VM if stopped, wait ready
    async def gateway_idle_check(self, idle_minutes: int = 30) -> bool: ...           # True when it stopped the VM
    async def list_jobs(self, prefix: str) -> list[tuple[JobHandle, JobState, datetime]]: ...  # for the reaper
    async def list_run_buckets(self) -> list[tuple[str, datetime]]: ...  # p2p-run-* (name, created_at), for the reaper

# app/execution/smoke.py
class SmokeResult(BaseModel):
    exit_code: int; stdout: str; stderr: str; duration_s: float
    metrics: dict[str, float] | None

class SmokeExecutor(Protocol):
    async def prepare(self, run_id: str, files: dict[str, bytes]) -> str: ...   # returns env/checkpoint id
    async def run(self, env_id: str, argv: list[str], files: dict[str, bytes], timeout_s: int) -> SmokeResult: ...
    async def run_branches(self, env_id: str, variants: list[dict[str, bytes]], argv: list[str], timeout_s: int) -> list[SmokeResult]: ...
```

Implementations: `NebiusJobBackend`, `FakeJobBackend`, `HybridJobBackend` and `SandboxesJobBackend` (smoke and exec jobs in Sandboxes, `docs/specs/hybrid-deploy.md`); `SandboxesSmokeExecutor`, `JobSmokeExecutor`, `LocalTrustedExecutor` (dev + canary allowlist only), `FakeSmokeExecutor`.

## 10. Sandboxes flow **[S-3]**

1. Once per image version: import `p2p-runner-cpu@sha256:…` from the registry; store the image UUID in `config/sandbox_images.yaml`.
2. `prepare`: upload overlay, workspace and smoke data; run `/opt/p2p/extract.sh` **with save** and networking disabled; keep the returned image UUID as the checkpoint.
3. `run`: start from the checkpoint, inject the current workspace files, networking disabled, discard changes; capture stdout, stderr and `metrics.json` (cat it at the end of the command).
4. `run_branches`: same as `run`, concurrently, one per variant (max 2).

Base URL: `https://api.tokenfactory.nebius.com/sandboxes`, headers `Authorization: Bearer <NEBIUS_API_KEY>` and `Project: <TF_PROJECT_ID>`. Check the effective limits with `GET /v1/whoami` at startup and log them.

## 11. Reaper (every 5 min)

- Cancel `p2p-*` jobs running longer than `watchdog_s + 600`. The deadline is the `jobs` row's
  (first submission + queue cap + `watchdog_s`, moved to end of queue + `watchdog_s` once the
  row is `ACTIVE`, see §8); a job with no row (submitted before a crash, never recorded)
  gets the fallback watchdog of 45 min (architecture §7). A job whose run is terminal or unknown
  has nobody watching it and is cancelled at once (it still mounts the run bucket read-write).
- Delete `p2p-run-*` buckets older than 24 h whose run is terminal and whose bundle exists
  (`bundles/<run_id>/proof-bundle.tar.gz`), and only when none of the run's jobs is still running.
  Without a bundle the bucket of a failed, cancelled or over-budget run is deleted after 7 days;
  the one of a completed run is kept (its bundle is missing, which should not happen).
- Keep the package cache of this host (hybrid deploy) under 3 GB: the overlays unused for longest
  go first, and never while a provision job runs. A deleted overlay is rebuilt when needed.
- Ledger gaps: a `jobs` row that was never settled (the control plane died while watching it) and
  whose run is terminal is charged once its job is terminal, from its first submission to now
  (capped at the 1 h platform timeout) at the kind's on-demand rate, then marked settled. At
  worst this counts the watched part twice, never zero.
- Stop the gateway if idle for 30 min and no run is in PROVISIONING, SMOKE_TESTING or EXECUTING
  (SMOKE_TESTING too: a fallback smoke job runs in the `exec` subnet routed to the gateway).
  "Idle" = no non-terminal `p2p-*` job and no `ensure_gateway_up` for `idle_minutes`.
- Emit the metric `p2p_reaper_actions_total{action}`; any job cancellation by the reaper is also an alert.

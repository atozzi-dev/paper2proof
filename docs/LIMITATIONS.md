# Limitations and known failure cases

Paper2Proof re-runs one experiment under stated conditions and reports what it measured. A
verdict is a statement about those conditions, never about the paper's honesty. This page lists
what the system cannot do, where it can be wrong, and how each case shows up in a run.

## What a verdict means

- **"Not reproduced under our conditions"** is only possible at full scale. It needs the whole
  confidence interval to fall outside the tolerance band: the larger of 2% of the claimed
  value, the claim's own reported std (×2) and a per-metric absolute tolerance
  (`config/verdict.yaml`). A run with fewer than 3 usable seeds is always **Inconclusive**.
- **A measured value several times off the paper's** (more than twice, either way, same
  sign) is **Inconclusive** (`IMPLAUSIBLE_GAP`) instead of "not reproduced". A wrong claim is
  typically off by a few to tens of percent; a gap that large more likely means broken
  training, a stand-in for the paper's method or data, or a unit mismatch (a count against a
  rate, a fraction against a percent).
  - For an **absolute** claim the paper's number is compared with the measured mean.
  - For a **relative** claim ("A beats B"), the rule applies when the paper also states the
    method's own value and the experiment ran at full scale: a measured method value more than
    twice away from it makes the run Inconclusive, whatever the measured difference says. The
    experiment is then not the paper's setup. A factor of about 100 is not counted as a gap
    (a fraction against a percent). Without the method's own value in the paper, a relative
    claim is decided on the difference alone.
  - A measured value far *better* than the paper's absolute value is still reported as
    Reproduced, and a mismatch whose numbers happen to be close is not caught; nor is a
    measured value of zero or of the opposite sign (an accuracy of 0, a negative R²).
- **A method exactly equal to its baseline at every seed** is **Inconclusive**
  (`IDENTICAL_VALUES`), unless the paper claims a tie: two trained models never agree to the
  last digit, so the script compared a model with itself or measured nothing.
- **A claim that the method is worse than its baseline** is judged in that direction. If we
  measure the method better instead, the verdict is **Inconclusive** (`BETTER_THAN_CLAIMED`),
  never an accusation. A method our script implements badly is worse too, so such a claim can
  be reproduced for the wrong reason.
- **Reduced scale.** Most papers train longer than a 50-minute budget allows, so most runs
  are at reduced scale. A relative claim ("A beats B by 1.7 points") can then be
  *Reproduced at reduced scale*. An absolute number ("94.1% top-1") cannot: it is
  **Inconclusive** (`REDUCED_SCALE_ABSOLUTE`), and the measured values are shown for reference.
  A trend that reverses at reduced scale is also Inconclusive, never "not reproduced".
- **The verdict is decided by a pure function** of the claim, the measurements and the config
  (`app/verdict/engine.py`). Language models write the explanation only, from facts written by
  code. An explanation that names a different verdict is discarded and replaced by a template.

## Where a run can be wrong

- **Claim extraction.** The Reader model picks the claims and their numbers from the paper text.
  Each claim carries its source (table or section) so it can be checked. PDF-only papers rely on
  the Vision model to read tables, and a page it cannot read is skipped with a
  `VISION_PAGE_SKIPPED` warning.
- **The experiment is re-implemented.** The Coder writes the experiment from the paper (and the
  official repository when one is found). It can differ from the authors' setup. The planner's
  deviations (smaller model, fewer epochs, another dataset split) are listed under
  *Limitations* on every verdict.
- **Stand-ins.** A script that says it uses a proxy, a stand-in, a placeholder or dummy data
  for the paper's method or data cannot finish until it changes (`STAND_IN_FLAGGED`), and the
  run's Limitations name the line. This is a tripwire on the script's own words, not a proof: a
  stand-in that nothing in the script admits to is not caught by it, only by the implausibility
  rule above when its numbers are far enough off.
- **The paper's results in the script.** A script whose code holds two of the values the claims
  report is never run (`PAPER_RESULTS_IN_SCRIPT`), when both have at least three significant
  digits or are 100,000 or more; other matches, which may be settings, are asked about once. In October 2026 a script added noise to the paper's two numbers and wrote them as
  measured. Results computed from other numbers, or written in a text, are not seen by this.
- **The review of the script is a hint, not a gate.** Before the run another model reads the
  script and says where it may measure the wrong thing. The Coder sees this once, and has three
  smoke runs to fix it: after that the script runs as it was, even when the hint was right. When
  the Coder fixes only some points, the others are checked again on the new script, as long as the
  line they quote is still there. What is still open is listed under *Limitations* as "To check", and never changes the verdict. In our trial
  (17 scripts from 5 papers, `docs/spikes/RESULTS.md` S16) it found the defect in 8 of 9 wrong
  scripts and raised a false alarm on 4 of 6 right ones, so "To check" may be wrong and an empty
  list proves nothing.
- **The fidelity check is a tripwire, not a proof.** A run is at full scale only when every
  condition the Planner listed from the paper matches what the Coder declared its script
  uses (`docs/specs/execution-contracts.md` §6.1). That check has known holes:
  - a number passes when the script's code reads it anywhere, even only to print it (one that is
    only in a comment, or in a constant nobody reads, makes the run reduced scale);
  - the number of training rows is compared with the rows really on disk only when the plan has
    one dataset; a run that did use every row (test data of the repository's own, or a result
    with no held-out rows) is still judged at reduced scale;
  - a learning rate must also be one that an optimizer is given, when the code can be followed to
    a number; a rate computed, or changed during the training, is not followed;
  - a choice (an optimizer, a tuning protocol, a preprocessing step) counts by the Coder's own
    declaration, because papers state choices in words that code cannot match with a script;
  - a condition the Planner does not list is not checked, and at most 8 are listed;
  - when no listed condition gives the training length or the learning rate, we chose them: the
    run is at full scale only if its comparison models reach the values the paper gives for them.
    Without such a value an absolute claim ends *Inconclusive* even when our number matches the
    paper's. A comparison model that needs no training can pass this while the method is trained
    too little. Training is seen in the script's own files only: not inside a library
    (scikit-learn's neural networks) or the paper's repository;
  - a validation set taken from the declared training rows is seen only by the names of the
    script's variables;
  - the right setup with a wrong implementation of the method is not caught: from the numbers
    alone it looks like a wrong claim. The code is in the Proof Bundle for that reason.

  It errs on the careful side: a paraphrase the comparison does not recognize, or a plan that
  lists nothing, makes the run reduced scale, where an absolute claim ends *Inconclusive*.
- **Baseline calibration.** For a relative claim whose paper gives the method's value and the
  gain, the paper's baseline is derived from the two. A baseline measured worse than it stops
  an accusation (`BASELINE_MISMATCH`) and nothing else: the derived number is wrong whenever
  one of the paper's two numbers is, so it never takes a *Reproduced* away.
  A claimed tie is the exception: its baseline is the value the paper states, not a derived one.
- **Smoke runs.** The Coder has at most 14 smoke runs to get a passing script, and is told how
  many it has left after each one. After three passing smoke runs, or with a passing one and
  less than 20% of the run's model budget left, it is told to finish with the script as it is
  (`FINISH_FORCED` in the timeline). The checks of `finish` still apply, and one that refuses
  lets it go on; otherwise a mistake it was still looking for stays in, and only the script's
  review may point at it. A
  run that never gets a passing smoke run fails
  (`SMOKE_EXHAUSTED`) without a verdict. A script that already failed is refused when it comes
  back, but a Coder that cannot solve a problem still fails. A script that starts processes or runs other files is
  refused before it spends a smoke run, and so is one that looks for a dataset's parquet files
  with a non-recursive pattern: Hugging Face keeps them in subfolders, and smoke runs only see
  a small subset, so that mistake would show only in the experiment.
- **Extra options on generated data.** When the script calls a scikit-learn data generator
  (`make_classification`, `make_moons`, ...) with an option away from the library's default
  that neither the paper nor the claim gives, `finish` names it once and asks the Coder to
  remove it: an extra option changes the paper's data. The Coder can confirm it by finishing
  again unchanged, and the check reads names and numbers, not prose: an option the paper
  describes only in words can be flagged, and a changed option written elsewhere (a variable,
  another function) is not seen.
- **Percent vs fraction.** The Coder declares the metric's unit (`fraction`, `percent` or
  `raw`), and the smoke run checks it. For values between 0 and 1 both units fit, so the
  declaration alone decides, with one exception: values declared in percent that are all at most
  1, where the paper's are far larger, are asked about once, and are never compared with the
  paper (*Inconclusive*, `IMPLAUSIBLE_GAP`). Any conversion is printed as a "Scale:" line and recorded in
  `verdict.json` (`docs/specs/verdict-engine.md`).
- **Repository discovery.** The official repository is found in the paper, on Hugging Face, or by
  web search ranked by a model. A repository found by search is marked `official: false`, and
  discovery can degrade (`DISCOVERY_DEGRADED`) when a provider is unavailable. When the authors'
  PyPI package links to the discovered repository and is a known popular package, it is added
  to the plan, even when the repository was found by search. An unknown package is not added on
  the strength of that link, since a PyPI page's links are self-declared.

## What the system does not support

- Input is an **arXiv ID only**: no URLs, no PDF uploads, no other preprint servers.
- **Datasets** come with scikit-learn, are generated in the script, or are Hugging Face parquet
  files, with a size cap. The experiment runs offline, so nothing else can be downloaded. A plan
  that needs other data is re-planned once; then the claims on that data leave it
  (`CLAIM_WITHOUT_DATA`), and a run with no claim left ends before anything is run.
  - Before it plans, the Planner sees the datasets Hugging Face has **under the names the claims
    give**. Such a copy is published by anyone: code checks that it can be fetched and compares
    its rows with the size the paper states as N. Nothing proves it is the paper's data, and the
    plan's notes say so.
  - A claim of the paper that was not selected may be tested in place of one without data. The
    plan's notes and a warning name both.
  - Until both images in use put every dataset in a smoke run (`several_datasets` in
    `config/runner_images.yaml`), a run uses **one dataset**. The claims on the others, and those
    that need two, are left out; a warning names them and the datasets (`ONE_DATASET_PER_RUN`).
  - A plan has **at most two splits of a dataset**, usually the training and the test split,
    each fetched into its own folder. Validation rows come out of the training split. The
    Planner decides which splits to list. When it lists one and the paper evaluates on another,
    or the other cannot be fetched, the Coder holds out part of the fetched one, and the result
    is a measurement on that held-out part. A dataset that code adds to the plan because a claim
    names it comes with its training split only.
  - Two splits are fetched only when one configuration of the dataset has both. Otherwise (folds,
    or several configurations) the training split is fetched alone, from every configuration.
  - A script that names only one of the two folders is sent back before a smoke run, and the
    result says so if it runs all the same. That check reads the script's text: it cannot prove
    that no test row was trained on. Rows that a dataset's own authors put in both splits are not
    looked for either.
  - A few well-known datasets map to fixed public parquet copies, added with their training and
    test splits when a claim names one and the plan lists no data for it (SST-2 with its
    validation split: its public test labels are blank). **Adult** maps to
    `AiresPucrs/adult-census-income` on Hugging Face: 32,561 rows, the UCI training portion
    only, so a paper's test-set number is compared with a held-out part of the training data.
    It is a copy in a personal account, fetched at its latest revision (the provisioner pins
    no revision): its owner could change the rows, and with them a verdict. Only parquet files
    are fetched and no dataset code runs.
- **Packages** pass a policy decided by code: plain names only, a denylist, typosquat checks,
  a minimum release history, at most 5 per request and 2 requests per run. Installs are wheels
  only and hash-locked: a package that publishes only a source distribution is refused at
  planning, and nothing is built from source. A planned package that fails the policy is
  dropped with a `PACKAGE_REJECTED` warning and the experiment is written without it; a package
  the Coder asks for later that fails the policy ends the run. A planned version that is not a
  plain specifier (`0.7.3`, `latest`) is dropped, and the package is judged and installed at
  its newest compatible version.
- **CPU only in the live service.** Experiments run in a Nebius Token Factory Sandbox with
  4 vCPUs and about 4 GB of memory, for at most 50 minutes, with $1 of inference. Every
  experiment gets the whole 50 minutes, whatever the plan estimated; one that needs longer for
  its seeds ends Inconclusive (`BUDGET`). Anything that needs a GPU (deep-network training, LLM
  papers) runs only at a much reduced scale, or ends Inconclusive. A sandbox also has a fixed
  disk: a plan whose packages, repository and data do not fit (InterpretML with `interpret`,
  LightGBM and XGBoost) fails its smoke runs and ends `SMOKE_EXHAUSTED`. The GPU path (one
  NVIDIA L40S per run, as a Nebius AI Cloud job) is implemented and tested but not used in
  production: see
  [specs/hybrid-deploy.md](specs/hybrid-deploy.md). Every verdict lists the hardware it ran on.
- **Capacity.** With no capacity available for the experiment (the platform refuses, or the job
  is still queued after 20 minutes) the run ends **Inconclusive (capacity)**. A used-up project
  quota ends the run with a message naming the quota.

## Known failure cases on real papers

Our real-paper evaluation set (`eval/set_b.yaml`) shows where runs stop before a verdict. The
README has the latest numbers. Fixed in code over our rounds:

- **The same dataset planned twice** ended in a contract error. A plan now keeps each
  split once, and two splits of a dataset go into one archive.
- **A planned package with no wheel** made provisioning fail. Such a package is now refused at
  planning.
- **A dataset that was not available offline** (Adult) left the Coder without data. Adult now
  maps to a public Hugging Face copy; other data with no parquet copy still ends as
  `DATASET_UNAVAILABLE`.
- **The Coder ran out of smoke runs.** It now sees how many it has left, but a hard enough setup
  can still exhaust them.
- **A stand-in function** measured in place of the paper's gave a *Reproduced* relative claim.
  The relative implausibility rule above now makes such a run Inconclusive when the paper states
  the method's own value; a stand-in whose numbers happen to be close is still not caught.
- **A parquet glob that missed the data** (the files sit in `data/`) failed only in the
  experiment. Such a glob is now refused before a smoke run.
- **A planned version the policy could not parse** made it refuse the authors' package. The
  package is now judged without that version.

Still open in the latest round:

- **A sandbox's disk** can be too small for a heavy stack (InterpretML: `interpret`, LightGBM,
  XGBoost, the repository and the data), and no smoke run can start.
- **The Coder's own bugs**: on NAU it found no passing smoke run within 8, and on Distillation
  the full run read the smoke-test data, which exists only in smoke runs.
- **CPU and little time** (30 minutes then, 50 now): deep networks (Distillation, KAN) train far less than in the paper,
  so their numbers land far from it and the verdict is *Inconclusive*.

## Security boundaries

- Paper text, repository files and model output are untrusted, and are wrapped as untrusted
  data before they enter a prompt. Code written by a model or taken from the paper's repository
  runs only in Token Factory Sandboxes: a fresh microVM per run, networking disabled, no
  credentials, inputs mounted read-only, an unprivileged user, capped time. These layers reduce
  risk; they are not a proof that a malicious paper cannot misbehave inside its own sandbox.
- **Provisioning runs on the control-plane host.** The provisioner image (our code) fetches
  wheels, the repository and parquet files in a local container: unprivileged, no capabilities,
  read-only root, capped memory and processes. It never imports the wheels or runs the
  repository, but it does parse those untrusted bytes, and the container shares the host's
  kernel: a container escape there would reach the host and its keys. Its network reaches the
  public internet only (private ranges, the host and the metadata service are dropped), so,
  unlike the designed egress gateway, egress is not an allowlist. The package policy, the hash
  lock, wheels only and parquet only limit what it fetches.
- Runs are private by default. The public gallery is curated by hand, and a run can be taken down
  on request (`docs/OPERATIONS.md`).

## Assumptions still to verify on the platform

- Sandboxes time is priced like a CPU instance (`config/pricing.yaml`) as an estimate, to
  reconcile with the invoice.
- For the GPU path (not used in production): whether time spent waiting in PROVISIONING is
  billed (cloud cost counts from submission until it is confirmed), whether a job in `DELETING`
  can still write, and whether a quota error's `requested` field includes current usage (only a
  quota with limit 0 is treated as final).

## Accessibility

The web UI uses semantic HTML: labelled form controls, tables with captions and header cells,
and live status regions for the run timeline. Charts and the architecture diagram have text
alternatives. Focus is visible for keyboard navigation, and the colour scheme follows the
system's light or dark setting. Verdicts are always written in words, never shown by colour
alone.

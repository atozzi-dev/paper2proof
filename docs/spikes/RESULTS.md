# Spike results (day 1; run 2026-10-21)

> These verified facts override the specs and the architecture document. Updated after each spike run.

| Spike | Verdict | Decision |
|---|---|---|
| S1 | PASS | Token Factory works from Italy; $25 of credits visible (24.83 left after S2) |
| S2 | FAIL → fixed | vision role → `nvidia/Nemotron-3.5-Super-VL` (no Nano Omni listed); keep `structured_output: tool` and the `chat_template_kwargs` toggle |
| S3 | PASS | Sandboxes enabled: networking off isolates (`lo` only); smoke tests can use Sandboxes |
| S4 | PASS | L40S job ran; provisioning waited ~16 min for capacity with no error |
| S5 | FAIL → rerun; 2026-10-27 isolated: no verdict; **2026-12-29 isolated: FAIL** (baseline PASS) | job volumes need the bucket **ID**, not its name. In the isolated exec subnet a GPU job never starts: no image can be pulled, from Docker Hub or from the project's own registry. A digest-pinned registry image is also refused at create (label over 64 chars). GPU stays off |
| S6 | FAIL → rerun | quota `compute.instance.non-gpu.vcpu` was 0 (raise requested); endpoints count against it |
| S7 | PASS | CI deploys use OIDC: GitHub token with audience `sts.nebius.com`, subject with numeric IDs, exchanged by the SDK (`nebius_token.py`) |
| S8 | PASS | Tavily key works; 4125 credits |
| S9 | PARTIAL | HF Papers has no structured repo field; parse GitHub URLs from the HF summary/arXiv abstract, Tavily as fallback (A-17) |
| S10 | pending | — |
| S11 | PARTIAL | names up to 63 chars, no underscore; create ~4.5 s, get-by-name ~0.2 s; mount needs the bucket ID (as S5) |
| S12 | PASS; 2026-12-29 PASS with `TIMEOUT=90m` | pytorch 2.5.1 CUDA image: create → start 3 min 38 s (under 240 s); CUDA available. A job timeout of 5400 s is accepted (A-47's 90-minute GPU job); start 3 min 43 s |
| S13 | pending | — |
| S14 | **PASS** (2026-10-29, on the imported runner-cpu) | Sandboxes can run an exec job: files API, root-owned read-only mounts, `setpriv` to uid 10001, 8 MiB of stdout, cancel, env echoed. Instances are **4 vCPU, ~3.8 GiB RAM** (`SANDBOX_PRESET = 4vcpu-4gb`). Phase 5 (the job command on the imported runner-cpu) runs after the import |
| S15 | PASS (2026-11-20) | A sandbox's `/tmp` took 48 GiB (the spike's cap) with no error: the root is a virtiofs reporting ~46 TiB free, so no input-size check against a disk size (A-51's C) is needed; `resources.cost` follows CPU time (about 0.01 per CPU-second) but is **not** what is billed: the bill is a small fraction of it |

## S1 — Token Factory account and credits can be activated from Italy

- **Question:** Token Factory account and credits can be activated from Italy?
- **Command:** manual: Token Factory console (credits, Builders Program, API key)
- **Output:** Token Factory credits $24.83 of $25 after S2; API key works (S2).
- **Verdict:** PASS
- **Facts:**
  - The Token Factory account and the promo credits work from Italy; the AI Cloud account has its own $25 card top-up.
  - Only one $25 Token Factory credit is visible on 2026-10-21 (the second Builder Program allocation comes about 30 days later, per its terms).
  - `contree` profiles are per machine: the VPS has none, yet the API key works for Sandboxes (S3).
- **Decision:** none needed. Budget the inference of the eval against ~$25 until more credits arrive.

## S2 — Model IDs, context windows, tool calling, JSON Schema output and reasoning toggle for Super, Ultra, Nano, Omni

- **Question:** Model IDs, context windows, tool calling, JSON Schema output and reasoning toggle for Super, Ultra, Nano, Omni?
- **Command:** `uv run python spikes/s2_models.py`
- **Output (key facts):**
  ```
  28 models listed (incl. nvidia/nemotron-3-super-120b-a12b, nvidia/Nemotron-3-Ultra-550b-a55b,
    nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B, nvidia/Nemotron-3.5-Super-VL, nvidia/Nemotron-3_5-Lightning)
  reader/coder -> nemotron-3-super-120b-a12b; planner/judge -> Nemotron-3-Ultra-550b-a55b;
  utility -> NVIDIA-Nemotron-3-Nano-30B-A3B; FAIL: vision 'nano-omni' hit 0 models
  super: forced tool call OK (909 ms); PARTIAL: json_schema not usable (HTTP 200, content='')
  ultra: forced tool call OK (97 s); json_schema OK
  nano: forced tool call OK (544 ms); json_schema OK
  thinking off only with chat_template_kwargs enable_thinking=false (all three models);
    system /no_think and 'detailed thinking off' are ignored
  ultra latency: 97-122 s with thinking on, 18 s off; ~1k-token prompt 9 s
  rate limits: super/ultra 300 req + 200k tokens per window; nano 100 req + 800k tokens
  VERDICT: FAIL
  ```
- **Verdict:** FAIL (vision role only), fixed in `config/models.yaml`
- **Facts:**
  - Context lengths are not exposed by `/models`.
  - Super does not honour `response_format=json_schema` (empty content); Ultra and Nano do. Forced tool calls work on all three.
  - Reasoning is switched only by `chat_template_kwargs: {enable_thinking: false|true}`; system-prompt flags do nothing.
  - Ultra with thinking on takes up to ~2 minutes for a short prompt.
  - Catalog context windows (not exposed by `/models`): Super 256K, Ultra 1,024K, Nano 262K tokens.
  - `nvidia/Nemotron-3.5-Super-VL` is served by the API (a chat call answers, with `reasoning_content` when thinking is on) but is not listed in the public model catalog; Nemotron-3-Nano-Omni and Nemotron-Nano-V2-12b (vision) are "Dedicated" only.
- **Decision:**
  - `vision` role → `nvidia/Nemotron-3.5-Super-VL` (an NVIDIA open model with image input). Its price is not yet in `config/pricing.yaml`: the ledger charges unpriced calls at the worst-case price until A-30 reconciles prices.
  - Keep `reasoning_toggle: chat_template_kwargs` and `structured_output: tool` for every role (Super needs it).
  - Keep `timeout_s: 300` for planner and judge (Ultra with thinking on).

## S3 — Token Factory Sandboxes access, effective limits, billing, networking disabled works

- **Question:** Token Factory Sandboxes access, effective limits, billing, networking disabled works?
- **Command:** `uv run python spikes/s3_sandboxes.py`
- **Output (key facts):**
  ```
  permissions: import, spawn, spawn_disposable, list, cancel, set_image_tag
  limits: instance_max_timeout 3600 s, instance_max_concurrency 50, max layer 12 GiB,
    images_import_max_concurrency 8
  networking enabled: IFACES eth0 lo, CONNECTED (11.0 s)
  networking disabled: IFACES lo, CONNECT_FAILED (1.5 s)
  VERDICT: PASS
  ```
- **Verdict:** PASS
- **Facts:** beta access is active for the Token Factory project; a disposable instance without networking has only `lo`; no cost is reported per run.
- **Decision:** smoke tests may run in Sandboxes with networking disabled (`SMOKE_EXECUTOR=sandboxes`). Follow-up: `deploy/endpoint.sh` does not accept `SMOKE_EXECUTOR` or `TF_PROJECT_ID` yet, so prod keeps CPU-job smoke tests until that change.

## S4 — GPU quota for L40S in eu-north1; a nvidia-smi job runs

- **Question:** GPU quota for L40S in eu-north1; a nvidia-smi job runs?
- **Command:** `spikes/s4_gpu_job.sh` (WSL)
- **Output (key facts):**
  ```
  nebius CLI 0.12.293; job on gpu-l40s-a / 1gpu-8vcpu-32gb
  logs: Provisioning resources / Waiting before retrying resource provisioning / ... / Starting
  nvidia-smi: NVIDIA L40S, 46068 MiB, driver 580.173.02, CUDA 13.0
  final state COMPLETED, wall 977 s
  VERDICT: PASS
  ```
- **Verdict:** PASS
- **Facts:**
  - The L40S quota (8) is enough to run a job.
  - With no capacity at that moment, the platform **waited and retried provisioning** (about 16 minutes) instead of failing with `RESOURCE_EXHAUSTED`.
- **Decision:** A-32's capacity path (`RESOURCE_EXHAUSTED` on create) still stands for refusals, but a slow provisioning is the common case: the GPU minutes budget and the EXECUTING timeouts must count from the job's `started_at`, not from the create. Check in Billing whether the waiting time was charged.

## S5 — A job in a subnet routed to the gateway: image pull, bucket mount, egress blocked; behaviour with the gateway off

- **Question:** A job in a subnet routed to the gateway: image pull, bucket mount, egress blocked; behaviour with the gateway off?
- **Command:** `spikes/s5_job_gateway.sh --mode baseline` (day 1); `--mode gateway-on` / `--mode gateway-off` after H-04
- **Output:**
  ```
  Error: rpc error: code = InvalidArgument desc = unsupported volume source type "p2p"
  ERROR: job create failed for p2p-spike-s5-baseline-...
  VERDICT: FAIL
  ```
- **Verdict:** FAIL (wrong volume source), to rerun
- **Facts:** for **jobs**, `VolumeMount.source` is a Nebius Storage **bucket ID** or a filesystem ID (SDK docstring: "Use a Nebius Storage bucket ID or Compute filesystem ID"); the CLI reads the part before the first `-` as the source type, so a bucket name such as `p2p-...` fails. Endpoints and Devlabs accept a name or an ID.
- **Decision:** rerun the baseline with `S5_BUCKET=<bucket ID>`. The Nebius backend must resolve each bucket name to its ID before creating a job (A-20 follow-up: today it passes the name).
- **Rerun (2026-10-21) with the bucket ID:** the create passed the volume validation and stopped on the vCPU quota (`compute.instance.non-gpu.vcpu`, limit 0), so the ID form is accepted. Mount and egress still to observe.

## S6 — Endpoint update by digest; container disk is ephemeral; Litestream restore works after stop/start

- **Question:** Endpoint update by digest; container disk is ephemeral; Litestream restore works after stop/start?
- **Command:** `KEEP=1 spikes/s6_endpoint.sh` (WSL, parent-id = p2p-control)
- **Output:**
  ```
  Error: rpc error: code = ResourceExhausted desc = Quota limit exceeded ...
    compute.instance.non-gpu.vcpu (limit 0, requested 2)
  VERDICT: FAIL
  ```
- **Verdict:** FAIL (quota), to rerun once the quota is raised
- **Facts:** a Serverless endpoint consumes the tenant's `compute.instance.non-gpu.vcpu` quota, which was 0. Jobs and endpoints run on compute instances of the project (S12 shows a `compute_instance_id`).
- **Decision:** rerun S6 and S13 after the requested quota (16 vCPU, 8 VMs, 10 disks) is approved.

## S7 — Federated credentials with GitHub Actions OIDC

- **Question:** Federated credentials with GitHub Actions OIDC?
- **Command:** `spikes/s7_oidc.yml` copied to `.github/workflows/` on branch `spike/oidc`
- **Output (key facts, run of the probe that uses `.github/scripts/nebius_token.py`):**
  ```
  first probe (hand-made RFC 8693 over HTTP):
    auth.eu.nebius.com/oauth2/token/exchange -> HTTP 403 "error code: 1010" (Cloudflare)
    sts.nebius.com/oauth2/token/exchange -> HTTP 400 "Incorrect subject id:
      repo:atozzi-dev@261738626/paper2proof@1420235945:ref:refs/heads/spike/oidc"
  deploy path (SDK FederatedCredentialsBearer: subject = service account id, actor = GitHub JWT):
    aud https://github.com/atozzi-dev -> INVALID_ARGUMENT "JWT audience is missing or unsupported"
    aud token-service.iam.new.nebiuscloud.net -> same; aud https://sts.nebius.com -> same
    aud sts.nebius.com -> "Nebius token (oidc) written"; nebius iam whoami OK
  VERDICT: PASS
  ```
- **Verdict:** PASS
- **Facts:**
  - The exchange works through the Nebius SDK's federated-credentials flow (gRPC token service): `subject_token` = the service account ID (`urn:nebius:params:oauth:token-type:subject_identifier`), `actor_token` = the GitHub JWT. The first probe's HTTP requests had the roles swapped.
  - The GitHub token must be requested with audience **`sts.nebius.com`** (no scheme). The federated credential has no audience field.
  - GitHub's `sub` claim for this repository carries the numeric owner and repository IDs: `repo:atozzi-dev@261738626/paper2proof@1420235945:ref:<ref>`. The federated subject must match it exactly.
  - The token works with the CLI (`NEBIUS_IAM_TOKEN=<token> nebius iam whoami`).
- **Decision:**
  - CI deploys use OIDC: environment `prod` variables `NEBIUS_AUTH_MODE=oidc` and `NEBIUS_OIDC_AUDIENCE=sts.nebius.com`. No long-lived key in GitHub.
  - `envs/prod-iam` composes the ID form by default (`github_owner_id` 261738626, `github_repo_id` 1420235945). With the custom subject template (H-04 step 0: repo, context, ref) it is expected to be `repo:atozzi-dev@261738626/paper2proof@1420235945:environment:prod:ref:refs/heads/main`. The first CI deploy confirms it: `nebius_token.py` prints `GitHub OIDC token claims: sub=...`, and only on a mismatch is `github_oidc_subject` set to that value (a precondition keeps repo, environment and branch pinned).
  - The throwaway service account, the federated credential and the `spike/oidc` branch were deleted after the run.

## S8 — Tavily key and credits

- **Question:** Tavily key and credits?
- **Command:** manual: Tavily dashboard + one search call (spikes/README.md)
- **Output:** the search returned a JSON result list; the dashboard shows 4125 credits, 1 used.
- **Verdict:** PASS
- **Facts:** 4125 Tavily credits (Builder Program); one basic search costs 1 credit.
- **Decision:** keep the per-run (20) and per-day (200) Tavily caps in `config/budgets.yaml`.

## S9 — HF Papers API returns the GitHub repo for an arXiv ID

- **Question:** HF Papers API returns the GitHub repo for an arXiv ID?
- **Command:** `uv run python spikes/s9_hf_papers.py` (free, no credentials; run during A-02 on 2026-10-15)
- **Output:**
  ```
  2106.09685: /papers HTTP 200 keys=[ai_keywords, ai_summary, ai_summary_model, authors, discussionId, id, linkedDatasets, linkedModels, linkedSpaces, numTotalDatasets, numTotalModels, numTotalSpaces, publishedAt, summary, title, upvotes]
  2106.09685: /arxiv/repos HTTP 200 keys=[datasets, models, spaces]
  2106.09685: github (abstract text only) -> https://github.com/microsoft/LoRA
  2010.11929: no github URL
  1512.03385: no github URL
  2006.11239: github (abstract text only) -> https://github.com/hojonathanho/diffusion
  PARTIAL: no structured repo field: URLs come from abstract text only -> Tavily fallback
  VERDICT: PARTIAL
  ```
- **Verdict:** PARTIAL
- **Facts:**
  - `GET https://huggingface.co/api/papers/<id>` answers in ~200–300 ms without a token; there is **no** `githubRepo` (or similar) field.
  - `GET /api/arxiv/<id>/repos` returns only HF `models`, `datasets`, `spaces` (no GitHub).
  - GitHub URLs appear only inside the abstract (`summary`), for 2/4 well-known papers (LoRA, DDPM); none for ViT and ResNet.
- **Decision:** A-17 discovery order: (1) regex GitHub URLs from the HF `summary` and the arXiv abstract/comments; (2) Tavily search + extract when nothing is found; (3) Utility ranks candidates. HF `linkedModels`/`linkedDatasets` are still useful for dataset discovery.

## S10 — Default security group still applies to the gateway; rules with priority < 500 win

- **Question:** Default security group still applies to the gateway; rules with priority < 500 win?
- **Command:** `spikes/s10_sg_scan.sh` (WSL, after H-04)
- **Output:**
- **Verdict:** pending
- **Facts:**
- **Decision:**

## S11 — Per-run buckets: name rules, creation latency, quota, mount by name in a job

- **Question:** Per-run buckets: name rules, creation latency, quota, mount by name in a job?
- **Command:** `python3 spikes/s11_buckets.py --count 5 --job-image <python:3.12-alpine digest>` (WSL)
- **Output (key facts):**
  ```
  name 34 chars (production shape): accepted; 63 chars: accepted; 64 chars: rejected; underscore: rejected
  create 4.4-5.5 s, get-by-name 0.1-0.3 s, delete 0.1-0.2 s (x5)
  FAIL: mount job create failed: unsupported volume source type "p2p"
  VERDICT: FAIL
  ```
- **Verdict:** PARTIAL (names and latency PASS; the mount fails for the same reason as S5)
- **Facts:** bucket names up to 63 characters, no underscore; creation takes ~4.5 s and the name is visible to `get-by-name` immediately.
- **Decision:** `p2p-run-<slug>` (34 characters) is valid. A job mounts a bucket by **ID**: the orchestrator keeps the ID it gets when it creates (or finds) the bucket. The mount itself is proven by the S5 rerun.

## S12 — Runner GPU image pull time on a fresh VM

- **Question:** Runner GPU image pull time on a fresh VM?
- **Command:** `spikes/s12_pull_time.sh` (WSL)
- **Output (key facts):**
  ```
  image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92...
  created_at 07:53:48.76Z, started_at 07:57:26.50Z, finished_at 07:57:28.56Z
  container output: TORCH 2.5.1+cu124 True
  job defaults: disk NETWORK_SSD 100 GiB, shm 16 GiB, timeout 3600 s
  VERDICT: PASS
  ```
- **Verdict:** PASS
- **Facts:**
  - From create to container start: **3 min 38 s** with a ~3 GB CUDA image on a fresh VM (the script's own "create -> RUNNING 0 s" is wrong: the CLI create waits, so the status timestamps are the source).
  - Default job disk 100 GiB network SSD, `/dev/shm` 16 GiB, timeout 3600 s.
- **Decision:** PASS under the 240 s budget. Measure again with the real runner image (larger) after H-05 (`IMAGE=<registry>/p2p-runner@sha256:...`); if it is much slower, slim the image or cache more in `p2p-cache`.

## S13 — Idle timeout of the managed endpoint URL for long SSE connections

- **Question:** Idle timeout of the managed endpoint URL for long SSE connections?
- **Command:** `uv run python spikes/s13_sse_probe/client.py <S6 url> --minutes 10`
- **Output:**
- **Verdict:** pending
- **Facts:**
- **Decision:**

## S5 — 2026-10-27: `--mode isolated` on gpu-l40s-a (hybrid deploy, no gateway)

- **Command:** `spikes/s5_job_gateway.sh --mode isolated` (exec subnet) and `--mode baseline` (default subnet), `PLATFORM=gpu-l40s-a PRESET=1gpu-8vcpu-32gb`, VPS, in tmux.
- **Output (key facts):**
  ```
  isolated (3 runs): Job ID printed, then "operation failed [code=13]: Operation failed with internal error";
    nebius ai job get: {"state": "ERROR"}; nebius ai job logs: NotFound
  baseline: "NotEnoughResources ... VM schedule timeout, most likely due to insufficient hardware resources" (code 8)
  run 1 also: "can't get operation ... server closed the stream without sending trailers" after create
  ```
- **Verdict:** no verdict. The isolated failure carries no reason, and the baseline never got an L40S, so a subnet problem cannot be told from a capacity problem.
- **Facts:**
  - A GPU job in the exec subnet (route `0.0.0.0/0` to an unattached allocation) fails at creation with a bare internal error.
  - No L40S capacity for `1gpu-8vcpu-32gb` in eu-north1 on 2026-10-27. Failed creations are not billed.
  - Both are in `docs/FEEDBACK.md`.
- **Decision:** the hybrid deploy runs smoke and exec jobs in Sandboxes (`P2P_EXEC_BACKEND=sandboxes`, docs/specs/hybrid-deploy.md). GPU jobs stay behind this gate (`gpu`), to retry when capacity returns.

## S14 — An exec job in a Token Factory Sandbox

- **Question:** can a Sandboxes instance run an exec job the way a Nebius job does (inputs, privilege drop, outputs, cancel, get-by-name)?
- **Command:** `uv run python spikes/s14_sandbox_exec.py` (VPS, 2026-10-27, public python image: phases 1-4)
- **Output (key facts):**
  ```
  limits: instance_max_timeout 3600, instance_max_concurrency 50, instance_max_layer_bytes 12884901888,
    images_import_max_concurrency 8, images_import_max_timeout 3600
  upload 64 MiB: 3.1 s; response keys sha256, size, uuid; GET /v1/files/<sha256> finds it (dedup OK)
  exec: SUCCESS in 4.3 s, exit_code 3 reported, timed_out False; command started 1 s after EXECUTING
  NPROC 4, MEM_KB 4034744; ID 0:0; mounted file 0:0:444; setpriv present; /root writable
  uid 10001: can write the results dir, cannot append to or chmod an input
  stdout 8389015 chars, truncated False; metadata.env echoes P2P_JOB_NAME
  resources.cost 0.00101893 for a sub-second instance
  cancel: HTTP 202, CANCELLED 0.3 s later
  list (unix since, limit 1000, offset 0): HTTP 200, a JSON list; items have no metadata
  VERDICT: PARTIAL (no --image: phase 5 not run)
  ```
- **Verdict:** PARTIAL. Every assumption of `SandboxesJobBackend` checked in phases 1-4 holds; phase 5 needs the imported image.
- **Facts:**
  - An instance has **4 vCPU and ~3.8 GiB of RAM**: `SANDBOX_PRESET` is `4vcpu-4gb` (priced in `config/pricing.yaml`), and the Planner is told so.
  - Uploads with a Content-Length work; deduplication by sha256 works.
  - Start-up is seconds, not minutes; `HOST_MARGIN_S` (60 s) is ample.
  - List items carry no `metadata`: a lost spawn is looked up with one GET per recent operation.
  - Sandboxes does report a per-operation `cost` (`metadata.result.resources.cost`): about $0.001 for a sub-second instance.
- **Decision:** go on with plan B. Gate: rerun with `--image <imported runner-cpu UUID>` (docs/DEPLOY.md §Hybrid, cloud step 4); it must PASS.

### S14 gate run (2026-10-29): PASS on the imported runner-cpu

- **Command:** `uv run python spikes/s14_sandbox_exec.py --image c61e10a5-0b1f-3bd3-8171-afa91f51bc9b` (VPS).
- **Image:** `p2p-runner-cpu@sha256:4f4c1deb33969065aa534a4bfaefb4061d3d690e5f99f86da0478433befc6f52` (an OCI index: amd64 image `5ce14f40...` plus a build attestation), pushed as tag `cf50c98` to the p2p-sandbox registry and imported into Sandboxes as `c61e10a5-0b1f-3bd3-8171-afa91f51bc9b`.
- **Output (key facts):**
  ```
  phases 1-4 as on 2026-10-27; cold start 2.9 s, command started 0 s after EXECUTING
  job normal:   SUCCESS in 2.5 s, exit code 0, harvested env.json live.log results.json stderr.log stdout.log,
                completed, seeds [0, 1, 2] (accepted by analyze_results)
  job watchdog: SUCCESS in 40.7 s, exit code 20, same files harvested, budget_timeout, seeds [0]
  VERDICT: PASS
  ```
- **Facts:**
  - The Sandboxes importer fails on the image referenced by digest: `HTTP 404 NAME_UNKNOWN ... Entity Folder not found for registry`. It imports the same image by tag (about 1-2 minutes). Before recording, `docker buildx imagetools inspect <registry>/p2p-runner-cpu:cf50c98` showed `Digest: sha256:4f4c1deb...`, so the UUID is the digest's image (invariant 8). `scripts/sandbox_import.py --pull-tag` does this.
  - Registry credentials for the import: a CONTAINER_REGISTRY static key (7 days) of `sa-registry-pull`, in a group with `viewer` on the p2p-sandbox registry only. That is enough to pull (`docker manifest inspect` works with it).
- **Decision:** the gate passes: `P2P_EXEC_BACKEND=sandboxes` may run. The mapping is in `config/sandbox_images.yaml`.

## S15 — How much disk does a Sandboxes instance give a job?

- **Question:** the 2026-10-30 eval lost InterpretML to "No space left on device" in a sandbox (A-51). How much can a job write, and does A-51's follow-up C (compare the inputs' size with the disk before starting) need a number?
- **Command:** `uv run python spikes/s15_sandbox_disk.py`, then `--cap-gib 0 --sleep 90` and `--cap-gib 0 --burn 5` (Windows, 2026-11-20, image `de30e883-94c8-380f-b9d7-b39c2c64a361`, the last one in `config/sandbox_images.yaml`).
- **Output (key facts):**
  ```
  status SUCCESS in 128.2 s
  df -PkT: rootfs virtiofs 50000000000 KiB, 48782395272 KiB available, mounted on /
           /dev devtmpfs 2014808 KiB, /dev/shm tmpfs 2017372 KiB
  /tmp, /work, /mnt/run, /root: all on / (48782395272 KiB available)
  dd 64 MiB blocks into /tmp, conv=fsync: exit 0, 51539607552 bytes (48 GiB, the --cap-gib) in 85 s, 610 MB/s
  resources.cost 0.10733749
  VERDICT: PASS
  ```
- **Facts:**
  - Every path a job writes sits on a shared virtiofs root that reports about 46 TiB free; 48 GiB went in without an error. The only small filesystems are `/dev/shm` (about 1.9 GiB, tmpfs, so counted against the ~3.8 GiB of RAM) and `/dev`.
  - The run printed `exit_code None` because the spike read `result.exit_code`; the exit code lives in `result.state.exit_code` (where `SandboxesJobBackend` reads it). The spike is fixed; the measurement does not depend on it.
  - The per-operation `cost` was **0.107 USD** for about 93 s of instance time, 10.7 s of CPU (`resources.elapsed_time`, which is CPU time) and 48 GiB written. Two control runs on the same day separate the causes:

    | Run | Wall time | CPU time | Written | `cost` (USD) |
    |---|---|---|---|---|
    | `--cap-gib 48` (fill /tmp) | 93 s | 10.7 s | 48 GiB | 0.1073 |
    | `--cap-gib 0 --sleep 90` (idle) | 90 s | 0.03 s | 0 | 0.0003 |
    | `--cap-gib 0 --burn 5` (one busy CPU) | 5 s | 5.03 s | 0 | 0.0503 |

    The cost follows CPU time, at about **0.01 USD per CPU-second** (about 36 USD per CPU-hour). Wall time and bytes written cost next to nothing. `config/pricing.yaml` prices a sandbox like cpu-d3 (`vcpu: 0.015` per hour, about 0.078 USD per hour for the instance), so a CPU-bound 30-minute exec on 4 vCPU would be estimated at about 0.04 USD and reported at about 72 USD. Checked against the billing pages on 2026-11-20: it is **not** what is billed. Every Sandboxes operation of the project since 2026-10-01 reports 125.90 USD in `cost` (22.89 on 2026-10-29, 102.86 on 2026-10-30), while the whole Token Factory bill, model tokens included, was 3.2 and 7.2 USD on those days and 13.04 USD for October (VAT included). The operations' own `duration` sums to 2124 s and 4857 s on those days: at the `config/pricing.yaml` sandbox price that is 0.05 and 0.11 USD.
- **Decision:** A-51's C (an input-size check before starting) is dropped: there is no small disk to compare with. The October ENOSPC was not `/tmp` running out. It may have been `/dev/shm` or the platform's own staging; A-51 classifies it either way. `resources.cost` is not a price: never read it into the ledger. The October cost breakdown (Token Factory, 10.69 USD net) has only model-token lines and **no Sandboxes line**: Sandboxes was not billed during the beta. The `config/pricing.yaml` sandbox price (priced like cpu-d3) stays as a conservative estimate, so the budget check errs on the safe side; reconcile it if Sandboxes starts to be billed (A-53, closed 2026-11-20).

## S5 — 2026-12-29: baseline and `--mode isolated` on gpu-l40s-a, again

- **Command:** on the VPS, `PLATFORM=gpu-l40s-a PRESET=1gpu-8vcpu-32gb S5_BUCKET=<bucket ID> SUBNET_EXEC_ID=<exec subnet> spikes/s5_job_gateway.sh --mode baseline`, then `--mode isolated` three times with different images. Quota `compute.instance.gpu.l40s` was 32 in eu-north1.
- **Output (key facts):**
  ```
  baseline (default subnet, public python:3.12-alpine): COMPLETED; MOUNT_OK; TCP 1.1.1.1:443 OPEN;
    TLS example.com OK; META 169.254.169.254 404 everywhere; VERDICT: PASS
  isolated, public image:   STARTING for 15+ min, compute instance RUNNING, private IP only,
    logs "Provisioning resources for the workload"; the CLI create blocks; cancelled
  isolated, registry image by digest (131 chars): InvalidArgument: metadata.labels is invalid ...
    service compute, violations: metadata.labels: label value length (131) exceeds maximum value (64)
  isolated, registry image by short tag (53 chars): created; STARTING for 12+ min, same as above; cancelled
  ```
- **Verdict:** FAIL for isolated. L40S capacity was there (the baseline ran in seconds), so this time the subnet is the cause, not capacity.
- **Facts:**
  - With the default route sent to an allocation nobody holds, the VM starts but the container image is never pulled. Neither Docker Hub nor the project's own Container Registry is reachable from that subnet. No error is reported: the job stays in STARTING.
  - The job service copies the image reference into a compute label limited to 64 characters. Any digest-pinned image in a Nebius registry (about 130 characters) is refused at create, and invariant 8 requires digests.
  - Both facts are in `docs/FEEDBACK.md`.
- **Decision:** `P2P_EXEC_BACKEND` stays `sandboxes`, and "GPU when needed" (A-47) stays off. Two questions go to Nebius: a private path to the registry from a subnet without internet egress, and the label limit on image references.

## S12 — 2026-12-29: a 90-minute job timeout

- **Command:** `TIMEOUT=90m spikes/s12_pull_time.sh` (public pytorch 2.5.1 CUDA 12.4 image, default subnet).
- **Output (key facts):**
  ```
  timeout: "5400s" accepted; created 15:03:13Z, started 15:06:56Z (3 min 43 s), finished 2 s later
  container output: TORCH 2.5.1+cu124 True
  ```
- **Verdict:** PASS on the question it was run for. The script reports PARTIAL only because the CLI create blocks until the job ends, so RUNNING is never polled; the timing comes from the job's own timestamps.
- **Facts:** the API takes a job timeout over 1 h, so a 60-minute GPU budget (90-minute job) needs no change to `gpu_minutes`. The start time is unchanged since October.

## S16 — 2026-12-31: can a model find the defects of an experiment script before it runs? (A-74)

- **Command:** on the VPS, `spikes/s16_experiment_review.py --cases <dir> --models <ids> --confirm-spend`, over 12 scripts of real runs and 5 corrected by hand. Labelled by hand: 9 measure the wrong thing, 6 are right, 2 differ from the paper in ways that leave the comparison meaningful. Spent: 0.47 USD.
- **Output (key facts):**
  ```
  round 1, no facts about the machine, 16 scripts, 16,000 output tokens:
    gpt-oss-120b (high):          real defect found in 5 of 9; 3 answers cut off
    Nemotron 3.5 Super VL (on):   real defect found in 5 of 9; 7 answers cut off
    DeepSeek V4.1 Flash, GLM 5.3 Flash: cut off on the one script tried
  round 2, with row counts and library versions, 17 scripts:
    gpt-oss-120b (medium):        real defect found in 6 of 9; none cut off; 0.002 USD a script
    the two gpt-oss rounds together: 8 of 9
    right scripts with at least one false "invalidates": 6 of 6
  second look at every finding (gpt-oss-120b, medium), 0.002 USD a script:
    no real defect dropped; right scripts still flagged: 4 of 6
  ```
- **Verdict:** PASS as a source of hints, FAIL as a gate. A review that blocked the run would stop most right scripts.
- **Facts:**
  - Row counts and library versions matter: with them the empty and the one-row test sets were found, without them neither model saw either.
  - Both models found the CatBoost script that compared 0/1 labels with the text `" >50K"`. Its two REPRODUCED_AT_REDUCED_SCALE verdicts (run of 2026-12-29, private) measured nothing.
  - pandas 3 gives text columns the dtype `str`, so `dtype == object` is False: the same script turned every categorical feature into 0. No model was asked about this one; it was found by hand.
  - No round found what is wrong in the NAU script of 2026-12-31 (the success threshold, and an NMU written in log space).
- **Limits:** 17 scripts from 5 papers, one answer each, and the prompt was adjusted between the rounds on the same scripts. Treat the rates as rough.

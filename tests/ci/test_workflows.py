"""Static policy checks on .github/workflows (A-05): supply chain, permissions, secrets, cost.

Nothing here talks to GitHub. actionlint (make lint) checks syntax and expressions; these tests
check the project rules actionlint cannot know about.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
BASH = shutil.which("bash")
EXPECTED = ["ci.yml", "deploy.yml", "smoke-cron.yml"]

SHA_PINNED = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
USES_LINE = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$")
PERMISSION_LEVELS = {"read", "write", "none"}

# The only write scopes any job may hold, by (workflow, job).
WRITE_ALLOWLIST = {
    ("deploy.yml", "deploy"): {"id-token"},
    ("smoke-cron.yml", "report"): {"issues"},
    ("smoke-cron.yml", "disk"): {"issues"},
}
# Third-party scanners never share a job with the Nebius OIDC token.
SCANNER_ACTIONS = ("aquasecurity/", "anchore/")
# Steps that restore a cache other runs could have written.
CACHE_INPUTS = {"cache", "enable-cache"}


def _files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def _load(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name} is not a mapping"
    # YAML 1.1 reads the bare key `on` as the boolean True.
    if True in data:
        data["on"] = data.pop(True)
    return data


def _jobs(path: Path) -> dict[str, dict[str, Any]]:
    jobs = _load(path)["jobs"]
    assert isinstance(jobs, dict)
    return jobs


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return list(job.get("steps", []))


def _triggers(path: Path) -> dict[str, Any]:
    on = _load(path)["on"]
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return dict.fromkeys(on)
    assert isinstance(on, dict)
    return on


ALL = [p.name for p in _files()]
JOBS = [(p.name, name) for p in _files() for name in _jobs(p)]


def _job(workflow: str, name: str) -> dict[str, Any]:
    return _jobs(WORKFLOWS / workflow)[name]


@pytest.mark.parametrize("name", EXPECTED)
def test_expected_workflow_exists(name: str) -> None:
    assert (WORKFLOWS / name).is_file(), f"missing .github/workflows/{name}"


@pytest.mark.parametrize("name", ALL)
def test_every_action_is_pinned_by_commit_sha(name: str) -> None:
    for lineno, line in enumerate((WORKFLOWS / name).read_text(encoding="utf-8").splitlines(), 1):
        match = USES_LINE.match(line)
        if not match:
            continue
        ref, rest = match.group(1), match.group(2)
        if ref.startswith("./"):
            continue
        if ref.startswith("docker://"):
            assert "@sha256:" in ref, f"{name}:{lineno} docker action not pinned by digest"
            continue
        assert SHA_PINNED.match(ref), f"{name}:{lineno} {ref} is not pinned to a full commit SHA"
        assert re.search(r"#\s*v\d", rest), f"{name}:{lineno} pinned SHA needs a '# vX.Y.Z' comment"


@pytest.mark.parametrize("name", ALL)
def test_no_privileged_or_cross_workflow_triggers(name: str) -> None:
    triggers = _triggers(WORKFLOWS / name)
    assert "pull_request_target" not in triggers
    assert "workflow_run" not in triggers


@pytest.mark.parametrize("name", ALL)
def test_workflow_grants_nothing_by_default(name: str) -> None:
    assert _load(WORKFLOWS / name).get("permissions") == {}, (
        f"{name}: set top-level `permissions: {{}}` and grant scopes per job"
    )


@pytest.mark.parametrize(("workflow", "job"), JOBS)
def test_every_job_declares_least_privilege_permissions(workflow: str, job: str) -> None:
    permissions = _job(workflow, job).get("permissions")
    assert isinstance(permissions, dict), f"{workflow}:{job} must declare a permissions mapping"
    assert set(permissions.values()) <= PERMISSION_LEVELS
    writes = {scope for scope, level in permissions.items() if level == "write"}
    allowed = WRITE_ALLOWLIST.get((workflow, job), set())
    assert writes <= allowed, f"{workflow}:{job} has write scopes {sorted(writes - allowed)}"


def test_id_token_only_in_the_main_only_prod_deploy_job() -> None:
    holders = [
        (wf, job)
        for wf, job in JOBS
        if _job(wf, job).get("permissions", {}).get("id-token") == "write"
    ]
    assert holders == [("deploy.yml", "deploy")]
    deploy = _job("deploy.yml", "deploy")
    environment = deploy.get("environment")
    env_name = environment.get("name") if isinstance(environment, dict) else environment
    assert env_name == "prod", "the OIDC subject is pinned to environment:prod"
    assert "github.ref == 'refs/heads/main'" in str(deploy.get("if", ""))


def test_deploy_runs_only_by_hand_from_main_and_never_concurrently() -> None:
    """The live service is the hybrid deploy, updated from develop on its host
    (docs/specs/hybrid-deploy.md): a merge into main must not start the Serverless deploy,
    which this tenant cannot run (2026-10-30: its scan step failed on the first merge)."""
    triggers = _triggers(WORKFLOWS / "deploy.yml")
    assert set(triggers) == {"workflow_dispatch"}
    for job in ("build", "deploy"):  # a dispatch picks its ref: the jobs pin main themselves
        assert "github.ref == 'refs/heads/main'" in str(_job("deploy.yml", job).get("if", ""))
    concurrency = _job("deploy.yml", "deploy")["concurrency"]
    assert concurrency["cancel-in-progress"] is False


@pytest.mark.parametrize(("workflow", "job"), JOBS)
def test_run_scripts_never_interpolate_expressions(workflow: str, job: str) -> None:
    # `${{ }}` inside run: is pasted into the script before bash parses it (script injection,
    # secrets in the process list). Pass values through `env:` instead.
    for step in _steps(_job(workflow, job)):
        assert "${{" not in str(step.get("run", "")), f"{workflow}:{job}: {step.get('name')}"


@pytest.mark.parametrize(("workflow", "job"), JOBS)
def test_checkout_does_not_persist_the_token(workflow: str, job: str) -> None:
    for step in _steps(_job(workflow, job)):
        if str(step.get("uses", "")).startswith("actions/checkout@"):
            assert step.get("with", {}).get("persist-credentials") is False


@pytest.mark.parametrize(("workflow", "job"), JOBS)
def test_every_job_has_a_timeout(workflow: str, job: str) -> None:
    assert isinstance(_job(workflow, job).get("timeout-minutes"), int)


@pytest.mark.parametrize(("workflow", "job"), JOBS)
def test_privileged_jobs_restore_no_cache(workflow: str, job: str) -> None:
    spec = _job(workflow, job)
    privileged = (
        "write" in spec.get("permissions", {}).values()
        or "environment" in spec
        or "secrets." in yaml.safe_dump(spec)
    )
    if not privileged:
        return
    for step in _steps(spec):
        uses = str(step.get("uses", ""))
        assert not uses.startswith("actions/cache"), f"{workflow}:{job} restores a cache"
        inputs = step.get("with", {}) or {}
        for key in CACHE_INPUTS & set(inputs):
            assert str(inputs[key]).lower() in {"false", ""}, f"{workflow}:{job}: {uses} {key}"


@pytest.mark.parametrize(("workflow", "job"), JOBS)
def test_secrets_only_in_jobs_behind_an_environment(workflow: str, job: str) -> None:
    spec = _job(workflow, job)
    text = yaml.safe_dump(spec)
    if re.search(r"secrets\.(?!GITHUB_TOKEN\b)", text):
        assert "environment" in spec, f"{workflow}:{job} reads secrets outside an environment"
    assert "secrets: inherit" not in text


@pytest.mark.parametrize("name", ALL)
def test_no_paid_targets_in_ci(name: str) -> None:
    text = "\n".join(
        str(step.get("run", "")) for job in _jobs(WORKFLOWS / name).values() for step in _steps(job)
    )
    assert not re.search(r"make\s+(test-live|eval)\b", text), f"{name} runs a paid make target"
    assert not re.search(r"-m\s+[\"']?live\b", text), f"{name} runs live tests"


def _step(workflow: str, job: str, name: str) -> dict[str, Any]:
    matches = [s for s in _steps(_job(workflow, job)) if s.get("name") == name]
    assert len(matches) == 1, f"{workflow}:{job} has no single step named {name!r}"
    return matches[0]


def _step_index(job: dict[str, Any], predicate: Any) -> int:
    return next(i for i, step in enumerate(_steps(job)) if predicate(step))


def test_scanners_never_share_a_job_with_the_oidc_token() -> None:
    deploy_uses = [str(s.get("uses", "")) for s in _steps(_job("deploy.yml", "deploy"))]
    assert not [u for u in deploy_uses if u.startswith(SCANNER_ACTIONS)]
    build = yaml.safe_dump(_job("deploy.yml", "build"))
    assert "--severity CRITICAL" in build
    assert "--exit-code 1" in build
    assert "--ignore-unfixed" not in build, "fail on every CRITICAL; exceptions go in .trivyignore"
    assert "syft" in build


def test_the_oidc_job_runs_only_first_party_actions_and_setup_terraform() -> None:
    # Every step of a job with id-token: write can mint the prod OIDC token.
    allowed = ("actions/", "hashicorp/setup-terraform@")
    for step in _steps(_job("deploy.yml", "deploy")):
        uses = str(step.get("uses", ""))
        assert not uses or uses.startswith(allowed), f"third-party action in deploy: {uses}"
        run = str(step.get("run", ""))
        assert "uv sync" not in run and "uv run" not in run, "install only hashed wheels"
    install = str(_step("deploy.yml", "deploy", "Install the Nebius SDK (locked wheels)")["run"])
    for flag in ("--require-hashes", "--only-binary :all:", "--no-deps"):
        assert flag in install


def test_digests_are_fixed_before_any_scanner_runs() -> None:
    build = _job("deploy.yml", "build")
    assert build["outputs"]["digests"] == "${{ steps.build.outputs.digests }}"
    upload = _step_index(build, lambda s: s.get("with", {}).get("name") == "images-oci")
    first_scanner = _step_index(build, lambda s: str(s.get("uses", "")).startswith(SCANNER_ACTIONS))
    assert upload < first_scanner, "upload the archives before installing scanners"
    build_run = str(_step("deploy.yml", "build", "Build the images as OCI archives")["run"])
    assert re.search(r"image=moby/buildkit:v[\d.]+@sha256:[0-9a-f]{64}", build_run), "pin BuildKit"
    deploy = _job("deploy.yml", "deploy")
    assert deploy["env"]["BUILD_DIGESTS"] == "${{ needs.build.outputs.digests }}"
    oci = next(s for s in _steps(build) if s.get("with", {}).get("name") == "images-oci")
    assert oci["with"]["retention-days"] >= 3, "the archives must outlive the approval wait"


def test_deploy_pushes_and_deploys_by_digest() -> None:
    text = yaml.safe_dump(_job("deploy.yml", "deploy"))
    for script in ("deploy/endpoint.sh", "deploy/smoke.sh", ".github/scripts/prod_env.py"):
        assert script in text
    assert "--preserve-digests" in text, "push the scanned bytes unchanged"
    runs = "\n".join(str(s.get("run", "")) for s in _steps(_job("deploy.yml", "deploy")))
    assert "--bootstrap" not in runs, "the first deploy (--bootstrap) is the human step H-05"
    assert "BUILD_DIGESTS" in str(_step("deploy.yml", "deploy", "Push the images by digest"))
    assert ":latest" not in (WORKFLOWS / "deploy.yml").read_text(encoding="utf-8")


def test_the_fallback_key_reaches_only_key_mode() -> None:
    env = _step("deploy.yml", "deploy", "Get a Nebius token (OIDC, or the fallback key)")["env"]
    assert env["NEBIUS_SA_CREDENTIALS"].startswith("${{ vars.NEBIUS_AUTH_MODE == 'key' &&")
    assert "NEBIUS_SA_CREDENTIALS_SET" in env


def test_the_api_image_carries_the_commit_endpoint_sh_expects() -> None:
    build_run = str(_step("deploy.yml", "build", "Build the images as OCI archives")["run"])
    assert '--build-arg "BUILD_COMMIT=$GITHUB_SHA"' in build_run
    endpoint = _step("deploy.yml", "deploy", "Replace the endpoint with the new digests")
    assert endpoint["env"]["P2P_EXPECT_COMMIT"] == "${{ github.sha }}"


def test_only_the_endpoint_step_gets_the_admin_token() -> None:
    # endpoint.sh drains the old instance itself (and un-drains it if it fails before deleting).
    holders = [
        step.get("name")
        for step in _steps(_job("deploy.yml", "deploy"))
        if "P2P_ADMIN_TOKEN" in yaml.safe_dump(step.get("env", {}))
    ]
    assert holders == ["Replace the endpoint with the new digests"]


def test_rollback_restores_the_previous_successful_deploy() -> None:
    target = _step("deploy.yml", "deploy", "Find the rollback target")
    assert "--status success" in target["run"] and "--branch main" in target["run"]
    assert "--name digests" in target["run"]
    assert _job("deploy.yml", "deploy")["permissions"]["actions"] == "read"
    assert "startswith($rc)" in target["run"] and "startswith($rs)" in target["run"]
    assert "no automatic rollback" in target["run"], "an expired artifact must not block deploys"
    rollback = _step("deploy.yml", "deploy", "Rollback to the previous deployment")
    assert "failure()" in rollback["if"]
    # Only when endpoint.sh got as far as changing the platform (or the smoke failed after).
    assert "steps.endpoint.outputs.changed == 'true'" in rollback["if"]
    assert "steps.endpoint.outcome" not in rollback["if"]
    assert rollback["env"]["P2P_SKIP_DRAIN"] == "1"
    assert 'previous="$RUNNER_TEMP/previous/digests.json"' in rollback["run"]
    assert "P2P_EXPECT_COMMIT=$(jq -r .commit" in rollback["run"]
    assert "^https://" in rollback["run"], "check the URL before sending a credential to it"


def test_long_deploy_steps_time_out_before_the_job_does() -> None:
    # A job timeout cancels the job and skips the failure() rollback; a step timeout does not.
    deploy = _job("deploy.yml", "deploy")
    for step in _steps(deploy):
        run = str(step.get("run", ""))
        if "bash deploy/" in run or "terraform -chdir" in run or "skopeo copy" in run:
            assert isinstance(step.get("timeout-minutes"), int), step.get("name")
    budget = sum(int(step.get("timeout-minutes", 0)) for step in _steps(deploy))
    setup_minutes = 15  # checkout, downloads, installers, token
    assert budget + setup_minutes <= deploy["timeout-minutes"]


def test_deploy_never_applies_an_unreviewed_terraform_plan() -> None:
    text = yaml.safe_dump(_job("deploy.yml", "deploy"))
    run = str(_step("deploy.yml", "deploy", "Terraform plan, guard, apply")["run"])
    assert 'terraform -chdir="$TF_DIR" plan' in run
    assert "apply -input=false -lock-timeout=5m tfplan" in run, "apply the guarded plan file"
    assert ".github/scripts/tfplan_guard.py" in text
    assert "envs/prod-iam" not in text, "prod-iam is applied by a human only"
    assert "TF_PROD_TFVARS_JSON may only set" in run, "limit the override keys"


def test_smoke_cron_follows_the_url_of_the_last_deploy() -> None:
    upload = next(
        s
        for s in _steps(_job("deploy.yml", "deploy"))
        if s.get("with", {}).get("name") == "endpoint-url"
    )
    assert upload["uses"].startswith("actions/upload-artifact@")
    smoke = _step("smoke-cron.yml", "smoke", "Smoke test")
    assert "--name endpoint-url" in smoke["run"]
    assert "^https://" in smoke["run"], "check the recorded URL before using it"
    assert _job("smoke-cron.yml", "smoke")["permissions"]["actions"] == "read"


def test_smoke_cron_checks_the_live_service_when_no_deploy_recorded_a_url() -> None:
    """No deploy.yml run ever succeeds in the hybrid deploy: without a fallback the daily smoke
    would fail, and open an issue, every day of judging."""
    step = _step("smoke-cron.yml", "smoke", "Smoke test")
    assert step["env"]["P2P_API_URL"] == "${{ vars.P2P_API_URL || 'https://paper2proof.com' }}"
    run = step["run"]
    target = run.index('echo "smoke target')
    assert '[[ "$P2P_API_URL" =~ ^https://' in run[:target], "the final URL, whatever its source"
    assert "jq -e" in run and "pipefail" in run, "a 200 from anything but the service is no pass"
    assert "--location" not in run and " -L " not in run
    assert "github.ref == 'refs/heads/main'" in str(_job("smoke-cron.yml", "smoke").get("if", ""))


def test_smoke_never_gets_the_admin_token() -> None:
    for workflow, job, name in (
        ("deploy.yml", "deploy", "Smoke test"),
        ("smoke-cron.yml", "smoke", "Smoke test"),
    ):
        env = _step(workflow, job, name).get("env", {})
        assert "P2P_ADMIN_TOKEN" not in env
        assert "P2P_SMOKE_INVITE" in env
    assert "P2P_ADMIN_TOKEN" not in (WORKFLOWS / "smoke-cron.yml").read_text(encoding="utf-8")


def test_ci_runs_every_gate_on_pull_requests() -> None:
    triggers = _triggers(WORKFLOWS / "ci.yml")
    assert "pull_request" in triggers
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    for command in (
        "make lint",
        "make test",
        "make tf-check",
        "make licenses",
        "make images",
        "npm run build",
    ):
        assert command in text, f"ci.yml does not run `{command}`"
    assert "--push" not in text and "skopeo" not in text, "CI never pushes images"


def test_smoke_cron_runs_daily_and_reports_failures() -> None:
    triggers = _triggers(WORKFLOWS / "smoke-cron.yml")
    assert triggers["schedule"] == [{"cron": "17 7 * * *"}]  # off the hour: fewer dropped runs
    assert not (triggers["workflow_dispatch"] or {}).get("inputs")  # no user input reaches a run:
    text = (WORKFLOWS / "smoke-cron.yml").read_text(encoding="utf-8")
    assert "deploy/smoke.sh" in text
    report = _job("smoke-cron.yml", "report")
    assert "failure" in str(report.get("if", ""))
    assert "smoke" in report.get("needs", [])


@pytest.mark.parametrize(
    "name",
    [
        "Terraform plan, guard, apply",
        "Replace the endpoint with the new digests",
        "Rollback to the previous deployment",
    ],
)
def test_long_steps_take_a_fresh_nebius_token_in_oidc_mode(name: str) -> None:
    """One token for the whole job lived up to ~2 h (push, terraform, endpoint, rollback):
    each later step asks for a fresh one before reading it (OIDC needs no stored secret)."""
    step = _step("deploy.yml", "deploy", name)
    run = str(step["run"])
    refresh = run.index('if [ "$NEBIUS_AUTH_MODE" = oidc ]; then')
    assert ".github/scripts/nebius_token.py" in run[refresh:]
    assert refresh < run.index('NEBIUS_IAM_TOKEN=$(cat "$RUNNER_TEMP/nebius.token")')
    assert "NEBIUS_SA_CREDENTIALS" not in yaml.safe_dump(step.get("env", {}))
    # A failed refresh never loses the earlier token (the script deletes its --out file on a
    # failure): it goes to a new file, which replaces the old one only on success.
    assert '--out "$RUNNER_TEMP/nebius.token.new"' in run
    assert 'mv -f "$RUNNER_TEMP/nebius.token.new" "$RUNNER_TEMP/nebius.token"' in run
    assert "::warning::" in run


def test_the_refreshed_token_file_is_removed_too() -> None:
    cleanup = str(_step("deploy.yml", "deploy", "Remove credentials")["run"])
    assert '"$RUNNER_TEMP/nebius.token.new"' in cleanup


def test_smoke_cron_runs_every_day_with_no_step_skipped() -> None:
    """Until 2026-12-28 the smoke ran only inside the judging window and passed while skipping,
    so the outage of 2026-12-24 went unreported (A-57). Every step runs on every schedule."""
    steps = _steps(_job("smoke-cron.yml", "smoke"))
    assert [s for s in steps if "if" in s] == []
    assert not [s for s in steps if s.get("id") == "window"]


@pytest.mark.skipif(not (BASH and shutil.which("jq")), reason="needs bash and jq")
@pytest.mark.parametrize(
    ("ready", "open_issue", "expected"),
    [
        ('{"checks":{},"warnings":["disk"]}', "", "issue create"),
        ('{"checks":{},"warnings":["disk"]}', "7", "issue comment 7"),
        ('{"checks":{},"warnings":[]}', "", None),
        ('{"checks":{}}', "", None),  # a release from before A-90
    ],
)
def test_a_disk_warning_opens_one_issue(
    tmp_path: Path, ready: str, open_issue: str, expected: str | None
) -> None:
    job = _job("smoke-cron.yml", "disk")
    assert job["needs"] == "smoke" and "disk" in _job("smoke-cron.yml", "report")["needs"]
    assert "!cancelled()" in job["if"]  # also when the smoke failed
    run = str(_steps(job)[0]["run"])
    fakes = (
        f"curl() {{ printf '%s' '{ready}'; }}\n"
        'gh() { echo "$*" >> calls; [ "$2" != list ] || printf %s "$OPEN"; }\n'
    )
    script = tmp_path / "step.sh"
    script.write_bytes((fakes + run).encode())
    env = {**os.environ, "P2P_API_URL": "https://x.test", "OPEN": open_issue}
    subprocess.run(  # noqa: S603 (our own workflow step, with fake commands)
        [str(BASH), "step.sh"], cwd=tmp_path, env=env, check=True, timeout=60
    )
    calls = (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    written = [c for c in calls.splitlines() if not c.startswith("issue list")]
    assert [c.startswith(expected or "-") for c in written] == ([True] if expected else [])

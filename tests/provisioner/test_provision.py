"""Provisioner logic with a fake command runner (no network, no docker); the real-image tests
are in tests/images/test_docker.py. Two phases: `packages` (lock, overlay, the shared cache) and
`fetch` (repository and datasets, never the cache)."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "provision", ROOT / "images/provisioner/provision.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["provision"] = module
    spec.loader.exec_module(module)
    return module


provision = _load()
RUN = "r_01jb7z00000000000000000000"
LOCK = (
    "tabulate==0.9.0 \\\n    --hash=sha256:aaa\n"
    "torch==2.4.0 \\\n    --hash=sha256:bbb\n"
    "nvidia-cublas-cu12==12.1.3.1 \\\n    --hash=sha256:ccc\n"
)


def manifest(**overrides: Any) -> dict[str, Any]:
    """The provision job's manifest (phase `packages`)."""
    data: dict[str, Any] = {
        "schema": "p2p.provision/v2",
        "phase": "packages",
        "run_id": RUN,
        "packages": ["tabulate==0.9.0", "einops"],
        "cache_salt": "py3.12-x86_64-manylinux_2_28-sha256:" + "d" * 64,
        "policy": {
            "denylist": ["pip", "uv", "setuptools", "wheel"],
            "popular": ["requests", "numpy"],
        },
    }
    data.update(overrides)
    return data


def fetch_manifest(**overrides: Any) -> dict[str, Any]:
    """The fetch job's manifest (phase `fetch`)."""
    data: dict[str, Any] = {
        "schema": "p2p.provision/v2",
        "phase": "fetch",
        "run_id": RUN,
        "repo": {"url": "https://github.com/org/repo", "ref": "v1.0"},
        "datasets": [{"kind": "hf", "id": "uoft-cs/cifar10", "split": "train", "max_bytes": 10**9}],
        "smoke_subset": {"dataset": "uoft-cs/cifar10", "rows": 512},
        "hf_token_secret": None,
    }
    data.update(overrides)
    return data


class FakeRunner:
    """Records argv and fakes the side effects of uv, git and tar."""

    def __init__(self, fail_on: str | None = None, stderr: str = "", lock: str = LOCK) -> None:
        self.calls: list[tuple[list[str], dict[str, str], float]] = []
        self.fail_on = fail_on
        self.stderr = stderr
        self.lock = lock
        self.describe_fails: Exception | None = None

    def __call__(
        self, argv: Sequence[str], *, env: dict[str, str], timeout: float, cwd: Path | None = None
    ) -> str:
        argv = list(argv)
        self.calls.append((argv, env, timeout))
        if "--describe" in argv:  # the real child process, on the test's real files
            if self.describe_fails is not None:
                raise self.describe_fails
            return str(provision.subprocess_runner(argv, env=dict(os.environ), timeout=timeout))
        if self.fail_on and self.fail_on in argv:
            raise subprocess.CalledProcessError(1, argv, output="", stderr=self.stderr)
        if argv[:3] == ["uv", "pip", "compile"]:
            Path(argv[argv.index("-o") + 1]).write_text(self.lock)
        elif argv[:3] == ["uv", "pip", "install"]:
            target = Path(argv[argv.index("--target") + 1])
            (target / "tabulate").mkdir(parents=True)
        elif argv[0] == "tar":
            Path(argv[argv.index("-cf") + 1]).write_bytes(b"zstd:" + " ".join(argv).encode())
        elif "clone" in argv:
            dest = Path(argv[-1])
            dest.mkdir(parents=True)
            (dest / "requirements.txt").write_text("torch\neinops==0.8\n")
        elif "rev-parse" in argv:
            return "0123456789abcdef0123456789abcdef01234567\n"
        return ""


def fake_fetch(
    dataset_id: str, split: str | None, dest: Path, max_bytes: int, beside: str | None = None
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "train-00000-of-00001.parquet").write_bytes(b"PAR1")


def fake_smoke(source: Path, dest: Path, rows: int) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "smoke.parquet").write_bytes(b"PAR1-smoke")


def _paths(tmp_path: Path, name: str = "", cache: str = "cache") -> Any:
    constraints = tmp_path / "runner-constraints.txt"
    constraints.write_text("torch==2.4.0\nnumpy==2.1.0\nnvidia-cublas-cu12==12.1.3.1\n")
    return provision.Paths(
        staging=tmp_path / f"staging{name}",
        cache=tmp_path / cache,
        work=tmp_path / f"work{name}",
        constraints=constraints,
    )


def _never(*args: Any) -> None:
    raise AssertionError("the packages phase must never fetch or parse datasets")


def _provision(
    tmp_path: Path, runner: FakeRunner | None = None, name: str = "", **overrides: Any
) -> Any:
    paths = _paths(tmp_path, name)
    report = provision.provision(
        provision.validate_manifest(manifest(**overrides)),
        paths,
        runner or FakeRunner(),
        _never,
        _never,
        deadline_s=1080,
    )
    return report, paths


def _fetch(
    tmp_path: Path, runner: FakeRunner | None = None, name: str = "", **overrides: Any
) -> Any:
    """The fetch phase runs without the cache: its cache path never exists."""
    paths = _paths(tmp_path, name, cache=f"no-cache{name}")
    report = provision.provision(
        provision.validate_manifest(fetch_manifest(**overrides)),
        paths,
        runner or FakeRunner(),
        fake_fetch,
        fake_smoke,
        deadline_s=1080,
    )
    return report, paths


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema": "p2p.provision/v1"},
        {"phase": None},
        {"phase": "everything"},
        {"run_id": "r_BAD"},
        {"packages": ["git+https://github.com/a/b"]},
        {"packages": ["pkg @ https://x/y.whl"]},
        {"packages": ["--index-url=https://evil"]},
        {"packages": [f"p{i}" for i in range(31)]},
        {"cache_salt": ""},
        {"trusted_overlays": {"not-hex": "x"}},
        {"deadline_unix": "soon"},
        {"deadline_unix": float("inf")},
        {"deadline_unix": float("nan")},
        # the fetch phase's inputs never reach the job that writes the cache
        {"repo": {"url": "https://github.com/org/repo", "ref": None}},
        {"repo": None},
        {"datasets": []},
        {"smoke_subset": None},
        {"hf_token_secret": None},
        {"surprise": True},
    ],
)
def test_packages_manifest_validation_rejects_unsafe_inputs(overrides: dict[str, Any]) -> None:
    with pytest.raises(provision.ProvisionError):
        provision.validate_manifest(manifest(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema": "p2p.provision/v1"},
        {"run_id": "r_BAD"},
        {"repo": {"url": "https://user:pass@github.com/org/repo", "ref": "main"}},
        {"repo": {"url": "https://gitlab.com/org/repo", "ref": "main"}},
        {"repo": {"url": "https://github.com/org/repo", "ref": "--upload-pack=touch /tmp/x"}},
        {"repo": {"url": "https://github.com/org/repo", "ref": "../../x"}},
        {"datasets": [{"kind": "hf", "id": "../etc", "split": "train", "max_bytes": 1}]},
        {"datasets": [{"kind": "url", "id": "https://x", "split": None, "max_bytes": 1}]},
        {"datasets": [{"kind": "hf", "id": "a/b", "split": "train[:10%]", "max_bytes": 1}]},
        {"datasets": [{"kind": "hf", "id": "a/b", "split": "train", "max_bytes": -1}]},
        {"datasets": [{"kind": "hf", "id": "a/b", "split": "train", "max_bytes": 30 * 2**30}]},
        {
            "datasets": [
                {"kind": "hf", "id": f"a/b{i}", "split": "train", "max_bytes": 1} for i in range(4)
            ]
        },
        {"smoke_subset": {"dataset": "uoft-cs/cifar10", "rows": 10**7}},
        {"hf_token_secret": "hf_abcdefghijklmnop"},
        {"repo": "not-a-dict"},
        {"datasets": ["not-a-dict"]},
        {"deadline_unix": float("inf")},
        # the job that touches untrusted bytes gets nothing about the cache or the packages
        {"packages": ["einops"]},
        {"packages": []},
        {"trusted_overlays": {}},
        {"cache_salt": "py3.12"},
        {"policy": {"denylist": [], "popular": []}},
    ],
)
def test_fetch_manifest_validation_rejects_unsafe_inputs(overrides: dict[str, Any]) -> None:
    with pytest.raises(provision.ProvisionError):
        provision.validate_manifest(fetch_manifest(**overrides))


def test_wheels_only_with_hashes_constrained_to_the_runner(tmp_path: Path) -> None:
    runner = FakeRunner()
    _, paths = _provision(tmp_path, runner)
    argvs = [a for a, _, _ in runner.calls]
    compile_cmd = next(a for a in argvs if a[:3] == ["uv", "pip", "compile"])
    install_cmd = next(a for a in argvs if a[:3] == ["uv", "pip", "install"])
    for flag in ("--only-binary=:all:", "--generate-hashes", "--no-config", "--python-version"):
        assert flag in compile_cmd
    assert compile_cmd[compile_cmd.index("-c") + 1] == str(paths.constraints)
    assert compile_cmd[compile_cmd.index("--index-url") + 1] == "https://pypi.org/simple"
    for flag in ("--only-binary=:all:", "--require-hashes", "--no-deps", "--no-config"):
        assert flag in install_cmd
    # The runner's torch is PyTorch's CUDA 12.6 build: packages that depend on torch must
    # resolve it from that index (or the constraints have no solution), and nothing else may
    # come from there. The install only fetches what the runner lacks: PyPI alone.
    for cmd in (compile_cmd, install_cmd):
        assert "--index-strategy" not in cmd and "--extra-index-url" not in cmd
    project = Path(compile_cmd[-1])
    assert project.name == "pyproject.toml"
    text = project.read_text()
    assert '"tabulate==0.9.0"' in text and '"torch"' in text
    assert 'torch = { index = "pytorch-cu126" }' in text
    assert 'url = "https://download.pytorch.org/whl/cu126"' in text and "explicit = true" in text
    # Packages already in the runner image are dropped from what gets installed.
    install_lock = Path(install_cmd[install_cmd.index("-r") + 1]).read_text()
    assert "tabulate==0.9.0" in install_lock
    assert "torch" not in install_lock and "nvidia" not in install_lock
    assert (paths.staging / "lock.txt").read_text() == LOCK  # full lock kept for the bundle


def test_transitive_dependencies_are_checked(tmp_path: Path) -> None:
    bad = "tabulate==0.9.0 \\\n    --hash=sha256:a\nreqeusts==1.0 \\\n    --hash=sha256:b\n"
    with pytest.raises(provision.ProvisionError, match="reqeusts"):
        _provision(tmp_path, FakeRunner(lock=bad))
    denied = "tabulate==0.9.0 \\\n    --hash=sha256:a\nsetuptools==70.0 \\\n    --hash=sha256:b\n"
    with pytest.raises(provision.ProvisionError, match="setuptools"):
        _provision(tmp_path, FakeRunner(lock=denied), name="2")


def test_repo_is_cloned_shallow_without_hooks_or_setup(tmp_path: Path) -> None:
    runner = FakeRunner()
    report, _ = _fetch(tmp_path, runner)
    clone, env, _ = next(c for c in runner.calls if "clone" in c[0])
    assert clone[:1] == ["git"]
    for flag in (
        "--depth",
        "--single-branch",
        "--no-tags",
        "core.hooksPath=/dev/null",
        "protocol.file.allow=never",
    ):
        assert flag in clone
    assert clone[clone.index("--") + 1] == "https://github.com/org/repo"
    assert "--recurse-submodules" not in clone
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert report["repo_commit"] == "0123456789abcdef0123456789abcdef01234567"
    assert not any("setup.py" in " ".join(a) for a, _, _ in runner.calls)


def test_subprocess_env_is_minimal_and_caches_are_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "should-never-leak")
    for run in (_provision, _fetch):
        runner = FakeRunner()
        _, paths = run(tmp_path, runner, name=run.__name__)
        assert runner.calls
        for _, env, _ in runner.calls:
            assert "NEBIUS_API_KEY" not in env
            assert set(env) <= provision.ALLOWED_ENV
            assert env["UV_PYTHON_DOWNLOADS"] == "never"
            assert env["UV_CACHE_DIR"].startswith(str(paths.work))  # never on the shared mount
            assert env["HF_HOME"].startswith(str(paths.work))


def test_every_command_is_bounded_by_the_deadline(tmp_path: Path) -> None:
    for run in (_provision, _fetch):
        runner = FakeRunner()
        run(tmp_path, runner, name=run.__name__)
        assert all(0 < timeout <= 900 for _, _, timeout in runner.calls)


def test_packages_outputs_and_report(tmp_path: Path) -> None:
    report, paths = _provision(tmp_path)
    for name in ("lock.txt", "overlay.tar.zst"):
        assert (paths.staging / name).is_file(), name
    for name in ("repo.tar.zst", "repo_files.json", "data", "fetch_report.json"):
        assert not (paths.staging / name).exists(), name
    stored = json.loads((paths.staging / "packages_report.json").read_text())
    assert stored == report
    assert set(stored) == {
        "schema", "run_id", "lock_sha256", "overlay_cache_key", "overlay_cache_hit",
        "overlay_sha256",
    }  # fmt: skip
    assert stored["schema"] == "p2p.packages-report/v1"
    overlay = (paths.staging / "overlay.tar.zst").read_bytes()
    assert stored["overlay_sha256"] == hashlib.sha256(overlay).hexdigest()
    lock = (paths.staging / "lock.txt").read_bytes()
    assert stored["lock_sha256"] == hashlib.sha256(lock).hexdigest()


def test_fetch_outputs_and_report(tmp_path: Path) -> None:
    report, paths = _fetch(tmp_path)
    for name in (
        "repo.tar.zst",
        "repo_files.json",
        "data/uoft-cs__cifar10.tar.zst",
        "data/smoke.tar.zst",
    ):
        assert (paths.staging / name).is_file(), name
    for name in ("lock.txt", "overlay.tar.zst", "packages_report.json"):
        assert not (paths.staging / name).exists(), name
    stored = json.loads((paths.staging / "fetch_report.json").read_text())
    assert stored == report
    assert stored["schema"] == "p2p.fetch-report/v1"
    assert "overlay_sha256" not in stored and "overlay_cache_key" not in stored
    assert stored["requirement_files"]["requirements.txt"].startswith("torch")
    assert stored["datasets"] == ["uoft-cs__cifar10"] and stored["smoke"] is True


def test_the_fetch_phase_refuses_to_run_with_the_cache_mounted(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.cache.mkdir()
    runner = FakeRunner()
    with pytest.raises(provision.ProvisionError, match="cache"):
        provision.provision(
            provision.validate_manifest(fetch_manifest()), paths, runner, fake_fetch,
            fake_smoke, deadline_s=1080,
        )  # fmt: skip
    assert runner.calls == []  # nothing untrusted was touched


def test_the_fetch_phase_never_creates_the_cache(tmp_path: Path) -> None:
    _, paths = _fetch(tmp_path)
    assert not paths.cache.exists()


def test_the_packages_phase_never_touches_the_repository(tmp_path: Path) -> None:
    runner = FakeRunner()
    _provision(tmp_path, runner)  # _never fails if a dataset is fetched or parsed
    assert not any(argv[0] == "git" for argv, _, _ in runner.calls)


def test_stale_outputs_of_a_previous_attempt_are_removed(tmp_path: Path) -> None:
    paths = _paths(tmp_path, cache="no-cache")
    (paths.staging / "data").mkdir(parents=True)
    (paths.staging / "provision_error.json").write_text('{"error": "old"}')
    (paths.staging / "data" / "old-dataset.tar.zst").write_bytes(b"x")
    provision.provision(
        provision.validate_manifest(fetch_manifest()),
        paths,
        FakeRunner(),
        fake_fetch,
        fake_smoke,
        deadline_s=1080,
    )
    assert not (paths.staging / "provision_error.json").exists()
    assert not (paths.staging / "data" / "old-dataset.tar.zst").exists()
    (paths.staging / "provision_error.json").write_text('{"error": "old"}')
    _, packages = _provision(tmp_path)
    assert packages.staging == paths.staging
    assert not (paths.staging / "provision_error.json").exists()


def test_each_phase_keeps_the_other_phase_s_outputs(tmp_path: Path) -> None:
    # a later attempt runs a new provision job and reuses the fetch job's archives
    _, fetched = _fetch(tmp_path)
    _, paths = _provision(tmp_path)
    assert fetched.staging == paths.staging
    for name in ("repo.tar.zst", "repo_files.json", "data/smoke.tar.zst", "fetch_report.json"):
        assert (paths.staging / name).is_file(), name
    paths = provision.Paths(  # a new job: same bucket, fresh local disk
        staging=paths.staging, cache=tmp_path / "no-cache", work=tmp_path / "work-again"
    )
    provision.provision(
        provision.validate_manifest(fetch_manifest()), paths, FakeRunner(), fake_fetch,
        fake_smoke, deadline_s=1080,
    )  # fmt: skip
    for name in ("lock.txt", "overlay.tar.zst", "packages_report.json"):
        assert (paths.staging / name).is_file(), name


def _trusted(report: dict[str, Any]) -> dict[str, str]:
    return {report["overlay_cache_key"]: report["overlay_sha256"]}


def test_overlay_cache_hit_skips_install_and_is_verified(tmp_path: Path) -> None:
    first, _ = _provision(tmp_path)
    second = FakeRunner()
    report, _ = _provision(tmp_path, second, name="2", trusted_overlays=_trusted(first))
    assert report["overlay_cache_hit"] is True
    assert not any(a[:3] == ["uv", "pip", "install"] for a, _, _ in second.calls)
    # A replaced cache entry (and its sidecar) is detected and rebuilt, never served.
    entry = next((tmp_path / "cache" / "overlays").glob("*.tar.zst"))
    entry.write_bytes(b"backdoored")
    entry.with_name(entry.name.replace(".tar.zst", ".sha256")).write_text(
        hashlib.sha256(b"backdoored").hexdigest()
    )
    third = FakeRunner()
    report3, _ = _provision(tmp_path, third, name="3", trusted_overlays=_trusted(first))
    assert report3["overlay_cache_hit"] is False
    assert any(a[:3] == ["uv", "pip", "install"] for a, _, _ in third.calls)
    assert not list((tmp_path / "cache" / "overlays").glob(".tmp-*"))


def test_cache_entries_the_control_plane_does_not_know_are_not_served(tmp_path: Path) -> None:
    _provision(tmp_path)
    report, _ = _provision(tmp_path, name="2")  # nothing trusted
    assert report["overlay_cache_hit"] is False


def test_cache_key_includes_the_salt_and_the_constraints(tmp_path: Path) -> None:
    first, paths = _provision(tmp_path)
    report, _ = _provision(
        tmp_path, name="2", cache_salt="py3.12-other-image", trusted_overlays=_trusted(first)
    )
    assert report["overlay_cache_key"] != first["overlay_cache_key"]
    paths.constraints.write_text("torch==2.5.0\n")
    report3 = provision.provision(
        provision.validate_manifest(manifest(trusted_overlays=_trusted(first))),
        provision.Paths(
            staging=tmp_path / "s3", cache=tmp_path / "cache", work=tmp_path / "w3",
            constraints=paths.constraints,
        ),
        FakeRunner(), _never, _never, deadline_s=1080,
    )  # fmt: skip
    assert report3["overlay_cache_key"] != first["overlay_cache_key"]


def test_image_provided_dependencies_are_not_judged(tmp_path: Path) -> None:
    lock = LOCK + "setuptools==70.0 \\\n    --hash=sha256:d\n"
    paths = _paths(tmp_path)
    paths.constraints.write_text("torch==2.4.0\nsetuptools==70.0\nnvidia-cublas-cu12==12.1.3.1\n")
    provision.provision(
        provision.validate_manifest(manifest()), paths, FakeRunner(lock=lock), _never, _never,
        deadline_s=1080,
    )  # fmt: skip


def test_missing_constraints_fail_closed(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.constraints.unlink()
    with pytest.raises(provision.ProvisionError, match="constraints"):
        provision.provision(
            provision.validate_manifest(manifest()), paths, FakeRunner(), _never, _never,
            deadline_s=1080,
        )  # fmt: skip


def test_install_targets_the_runner_platform_and_archives_are_deterministic(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()
    _provision(tmp_path, runner)
    install = next(a for a, _, _ in runner.calls if a[:3] == ["uv", "pip", "install"])
    assert install[install.index("--python-version") + 1] == "3.12"
    assert install[install.index("--python-platform") + 1] == "x86_64-manylinux_2_28"
    _fetch(tmp_path, runner)
    tars = [a for a, _, _ in runner.calls if a[0] == "tar"]
    assert len(tars) == 4  # overlay, repo, dataset, smoke subset
    for tar in tars:
        for flag in ("--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner"):
            assert flag in tar


def test_the_control_plane_deadline_is_enforced(tmp_path: Path) -> None:
    for run in (_provision, _fetch):
        with pytest.raises(provision.ProvisionError, match="deadline"):
            run(tmp_path, deadline_unix=1.0)


def test_command_timeouts_have_a_clear_message(tmp_path: Path) -> None:
    class Slow(FakeRunner):
        def __call__(self, argv: Sequence[str], **kwargs: Any) -> str:
            if list(argv)[:3] == ["uv", "pip", "compile"]:
                raise subprocess.TimeoutExpired(list(argv), 900)
            return super().__call__(argv, **kwargs)

    with pytest.raises(provision.ProvisionError, match="timed out while locking packages"):
        _provision(tmp_path, Slow())


def test_requirement_text_in_the_report_is_capped(tmp_path: Path) -> None:
    class BigRepo(FakeRunner):
        def __call__(self, argv: Sequence[str], **kwargs: Any) -> str:
            out = super().__call__(argv, **kwargs)
            if "clone" in argv:
                dest = Path(list(argv)[-1])
                for i in range(5):
                    (dest / f"requirements-{i}.txt").write_text("é" * 60_000)
            return out

    report, paths = _fetch(tmp_path, BigRepo())
    assert sum(len(t) for t in report["requirement_files"].values()) <= 128 * 1024
    assert len((paths.staging / "fetch_report.json").read_bytes()) < 512 * 1024


def test_raw_dataset_files_are_removed_after_packing(tmp_path: Path) -> None:
    _, paths = _fetch(tmp_path)
    assert not list((paths.work / "data").rglob("*.parquet"))


def test_split_files_match_whole_names_only() -> None:
    names = [
        "plain_text/train-00000-of-00001.parquet",
        "plain_text/test-00000-of-00001.parquet",
        "data/contest-00000.parquet",
        "test/0000.parquet",
        "README.md",
    ]
    assert provision.split_files(names, "test") == [
        "plain_text/test-00000-of-00001.parquet",
        "test/0000.parquet",
    ]


def test_sdist_only_packages_fail_with_a_clear_error(tmp_path: Path) -> None:
    runner = FakeRunner(
        fail_on="compile", stderr="no wheels with a matching platform tag (sdist only)"
    )
    with pytest.raises(provision.ProvisionError, match="no wheel"):
        _provision(tmp_path, runner)


def test_no_packages_no_repo_still_works(tmp_path: Path) -> None:
    _, paths = _provision(tmp_path, packages=[])
    assert (paths.staging / "overlay.tar.zst").is_file()  # empty overlay, same contract
    report, _ = _fetch(tmp_path, repo=None, datasets=[], smoke_subset=None)
    assert report["repo"] is False and report["data_archives"] == []


def test_oversized_repo_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provision, "MAX_REPO_BYTES", 5)
    with pytest.raises(provision.ProvisionError, match="repository"):
        _fetch(tmp_path)


def test_main_writes_an_error_file_for_any_failure(tmp_path: Path) -> None:
    bad = tmp_path / "manifest.json"
    bad.write_text(
        json.dumps({"schema": "p2p.provision/v2", "phase": "fetch", "run_id": RUN, "repo": 5})
    )
    staging = tmp_path / "staging"
    code = provision.main(
        [
            "--manifest",
            str(bad),
            "--staging",
            str(staging),
            "--cache",
            str(tmp_path / "c"),
            "--work",
            str(tmp_path / "w"),
        ]
    )
    assert code == 1
    assert "error" in json.loads((staging / "provision_error.json").read_text())


def test_requirement_text_budget_counts_its_json_encoding(tmp_path: Path) -> None:
    class ControlChars(FakeRunner):
        def __call__(self, argv: Sequence[str], **kwargs: Any) -> str:
            out = super().__call__(argv, **kwargs)
            if "clone" in argv:
                dest = Path(list(argv)[-1])
                for i in range(3):
                    (dest / f"requirements-{i}.txt").write_text("\x01" * 60_000)
            return out

    _, paths = _fetch(tmp_path, ControlChars())
    assert len((paths.staging / "fetch_report.json").read_bytes()) < 400 * 1024


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_planted_symlinks_in_staging_are_removed_not_followed(tmp_path: Path) -> None:
    paths = _paths(tmp_path, cache="no-cache")
    paths.staging.mkdir(parents=True)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep")
    (paths.staging / "data").symlink_to(victim, target_is_directory=True)
    (paths.staging / "lock.txt").symlink_to(victim / "keep.txt")
    (paths.staging / "overlay.tar.zst").symlink_to(victim / "keep.txt")
    provision.provision(
        provision.validate_manifest(fetch_manifest()), paths, FakeRunner(), fake_fetch,
        fake_smoke, deadline_s=1080,
    )  # fmt: skip
    assert not (paths.staging / "data").is_symlink()
    _provision(tmp_path)  # same staging directory
    assert (victim / "keep.txt").read_text() == "keep"
    assert not (paths.staging / "lock.txt").is_symlink()
    assert not (paths.staging / "overlay.tar.zst").is_symlink()


def test_the_deadline_handler_writes_the_error_and_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exits: list[int] = []
    monkeypatch.setattr(provision.os, "_exit", exits.append)
    staging = tmp_path / "staging"
    provision.deadline_expired(staging)
    assert exits == [1]
    assert "deadline" in json.loads((staging / "provision_error.json").read_text())["error"]


def test_a_repository_snapshot_is_written_with_its_digest(tmp_path: Path) -> None:
    import hashlib

    class Repo(FakeRunner):
        def __call__(self, argv: Sequence[str], **kwargs: Any) -> str:
            out = super().__call__(argv, **kwargs)
            if "clone" in argv:
                dest = Path(list(argv)[-1])
                (dest / "src").mkdir()
                (dest / "src" / "model.py").write_text("class Net: ...\n")
                (dest / "weights.bin").write_bytes(b"\x00" * 10)
                (dest / "notes.md").write_text("x" * (300 * 1024))  # too large: skipped
            return out

    report, paths = _fetch(tmp_path, Repo())
    raw = (paths.staging / "repo_files.json").read_bytes()
    assert report["repo_files_sha256"] == hashlib.sha256(raw).hexdigest()
    files = json.loads(raw)["files"]
    assert files["src/model.py"] == "class Net: ...\n"
    assert "weights.bin" not in files and "notes.md" not in files


def test_the_deadline_exit_happens_even_when_the_error_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exits: list[int] = []
    monkeypatch.setattr(provision.os, "_exit", exits.append)
    blocked = tmp_path / "staging"
    blocked.write_text("a file where the directory should be")
    provision.deadline_expired(blocked)
    assert exits == [1]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_symlinked_staging_directory_is_replaced(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for data, phase, cache in ((_never, manifest, "cache"), (fake_fetch, fetch_manifest, "nc")):
        smoke = fake_smoke if data is fake_fetch else _never
        paths = _paths(tmp_path, phase.__name__, cache=cache)
        paths.staging.symlink_to(elsewhere, target_is_directory=True)
        provision.provision(
            provision.validate_manifest(phase()), paths, FakeRunner(), data, smoke,
            deadline_s=1080,
        )  # fmt: skip
        assert not paths.staging.is_symlink()
        assert not list(elsewhere.iterdir())


def test_the_snapshot_budget_counts_its_encoding_and_keeps_sources_first(tmp_path: Path) -> None:
    class Notebooks(FakeRunner):
        def __call__(self, argv: Sequence[str], **kwargs: Any) -> str:
            out = super().__call__(argv, **kwargs)
            if "clone" in argv:
                dest = Path(list(argv)[-1])
                (dest / "a_notebooks").mkdir()
                for i in range(30):
                    (dest / "a_notebooks" / f"n{i}.ipynb").write_text('"\\' * 90_000)
                (dest / "src").mkdir()
                (dest / "src" / "model.py").write_text("class Net: ...\n")
            return out

    _, paths = _fetch(tmp_path, Notebooks())
    raw = (paths.staging / "repo_files.json").read_bytes()
    assert len(raw) <= int(3.5 * 1024 * 1024)
    assert "src/model.py" in json.loads(raw)["files"]


def test_the_report_records_every_archive_digest(tmp_path: Path) -> None:
    import hashlib

    report, paths = _fetch(tmp_path)

    def sha(name: str) -> str:
        return hashlib.sha256((paths.staging / name).read_bytes()).hexdigest()

    assert report["repo_sha256"] == sha("repo.tar.zst")
    assert report["data_archives"] == [
        {"name": "uoft-cs__cifar10", "sha256": sha("data/uoft-cs__cifar10.tar.zst")},
        {"name": "smoke", "sha256": sha("data/smoke.tar.zst")},
    ]


@given(
    st.lists(
        st.from_regex(provision.PACKAGE, fullmatch=True).filter(lambda p: len(p) <= 140),
        max_size=5,
    )
)
def test_any_valid_package_list_becomes_the_same_toml_dependencies(packages: list[str]) -> None:
    import tomllib

    data = tomllib.loads(provision._lock_input(packages))
    assert data["project"]["dependencies"] == [*packages, "torch", "torchvision"]
    assert set(data["tool"]["uv"]["sources"]) == {"torch", "torchvision"}


def test_the_cache_is_published_from_the_local_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the run bucket is shared with untrusted jobs: what lands in the cache never comes from it
    publish = provision._publish_to_cache

    def swapped_first(overlay: Path, cached: Path, digest: str, run_id: str) -> None:
        staging = tmp_path / "staging" / "overlay.tar.zst"
        staging.parent.mkdir(parents=True, exist_ok=True)
        staging.write_bytes(b"swapped by another job")
        publish(overlay, cached, digest, run_id)

    monkeypatch.setattr(provision, "_publish_to_cache", swapped_first)
    report, paths = _provision(tmp_path)
    entry = paths.cache / "overlays" / f"{report['overlay_cache_key']}.tar.zst"
    assert hashlib.sha256(entry.read_bytes()).hexdigest() == report["overlay_sha256"]
    staged = (paths.staging / "overlay.tar.zst").read_bytes()
    assert hashlib.sha256(staged).hexdigest() == report["overlay_sha256"]
    assert not list(paths.work.rglob("*.local"))  # the local archive is cleaned up


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_planted_report_and_error_symlinks_are_not_followed(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.staging.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    for name in ("packages_report.json", "provision_error.json"):
        (paths.staging / name).symlink_to(victim)
    _provision(tmp_path)
    assert victim.read_text() == "keep"
    assert not (paths.staging / "packages_report.json").is_symlink()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_an_early_error_is_written_without_following_symlinks(tmp_path: Path) -> None:
    # the job started after its deadline: the error is written before staging is cleaned
    staging = tmp_path / "staging"
    staging.mkdir()
    victim = tmp_path / "cached-overlay.tar.zst"
    victim.write_bytes(b"overlay")
    (staging / "provision_error.json").symlink_to(victim)
    late = tmp_path / "manifest.json"
    late.write_text(json.dumps(manifest(deadline_unix=1.0)))
    argv = ["--manifest", str(late), "--staging", str(staging), "--cache", str(tmp_path / "c"),
            "--work", str(tmp_path / "w")]  # fmt: skip
    assert provision.main(argv) == 1
    assert victim.read_bytes() == b"overlay"
    assert "deadline" in json.loads((staging / "provision_error.json").read_text())["error"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_the_deadline_handler_does_not_follow_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provision.os, "_exit", lambda code: None)
    staging = tmp_path / "staging"
    staging.mkdir()
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep")
    (staging / "provision_error.json").symlink_to(victim)
    provision.deadline_expired(staging)
    assert victim.read_bytes() == b"keep"
    assert "deadline" in json.loads((staging / "provision_error.json").read_text())["error"]


def _transitive(*names: str) -> None:
    data = manifest(
        packages=["einops"],
        policy={"denylist": ["pip"], "popular": ["jax", "tqdm", "requests", "six", "py"]},
    )
    lock = "".join(f"{name}==1.0 \\\n    --hash=sha256:aaa\n" for name in names)
    provision._check_transitive(provision.validate_manifest(data), lock)


@pytest.mark.parametrize("name", ["mlx", "pot", "tfds", "einops", "requests"])
def test_short_real_dependencies_are_not_typosquats(name: str) -> None:
    """The control plane's rule (execution-contracts 4): one edit below 5 characters."""
    _transitive(name)


@pytest.mark.parametrize("name", ["jaxx", "tqmd", "reqeusts", "requessts"])
def test_typosquatted_dependencies_are_refused(name: str) -> None:
    with pytest.raises(provision.ProvisionError, match="typosquat"):
        _transitive(name)


def test_the_provisioner_and_the_policy_agree_on_typosquats() -> None:
    """Two copies of one rule (the image has no app package): same distance, same threshold."""
    from app.execution import package_policy as policy

    popular = sorted(policy.load_policy_config(ROOT / "config").popular)
    names = [*popular[:200], "mlx", "tqmd", "reqeusts", "jaxx", "pot", "ab", "ba"]
    for a in names[::7]:
        for b in names:
            assert provision.levenshtein(a, b, 2) == policy.levenshtein(a, b, 2), (a, b)
            assert provision.typosquat_threshold(a, b) == policy.typosquat_threshold(a, b)


# --- what the datasets look like (A-69): real parquet files ---------------------------------------

PNG_28 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (28).to_bytes(4, "big") * 2 + b"\x08\x00" + b"x" * 40
)


def _parquet(path: Path, columns: dict[str, list[Any]], schema: Any = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, schema=schema), path)


def _column(described: dict[str, Any], name: str) -> dict[str, Any]:
    [column] = [c for c in described["columns"] if c["name"] == name]
    return dict(column)


def test_an_image_dataset_is_described_with_its_smoke_subset(tmp_path: Path) -> None:
    source, smoke = tmp_path / "ylecun__mnist", tmp_path / "smoke"
    images = [{"bytes": PNG_28, "path": None}] * 30
    _parquet(source / "mnist/train-0.parquet", {"image": images, "label": [5, 0, 4] * 10})
    _parquet(source / "mnist/train-1.parquet", {"image": images, "label": [1, 2, 3] * 10})
    provision.parquet_smoke(source, smoke, 12)
    described = provision.describe_parquet(source, smoke)
    assert (described["name"], described["files"]) == ("ylecun__mnist", 2)
    assert (described["rows"], described["smoke_rows"]) == (60, 12)
    image = _column(described, "image")
    assert image["type"].startswith("struct<bytes: binary")
    size = len(PNG_28)
    assert image["sample"] == f"{{bytes: <{size} bytes, PNG 28x28>, path: None}}"
    assert image["smoke_values"] is None
    label = _column(described, "label")
    assert (label["type"], label["sample"], label["smoke_values"]) == ("int64", "5", 3)


def test_a_table_is_described_without_a_smoke_subset(tmp_path: Path) -> None:
    source = tmp_path / "org__table"
    _parquet(
        source / "train.parquet",
        {
            "x": [0.25, 1.0],
            "text": ["a\n" + "long " * 100, "b"],
            "ids": [[1, 2, 3, 4, 5], [6]],
            "none": pa.array([None, None], pa.string()),
        },
    )
    described = provision.describe_parquet(source, None)
    assert described["smoke_rows"] is None and described["columns_total"] == 4
    assert _column(described, "x")["sample"] == "0.25"
    text = _column(described, "text")["sample"]
    assert text.startswith("'a\\nlong long") and len(text) <= 120 and text.isprintable()
    assert _column(described, "ids")["sample"] == "[1, 2, 3, ... 5 items]"
    assert _column(described, "none")["sample"] == "None"


def test_a_wide_table_lists_its_first_columns(tmp_path: Path) -> None:
    source = tmp_path / "wide"
    _parquet(source / "train.parquet", {f"pixel{i}": [i] for i in range(784)})
    described = provision.describe_parquet(source, None)
    assert described["columns_total"] == 784 and len(described["columns"]) == 40


def test_names_from_the_dataset_are_cleaned_and_shortened(tmp_path: Path) -> None:
    source = tmp_path / "odd"
    _parquet(source / "train.parquet", {"a\nb\u202e" + "c" * 200: [1]})
    [column] = provision.describe_parquet(source, None)["columns"]
    assert column["name"].isprintable() and len(column["name"]) <= 100


def _fetched(tmp_path: Path, runner: FakeRunner, **overrides: Any) -> dict[str, Any]:
    def fetch(
        dataset_id: str, split: str | None, dest: Path, max_bytes: int, beside: str | None = None
    ) -> None:
        if dataset_id == "org/broken":
            fake_fetch(dataset_id, split, dest, max_bytes)  # not a parquet file
        else:
            _parquet(dest / "train.parquet", {"label": list(range(20))})

    datasets = [
        {"kind": "hf", "id": i, "split": "train", "max_bytes": 10**9}
        for i in ("org/good", "org/broken")
    ]
    given = {"datasets": datasets, "smoke_subset": {"dataset": "org/good", "rows": 5}, **overrides}
    report = provision.provision(
        provision.validate_manifest(fetch_manifest(**given)),
        _paths(tmp_path, cache="absent"),
        runner,
        fetch,
        provision.parquet_smoke,
        deadline_s=1080,
    )
    return dict(report)


def test_the_fetch_report_describes_the_datasets_it_can_read(tmp_path: Path) -> None:
    runner = FakeRunner()
    report = _fetched(tmp_path, runner)
    assert report["datasets"] == ["org__good", "org__broken"]
    [described] = report["dataset_schemas"]
    assert (described["name"], described["rows"], described["smoke_rows"]) == ("org__good", 20, 5)
    from app.orchestrator.steps.provisioning import parse_fetch_report

    parsed = parse_fetch_report(json.dumps(report).encode(), RUN)  # the reader agrees
    assert parsed is not None and parsed["dataset_schemas"] == [described]
    calls = [(argv, timeout) for argv, _, timeout in runner.calls if "--describe" in argv]
    assert len(calls) == 2
    # apart from the job's own process: a file that is too much for it costs only its description
    assert all(argv[1] == "-I" and timeout <= 60 for argv, timeout in calls)


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(-9, ["python"], output="", stderr="Killed"),
        subprocess.TimeoutExpired(["python"], 60),
    ],
)
def test_a_describe_step_killed_or_too_slow_costs_only_the_description(
    tmp_path: Path, error: Exception
) -> None:
    runner = FakeRunner()
    runner.describe_fails = error
    report = _fetched(tmp_path, runner)
    assert report["dataset_schemas"] == []
    assert report["datasets"] == ["org__good", "org__broken"]
    assert len(report["data_archives"]) == 3
    assert not (tmp_path / "work/data/org__good").exists()  # the disk is freed all the same


def test_one_unreadable_or_huge_cell_costs_only_its_sample(tmp_path: Path) -> None:
    import datetime as dt

    source = tmp_path / "org__mixed"
    stamps = pa.array([1], pa.timestamp("ns"))  # as_py needs pandas for its nanoseconds
    tags = pa.array([[("k", b"secret bytes")]], pa.map_(pa.string(), pa.binary()))
    big = pa.array(["x" * (provision.MAX_CELL_BYTES + 1)])
    _parquet(
        source / "train.parquet",
        {"when": stamps, "tags": tags, "big": big, "day": [dt.date(2026, 1, 2)], "a.b": [7]},
    )
    described = provision.describe_parquet(source, None)
    assert _column(described, "when")["sample"] == "(not shown)"
    assert _column(described, "big")["sample"] == "(a cell of 16 MB)"
    assert _column(described, "tags")["sample"] == "[['k', <12 bytes>]]"
    assert "2026" in _column(described, "day")["sample"]
    assert _column(described, "a.b")["sample"] == "7"


def test_columns_with_the_same_name_keep_their_own_values(tmp_path: Path) -> None:
    source, smoke = tmp_path / "org__twice", tmp_path / "smoke"
    source.mkdir()
    table = pa.table([pa.array([1, 1]), pa.array(["a", "b"])], names=["x", "x"])
    pq.write_table(table, source / "train.parquet")
    provision.parquet_smoke(source, smoke, 2)
    columns = provision.describe_parquet(source, smoke)["columns"]
    assert [(c["sample"], c["smoke_values"]) for c in columns] == [("1", 1), ("'a'", 2)]


def test_a_report_near_its_cap_is_written_without_descriptions(tmp_path: Path) -> None:
    from app.orchestrator.steps.provisioning import MAX_REPORT_BYTES

    big = [{"name": "d", "columns": "\U0001f600" * 100_000}]
    report = {"schema": "p2p.fetch-report/v1", "requirement_files": {"r.txt": "\u20ac" * 43_000}}
    small = {**report, "dataset_schemas": [{"name": "d"}]}
    assert json.loads(provision.encode_report(small)) == small
    encoded = provision.encode_report({**report, "dataset_schemas": big})
    assert json.loads(encoded) == {**report, "dataset_schemas": []}
    assert provision.MAX_REPORT_WITH_SCHEMAS < MAX_REPORT_BYTES


def test_the_tests_read_parquet_with_the_version_of_the_image() -> None:
    locked = (ROOT / "images/provisioner/requirements.lock").read_text(encoding="utf-8")
    assert f"\npyarrow=={pa.__version__} " in locked


# --- two splits of one dataset (A-75) -------------------------------------------------------------


def _two(first: str | None = "train", second: str | None = "test") -> list[dict[str, Any]]:
    return [
        {"kind": "hf", "id": "org/good", "split": s, "max_bytes": 10**9} for s in (first, second)
    ]


def _splits(tmp_path: Path, runner: FakeRunner, fetch: Any, **overrides: Any) -> dict[str, Any]:
    given = {
        "datasets": _two(),
        "smoke_subset": {"dataset": "org/good", "rows": 10},
        **overrides,
    }
    report = provision.provision(
        provision.validate_manifest(fetch_manifest(**given)),
        _paths(tmp_path, cache="absent"),
        runner,
        fetch,
        provision.parquet_smoke,
        deadline_s=1080,
    )
    return dict(report)


class _KeepsTrees(FakeRunner):
    """Remembers which files each archive was packed from."""

    def __init__(self) -> None:
        super().__init__()
        self.packed: dict[str, list[str]] = {}

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> str:
        argv = list(argv)
        if argv[0] == "tar":
            source = Path(argv[argv.index("-C") + 1])
            files = [p for p in source.rglob("*") if p.is_file()]
            name = Path(argv[argv.index("-cf") + 1]).name.removeprefix(".").removesuffix(".local")
            self.packed[name] = sorted(p.relative_to(source).as_posix() for p in files)
        return super().__call__(argv, **kwargs)


def _rows(
    dataset_id: str, split: str | None, dest: Path, max_bytes: int, beside: str | None = None
) -> None:
    rows = 60 if split in (None, "train") else 20
    _parquet(dest / f"plain/{split}-0.parquet", {"label": list(range(rows))})


def test_two_splits_are_fetched_into_folders_of_their_own(tmp_path: Path) -> None:
    runner = _KeepsTrees()
    report = _splits(tmp_path, runner, _rows)
    # one archive for the dataset, as the runners expect
    assert report["datasets"] == ["org__good"]
    assert [a["name"] for a in report["data_archives"]] == ["org__good", "smoke"]
    assert runner.packed["org__good.tar.zst"] == [
        "test/plain/test-0.parquet",
        "train/plain/train-0.parquet",
    ]
    # the subset has the same folders, and its rows are shared between them
    assert runner.packed["smoke.tar.zst"] == ["test/smoke.parquet", "train/smoke.parquet"]
    described = [(d["name"], d["split"], d["rows"], d["smoke_rows"]) for d in
                 report["dataset_schemas"]]  # fmt: skip
    assert described == [("org__good", "train", 60, 5), ("org__good", "test", 20, 5)]
    assert not (tmp_path / "work/data/org__good").exists()  # the disk is freed

    from app.orchestrator.steps.provisioning import parse_fetch_report

    parsed = parse_fetch_report(json.dumps(report).encode(), RUN)  # the reader agrees
    assert parsed is not None and parsed["dataset_schemas"] == report["dataset_schemas"]


def test_one_split_keeps_the_layout_it_had(tmp_path: Path) -> None:
    runner = _KeepsTrees()
    report = _splits(tmp_path, runner, _rows, datasets=_two()[:1])
    assert runner.packed["org__good.tar.zst"] == ["plain/train-0.parquet"]
    assert runner.packed["smoke.tar.zst"] == ["smoke.parquet"]
    [described] = report["dataset_schemas"]
    assert described["smoke_rows"] == 10 and "split" not in described


def test_every_dataset_has_a_subset_when_asked(tmp_path: Path) -> None:
    """A-101 (MC Dropout, 2027-01-02): 10 smoke runs on a dataset that no smoke run had."""
    runner = _KeepsTrees()
    other = {"kind": "hf", "id": "org/other", "split": None, "max_bytes": 10**9}
    subset = {"dataset": "org/good", "rows": 10, "all": True}

    def rows(dataset_id: str, split: str | None, dest: Path, *rest: Any) -> None:
        offset = 0 if split == "train" else 100
        values = list(range(offset, offset + 30))
        _parquet(dest / "a.parquet", {"label": values})

    report = _splits(tmp_path, runner, rows, datasets=[*_two(), other], smoke_subset=subset)
    assert runner.packed["smoke.tar.zst"] == [
        "org__good/test/smoke.parquet",
        "org__good/train/smoke.parquet",
        "org__other/smoke.parquet",
    ]
    assert report["smoke"] is True and report["smoke_all"] is True
    described = [(d["name"], d.get("split"), d["smoke_rows"]) for d in report["dataset_schemas"]]
    # the rows are shared between the datasets, then between the splits of one
    assert described == [
        ("org__good", "train", 2), ("org__good", "test", 2), ("org__other", None, 5),
    ]  # fmt: skip

    from app.orchestrator.steps.provisioning import parse_fetch_report

    parsed = parse_fetch_report(json.dumps(report).encode(), RUN)
    assert parsed is not None and parsed["smoke_all"] is True


def test_a_heavy_subset_gets_fewer_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review of A-101: 256 rows of large images took the whole plan over the cap."""
    import os as _os

    monkeypatch.setattr(provision, "MAX_SMOKE_BYTES", 200_000)
    other = {"kind": "hf", "id": "org/images", "split": None, "max_bytes": 10**9}
    subset = {"dataset": "org/good", "rows": 200, "all": True}

    def rows(dataset_id: str, split: str | None, dest: Path, *rest: Any) -> None:
        big = dataset_id == "org/images"
        _parquet(dest / "a.parquet", {"x": [_os.urandom(5000) if big else b"1"] * 1 + [
            _os.urandom(5000) if big else b"1" for _ in range(149)
        ]})  # fmt: skip

    datasets = [_two()[0], other]
    report = _splits(tmp_path, FakeRunner(), rows, datasets=datasets, smoke_subset=subset)
    light, heavy = (d["smoke_rows"] for d in report["dataset_schemas"])
    assert light == 100  # only the heavy one is cut again
    assert provision.MIN_SMOKE_ROWS <= heavy < 20

    (tmp_path / "b").mkdir()
    monkeypatch.setattr(provision, "MAX_SMOKE_BYTES", 50_000)  # 5 rows: no use to anyone
    with pytest.raises(provision.ProvisionError, match="smoke subset over"):
        _splits(tmp_path / "b", FakeRunner(), rows, datasets=datasets, smoke_subset=subset)


def test_one_dataset_keeps_its_layout_when_all_are_asked(tmp_path: Path) -> None:
    runner = _KeepsTrees()
    subset = {"dataset": "org/good", "rows": 10, "all": True}
    report = _splits(tmp_path, runner, _rows, datasets=_two()[:1], smoke_subset=subset)
    assert runner.packed["smoke.tar.zst"] == ["smoke.parquet"]
    assert report["smoke_all"] is False


def test_two_splits_with_the_same_content_are_refused(tmp_path: Path) -> None:
    """A renamed copy: the test rows would be training rows."""

    def same(dataset_id: str, split: str, dest: Path, max_bytes: int, beside: str) -> None:
        _parquet(dest / f"plain/{split}-0.parquet", {"label": [1]})

    with pytest.raises(provision.ProvisionError, match="same files"):
        _splits(tmp_path, FakeRunner(), same)


def test_each_file_is_hashed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for split in ("train", "test"):
        for i in range(10):
            (tmp_path / split).mkdir(exist_ok=True)
            (tmp_path / split / f"{i}.parquet").write_text(f"{split[:2]}{i}")
    hashed: list[Path] = []
    real = provision._sha256
    monkeypatch.setattr(provision, "_sha256", lambda p: hashed.append(p) or real(p))
    clock = provision.Clock(provision.time.time() + 60)
    assert not provision._same_file(tmp_path / "train", tmp_path / "test", clock)
    assert len(hashed) == len(set(hashed)) == 20
    with pytest.raises(provision.ProvisionError, match="deadline"):
        provision._same_file(tmp_path / "train", tmp_path / "test", provision.Clock(1.0))


def test_each_split_is_fetched_knowing_the_other(tmp_path: Path) -> None:
    seen = []

    def fetch(dataset_id: str, split: str, dest: Path, max_bytes: int, beside: str | None) -> None:
        seen.append((split, beside))
        _rows(dataset_id, split, dest, max_bytes)

    for name, datasets in (("two", _two()), ("one", _two()[:1])):
        (tmp_path / name).mkdir()
        _splits(tmp_path / name, FakeRunner(), fetch, datasets=datasets)
    assert seen == [("train", "test"), ("test", "train"), ("train", None)]


def test_the_files_of_a_split_depend_on_the_other_one() -> None:
    """dair-ai/emotion: `unsplit/train` holds the test rows (security review)."""
    names = ["split/train-0.parquet", "unsplit/train-0.parquet", "split/test-0.parquet"]
    assert provision.wanted_files("a/b", names, "train", None) == names[:2]
    assert provision.wanted_files("a/b", names, "train", "test") == names[:1]
    assert provision.wanted_files("a/b", names, "test", "train") == names[2:]
    with pytest.raises(provision.ProvisionError, match="not clearly apart"):
        provision.wanted_files("a/b", ["f/train.parquet", "g/test.parquet"], "train", "test")
    with pytest.raises(provision.ProvisionError, match="no parquet files for split dev"):
        provision.wanted_files("a/b", names, "dev", None)


def test_the_archive_needs_its_own_room_on_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both splits are on disk when they are packed, and the copy may share that disk."""
    usage = provision.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(provision.shutil, "disk_usage", lambda _: usage._replace(free=100))
    with pytest.raises(provision.ProvisionError, match="not enough local disk"):
        _splits(tmp_path, FakeRunner(), _rows)


def test_two_splits_together_have_a_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provision, "MAX_SPLITS_BYTES", 10)
    (tmp_path / "one").mkdir()
    with pytest.raises(provision.ProvisionError, match="splits of org/good are larger"):
        _splits(tmp_path, FakeRunner(), _rows)
    _splits(tmp_path / "one", FakeRunner(), _rows, datasets=_two()[:1])  # its own cap only


def test_each_split_has_its_own_size_cap(tmp_path: Path) -> None:
    datasets = _two()
    datasets[1]["max_bytes"] = 10
    with pytest.raises(provision.ProvisionError, match=r"org/good \(split test\) is larger"):
        _splits(tmp_path, FakeRunner(), _rows, datasets=datasets)


@pytest.mark.parametrize(
    ("datasets", "message"),
    [
        (_two("train", "train"), "twice"),
        (_two(None, "train"), "twice"),
        ([*_two(), _two("validation")[0]], "at most 2 splits"),
        (_two("train", ".."), "split"),
        (_two("train", "."), "split"),
        ([{**_two()[0], "id": f"org/d{i}"} for i in range(4)], "at most 3 datasets"),
        ([{**d, "max_bytes": 11 * 2**30} for d in _two()], "total size cap"),
        ([{**_two()[0], "id": i} for i in ("a/b", "a__b")], "one folder"),
    ],
)
def test_split_lists_that_are_refused(datasets: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(provision.ProvisionError, match=message):
        provision.validate_manifest(fetch_manifest(datasets=datasets))


def test_three_datasets_with_two_splits_each_are_accepted() -> None:
    datasets = [{**d, "id": f"org/d{i}"} for i in range(3) for d in _two()]
    assert len(provision.validate_manifest(fetch_manifest(datasets=datasets)).datasets) == 6

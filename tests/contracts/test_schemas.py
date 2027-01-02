"""Contract tests: hand-written JSON Schemas and pydantic models must agree in both directions."""

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from app.domain.contracts import ExecManifest, Results

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "schemas"
FIXTURES = ROOT / "tests" / "fixtures" / "contracts"


def _schema(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS / name).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


def _schema_ok(validator: Draft202012Validator, data: dict[str, Any]) -> bool:
    return not list(validator.iter_errors(data))


def _model_ok(model: type[Results] | type[ExecManifest], data: dict[str, Any]) -> bool:
    try:
        model.model_validate(data)
    except ValidationError:
        return False
    return True


# --- results.json ------------------------------------------------------------------------


def test_results_fixture_valid_for_schema_and_model() -> None:
    data = _fixture("results_valid.json")
    assert _schema_ok(_schema("results.schema.json"), data)
    results = Results.model_validate(data)
    assert [c.claim_ref for c in results.claims] == ["c1", "c2"]
    first = results.claims[0]
    assert [s.seed for s in first.per_seed] == [0, 1, 2] and first.per_seed[2].value is None
    assert first.baseline is not None and first.baseline.key == "resnet18/top1_accuracy"
    assert results.claims[1].baseline is None


RESULTS_MUTATIONS: list[tuple[str, Any]] = [
    ("extra top-level key", lambda d: d.update(verdict="REPRODUCED")),
    ("extra claim key", lambda d: d["claims"][0].update(note="x")),
    ("extra per-seed key", lambda d: d["claims"][0]["per_seed"][0].update(note="x")),
    ("null value with ok true", lambda d: d["claims"][0]["per_seed"][0].update(value=None)),
    ("null value without ok", lambda d: d["claims"][0]["per_seed"][2].pop("ok")),
    ("bad run id", lambda d: d.update(run_id="r_UPPER")),
    ("unknown exit reason", lambda d: d.update(exit_reason="oom")),
    ("baseline without seeds", lambda d: d["claims"][0]["baseline"].update(per_seed=[0.9])),
    ("baseline without key", lambda d: d["claims"][0]["baseline"].pop("key")),
    ("no claims", lambda d: d.update(claims=[])),
    ("too many claims", lambda d: d.update(claims=[d["claims"][1]] * 6)),
    ("v1 claim fields", lambda d: d.update(claim_ref="c1", metric="top1_accuracy")),
    (
        "too many seeds",
        lambda d: d["claims"][1].update(per_seed=[{"seed": i, "value": 1.0} for i in range(21)]),
    ),
    ("duplicate seeds not started", lambda d: d.update(seeds_not_started=[3, 3])),
    ("negative seed not started", lambda d: d.update(seeds_not_started=[-1])),
    ("too many seeds not started", lambda d: d.update(seeds_not_started=list(range(21)))),
    ("seeds not started not a list", lambda d: d.update(seeds_not_started=3)),
]


@pytest.mark.parametrize(
    ("label", "mutate"), RESULTS_MUTATIONS, ids=[m[0] for m in RESULTS_MUTATIONS]
)
def test_results_mutation_fails_both(label: str, mutate: Any) -> None:
    data = copy.deepcopy(_fixture("results_valid.json"))
    mutate(data)
    assert not _schema_ok(_schema("results.schema.json"), data), f"schema accepted: {label}"
    assert not _model_ok(Results, data), f"model accepted: {label}"


def test_results_claim_refs_are_unique() -> None:
    """JSON Schema cannot say it; the model (and the control plane's checks) do."""
    data = copy.deepcopy(_fixture("results_valid.json"))
    data["claims"][1]["claim_ref"] = "c1"
    assert not _model_ok(Results, data)


# --- manifest.json -----------------------------------------------------------------------


def test_manifest_fixture_valid_for_schema_and_model() -> None:
    data = _fixture("manifest_valid.json")
    assert _schema_ok(_schema("manifest.schema.json"), data)
    manifest = ExecManifest.model_validate(data)
    assert [c.claim_ref for c in manifest.claims] == ["c1", "c2"]
    assert manifest.claims[0].baseline_key == "resnet18/top1_accuracy"
    assert manifest.claims[1].baseline_name is None


MANIFEST_MUTATIONS: list[tuple[str, Any]] = [
    ("entrypoint outside workspace", lambda d: d.update(entrypoint="../etc/passwd")),
    ("entrypoint traversal", lambda d: d.update(entrypoint="workspace/../x.py")),
    ("entrypoint dotdot segment", lambda d: d.update(entrypoint="workspace/a/../../b.py")),
    ("budget over 30 min", lambda d: d.update(budget_seconds=5000)),
    ("relative without baseline", lambda d: d["claims"][0].update(baseline_name=None)),
    ("relative without baseline key", lambda d: d["claims"][0].update(baseline_key=None)),
    ("absolute with a baseline key", lambda d: d["claims"][1].update(baseline_key="b/x")),
    ("absolute with a baseline name", lambda d: d["claims"][1].update(baseline_name="b")),
    ("metric key not a plain name", lambda d: d["claims"][0].update(metric_key="../x")),
    ("metric key empty", lambda d: d["claims"][1].update(metric_key="")),
    ("no claims", lambda d: d.update(claims=[])),
    ("too many claims", lambda d: d.update(claims=[d["claims"][1]] * 6)),
    ("v1 claim fields", lambda d: d.update(claim_ref="c1")),
    ("image by tag", lambda d: d.update(image_digest="latest")),
    ("duplicate seeds", lambda d: d.update(seeds=[1, 1])),
    ("extra key", lambda d: d.update(api_key="x")),
    ("extra claim key", lambda d: d["claims"][0].update(unit="percent")),
    ("missing higher_is_better", lambda d: d["claims"][0].pop("higher_is_better")),
    ("archives missing", lambda d: d.pop("archives")),
    ("overlay digest not hex", lambda d: d["archives"].update(overlay="x")),
    ("repo digest not hex", lambda d: d["archives"].update(repo="sha256:abc")),
    (
        "data archive traversal",
        lambda d: d["archives"]["data"].append({"name": "..", "sha256": "c" * 64}),
    ),
    (
        "too many data archives",
        lambda d: d["archives"].update(
            data=[{"name": f"d{i}", "sha256": "c" * 64} for i in range(4)]
        ),
    ),
    ("args set the seed", lambda d: d.update(args=["--seed", "3"])),
    ("workspace digest missing", lambda d: d.pop("workspace_sha256")),
    ("workspace digest not hex", lambda d: d.update(workspace_sha256="sha256:" + "f" * 64)),
    ("min seeds without a target", lambda d: d.update(min_seeds=3)),
    ("a target without min seeds", lambda d: d.update(target_seconds=600)),
    ("min seeds zero", lambda d: d.update(min_seeds=0, target_seconds=600)),
    ("min seeds not an integer", lambda d: d.update(min_seeds=2.5, target_seconds=600)),
    ("target under a minute", lambda d: d.update(min_seeds=1, target_seconds=59)),
    ("target over an hour", lambda d: d.update(min_seeds=1, target_seconds=3601)),
    ("a seed deadline without min seeds", lambda d: d.update(seed_seconds=500)),
    (
        "a seed deadline under a minute",
        lambda d: d.update(min_seeds=3, target_seconds=600, seed_seconds=59),
    ),
    (
        "a seed deadline over an hour",
        lambda d: d.update(min_seeds=3, target_seconds=600, seed_seconds=3601),
    ),
    (
        "a seed deadline not an integer",
        lambda d: d.update(min_seeds=3, target_seconds=600, seed_seconds=500.5),
    ),
]


@pytest.mark.parametrize(
    ("label", "mutate"), MANIFEST_MUTATIONS, ids=[m[0] for m in MANIFEST_MUTATIONS]
)
def test_manifest_mutation_fails_both(label: str, mutate: Any) -> None:
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    mutate(data)
    assert not _schema_ok(_schema("manifest.schema.json"), data), f"schema accepted: {label}"
    assert not _model_ok(ExecManifest, data), f"model accepted: {label}"


def test_manifest_claim_refs_are_unique() -> None:
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data["claims"][1]["claim_ref"] = "c1"
    assert not _model_ok(ExecManifest, data)


def test_a_single_absolute_claim_is_a_valid_manifest() -> None:
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data["claims"] = [data["claims"][1]]
    assert _schema_ok(_schema("manifest.schema.json"), data)
    assert _model_ok(ExecManifest, data)


@pytest.mark.parametrize("scale", [{"full": False}, {"full": True, "paper_epochs": None}])
def test_a_serialised_manifest_with_unset_scale_fields_matches_the_schema(
    scale: dict[str, Any],
) -> None:
    """What the orchestrator injects and keeps: unset scale fields are left out (the schema
    has no nulls there), while repo and the baseline fields stay explicit nulls."""
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data.update(claims=[data["claims"][1]], scale=scale)
    data["paths"]["repo"] = None
    data["archives"]["repo"] = None
    manifest = ExecManifest.model_validate(data)
    kept = manifest.model_dump(mode="json", by_alias=True)
    injected = json.loads(manifest.model_dump_json(by_alias=True))
    assert kept == injected
    assert _schema_ok(_schema("manifest.schema.json"), injected)
    assert injected["scale"] == {"full": scale["full"]}
    assert injected["claims"][0]["baseline_name"] is None
    assert injected["claims"][0]["baseline_key"] is None
    assert injected["paths"]["repo"] is None and injected["archives"]["repo"] is None
    assert ExecManifest.model_validate(injected) == manifest


def test_a_serialised_results_with_unset_scale_fields_matches_the_schema() -> None:
    data = copy.deepcopy(_fixture("results_valid.json"))
    data["scale"] = {"full": False}
    results = Results.model_validate(data)
    assert _schema_ok(
        _schema("results.schema.json"), json.loads(results.model_dump_json(by_alias=True))
    )
    assert _schema_ok(
        _schema("results.schema.json"), results.model_dump(mode="json", by_alias=True)
    )


# --- seeds from time (A-46) --------------------------------------------------------------


def test_a_manifest_with_a_time_target_is_valid() -> None:
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data.update(seeds=list(range(10)), min_seeds=3, target_seconds=2600)
    assert _schema_ok(_schema("manifest.schema.json"), data)
    manifest = ExecManifest.model_validate(data)
    assert (manifest.min_seeds, manifest.target_seconds) == (3, 2600)
    injected = json.loads(manifest.model_dump_json(by_alias=True))
    assert (injected["min_seeds"], injected["target_seconds"]) == (3, 2600)
    assert _schema_ok(_schema("manifest.schema.json"), injected)


def test_a_manifest_without_a_time_target_is_written_as_before() -> None:
    """Manifests from before A-46 (kept artifacts, bundles) still load, and a manifest without
    the fields never gains them: an older runner image would refuse an unknown key."""
    manifest = ExecManifest.model_validate(_fixture("manifest_valid.json"))
    assert manifest.min_seeds is None and manifest.target_seconds is None
    for dumped in (
        manifest.model_dump(mode="json", by_alias=True),
        json.loads(manifest.model_dump_json(by_alias=True)),
    ):
        assert "min_seeds" not in dumped and "target_seconds" not in dumped


def test_min_seeds_cannot_exceed_the_seeds() -> None:
    """JSON Schema cannot say it; the model (and the runner) do."""
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data.update(min_seeds=4, target_seconds=600)  # the fixture has 3 seeds
    assert not _model_ok(ExecManifest, data)


def test_results_list_the_seeds_not_started() -> None:
    data = copy.deepcopy(_fixture("results_valid.json"))
    assert Results.model_validate(data).seeds_not_started == []  # results from before A-46
    data["seeds_not_started"] = [3, 4]
    assert _schema_ok(_schema("results.schema.json"), data)
    assert Results.model_validate(data).seeds_not_started == [3, 4]


# --- seed deadline (A-65) ----------------------------------------------------------------


def test_a_manifest_with_a_seed_deadline_is_valid() -> None:
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data.update(min_seeds=3, target_seconds=600, seed_seconds=500)
    assert _schema_ok(_schema("manifest.schema.json"), data)
    manifest = ExecManifest.model_validate(data)
    assert manifest.seed_seconds == 500
    injected = json.loads(manifest.model_dump_json(by_alias=True))
    assert injected["seed_seconds"] == 500
    assert _schema_ok(_schema("manifest.schema.json"), injected)


def test_a_manifest_without_a_seed_deadline_dumps_no_key() -> None:
    """An older runner image refuses an unknown key: a manifest without the deadline never
    gains it."""
    data = copy.deepcopy(_fixture("manifest_valid.json"))
    data.update(min_seeds=3, target_seconds=600)
    manifest = ExecManifest.model_validate(data)
    assert manifest.seed_seconds is None
    for dumped in (
        manifest.model_dump(mode="json", by_alias=True),
        json.loads(manifest.model_dump_json(by_alias=True)),
    ):
        assert "seed_seconds" not in dumped


def test_results_list_the_seeds_cut_by_their_deadline() -> None:
    data = copy.deepcopy(_fixture("results_valid.json"))
    assert Results.model_validate(data).seeds_cut == []  # results from before A-65
    data["seeds_cut"] = [0, 2]
    assert _schema_ok(_schema("results.schema.json"), data)
    assert Results.model_validate(data).seeds_cut == [0, 2]
    data["seeds_cut"] = [0, 0]
    assert not _schema_ok(_schema("results.schema.json"), data)
    assert not _model_ok(Results, data)


# --- events.schema.json ------------------------------------------------------------------


def _export() -> str:
    result = subprocess.run(  # noqa: S603 (our own script, fixed argv)
        [sys.executable, str(ROOT / "scripts" / "export_schemas.py"), "--stdout"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return result.stdout


def test_export_schemas_is_stable() -> None:
    assert _export() == _export()


def test_committed_events_schema_is_up_to_date() -> None:
    committed = (SCHEMAS / "events.schema.json").read_text(encoding="utf-8")
    assert committed == _export(), "run: uv run python scripts/export_schemas.py"


def test_events_schema_is_valid_and_lists_every_event_type() -> None:
    from app.domain.events import EventType

    schema = json.loads((SCHEMAS / "events.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert set(schema["x-event-types"]) == {t.value for t in EventType}


def test_a_manifest_may_ask_for_an_hour_and_no_more() -> None:
    """A GPU run has up to 60 minutes of experiment (A-47)."""
    data = _fixture("manifest_valid.json")
    data["budget_seconds"] = 3600
    assert _schema_ok(_schema("manifest.schema.json"), data)
    assert ExecManifest.model_validate(data).budget_seconds == 3600
    data["budget_seconds"] = 3601
    assert not _schema_ok(_schema("manifest.schema.json"), data)
    with pytest.raises(ValidationError):
        ExecManifest.model_validate(data)


def test_a_seed_beyond_what_numpy_and_torch_take_is_refused() -> None:
    """2**31 - 1 is the largest seed numpy, torch and random all accept (the plan keeps to it)."""
    data = _fixture("manifest_valid.json")
    data["seeds"] = [0, 2**31 - 1]
    assert _schema_ok(_schema("manifest.schema.json"), data)
    ExecManifest.model_validate(data)
    data["seeds"] = [0, 2**31]
    assert not _schema_ok(_schema("manifest.schema.json"), data)
    with pytest.raises(ValidationError):
        ExecManifest.model_validate(data)

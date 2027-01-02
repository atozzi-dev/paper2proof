"""No claim is planned without its data (A-92), and the Planner gets real dataset names (A-93).
The two plans replayed here are those of 2027-01-01: MC Dropout (0.54 USD spent looking for three
datasets that did not exist) and Kim CNN (two claims on MR with only SST-2 planned)."""

import json
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from app.discovery.hf_datasets import DatasetProblem, DatasetReport, RunCpu
from app.discovery.hf_search import Candidate
from app.discovery.known_datasets import named_in
from app.domain.discovery import Discovery
from app.domain.errors import P2PError
from app.domain.events import WarningPayload
from app.domain.models import Claim, ClaimType, DatasetReq, ErrorCode, Plan, StepName
from app.models.client import Message, Role
from app.models.fake import FakeModelClient
from app.orchestrator.claim_data import (
    Found,
    PlanProposal,
    beyond_one_dataset,
    claims_without_data,
    named_not_planned,
)
from app.orchestrator.steps.planning import PlanningStep
from app.storage.artifacts import LocalArtifactStore
from app.storage.store import Store
from tests.steps.conftest import LLM_FIXTURES, RUN, ctx_at
from tests.steps.test_planning import CLOUD, CPU_ONLY, DISCOVERY

T = TypeVar("T", bound=BaseModel)
CONCRETE = Candidate(
    id="foundry-ml/dataset_concrete_compressive_strength",
    splits={"train": 1030},
    columns={"Age (day)": "int64", "strength": "float64"},
)
WINE = Candidate(
    id="codesignal/wine-quality", splits={"red": 1599, "white": 4898}, columns={"pH": "float64"}
)
SST2 = {"kind": "hf", "id": "stanfordnlp/sst2", "split": "train"}


class _Planner(FakeModelClient):
    """The Planner's answers, in order."""

    def __init__(self, *answers: dict[str, Any] | None) -> None:
        super().__init__(LLM_FIXTURES)
        self.answers = list(answers)
        self.asked: list[str] = []

    async def structured(
        self,
        role: Role,
        messages: list[Message],
        schema: type[T],
        *,
        run_id: str | None = None,
        step: str | None = None,
        prompt: str | None = None,
    ) -> T:
        assert isinstance(messages[-1].content, str)
        self.asked.append(messages[-1].content)
        answer = self.answers.pop(0)
        if answer is None:
            raise P2PError(ErrorCode.SCHEMA_ERROR, "unusable plan")
        return schema.model_validate(answer)


def _claim(cid: str, dataset: str, setting: str = "", kind: str = "RELATIVE") -> Claim:
    return Claim(
        id=cid,
        text=f"Ours beats the baseline on {dataset}",
        claim_type=ClaimType(kind),
        metric="test_rmse",
        higher_is_better=False,
        dataset=dataset,
        setting=setting,
        reported_value=1.0,
        baseline_name="PBP" if kind == "RELATIVE" else None,
        source_ref="Table 1",
    )


def _answer(
    data: dict[str, str], datasets: list[dict[str, str]], claims: list[str] | None = None
) -> dict[str, Any]:
    ids = claims or list(data)
    return {
        "mode": "FROM_SCRATCH",
        "claim_ids": ids,
        "claim_types": dict.fromkeys(ids, "RELATIVE"),
        "scale": "REDUCED",
        "seeds": [0, 1, 2],
        "datasets": datasets,
        "gpu_minutes_est": 5,
        "claim_data": data,
    }


def _hf(ident: str, split: str = "train") -> dict[str, str]:
    return {"kind": "hf", "id": ident, "split": split}


EXIST = {CONCRETE.id, WINE.id, "stanfordnlp/sst2", "ylecun/mnist"}


async def _check(datasets: list[DatasetReq], run_cpu: RunCpu) -> DatasetReport:
    return DatasetReport(
        kept=[d for d in datasets if d.id in EXIST],
        dropped=[
            DatasetProblem(id=d.id, split=d.split, reason="not found on Hugging Face (or private)")
            for d in datasets
            if d.id not in EXIST
        ],
        unchecked=[],
    )


class _Search:
    def __init__(self, found: dict[str, list[Candidate] | None]) -> None:
        self.found, self.names = found, list[tuple[str, int | None]]()

    async def __call__(
        self, name: str, *, rows: int | None, run_cpu: RunCpu | None = None
    ) -> list[Candidate] | None:
        self.names.append((name, rows))
        return self.found.get(name, [])


async def _run(
    store: Store,
    tmp_path: Path,
    models: _Planner,
    claims: list[Claim],
    selected: set[str],
    search: _Search | None = None,
    hint: str | None = None,
    listed: str | None = None,
    one_dataset: bool = False,
) -> tuple[Plan, list[WarningPayload]]:
    artifacts = LocalArtifactStore(tmp_path)
    linked = [DatasetReq(kind="hf", id=listed)] if listed else []
    discovery = Discovery(repo=None, datasets=linked)
    artifacts.put_json(DISCOVERY, discovery.model_dump(mode="json"))
    previous = [
        (StepName.INGESTING, "i"),
        (StepName.EXTRACTING_CLAIMS, "c"),
        (StepName.DISCOVERING, DISCOVERY),
    ]
    ctx = await ctx_at(store, StepName.PLANNING, previous=previous, claim_hint=hint)
    await store.save_claims(RUN, claims, selected=selected)
    step = PlanningStep(
        models,
        artifacts,
        CLOUD,
        preemptible=True,
        dataset_check=_check,
        dataset_search=search,
        targets=CPU_ONLY,
        one_dataset=one_dataset,
    )
    result = await step.run(ctx)
    assert result.output_ref is not None
    plan = Plan.model_validate(artifacts.get_json(result.output_ref)["plan"])
    events = [e.payload for e in await store.events_after(RUN, 0)]
    return plan, [p for p in events if isinstance(p, WarningPayload)]


MC_DROPOUT = [
    _claim("c1", "Boston Housing", "UCI regression dataset, N=506, Q=13"),
    _claim("c2", "Concrete Strength", "UCI regression dataset, N=1,030, Q=8"),
    _claim("c3", "Energy Efficiency", "UCI regression dataset, N=768, Q=8"),
    _claim("c7", "Protein Structure", "UCI regression dataset, N=45,730, Q=9"),
    _claim("c8", "Wine Quality Red", "UCI regression dataset, N=1,599, Q=11"),
]
MADE_UP = {"c1": "uci/boston_housing", "c2": "uci/concrete", "c3": "uci/energy"}
FIRST = {"c1", "c2", "c3"}


async def test_the_planner_sees_what_hugging_face_has_before_it_plans(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE]})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    plan, warnings = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert search.names[:3] == [
        ("Boston Housing", 506),
        ("Concrete Strength", 1030),
        ("Energy Efficiency", 768),
    ]
    assert CONCRETE.id in models.asked[0] and '"c1: Boston Housing": []' in models.asked[0]
    assert len(models.asked) == 1  # no other claim has its data: nothing to ask again
    [warning] = warnings
    assert warning.code == "CLAIM_WITHOUT_DATA"
    assert "c1 is not tested" in warning.message and "c3 is not tested" in warning.message
    assert plan.claim_ids == ["c2"]
    [note] = [n for n in plan.notes if CONCRETE.id in n]
    assert "not linked by the paper" in note and "as many rows as the paper states" in note


async def test_mc_dropout_keeps_only_the_claims_with_data(store: Store, tmp_path: Path) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    models = _Planner(
        _answer(MADE_UP, [_hf(i) for i in MADE_UP.values()]),
        _answer(
            {"c1": "uci/boston_housing", "c2": CONCRETE.id, "c8": WINE.id},
            [_hf("uci/boston_housing"), _hf(CONCRETE.id), _hf(WINE.id, "red")],
        ),
    )
    plan, warnings = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert plan.claim_ids == ["c2", "c8"] == list(plan.claim_types)
    assert [d.id for d in plan.datasets] == [CONCRETE.id, WINE.id]
    assert "c8" in models.asked[1] and WINE.id in models.asked[1]
    assert '"c7"' not in models.asked[1]  # no data for it either: never offered
    assert [w.code for w in warnings] == ["DATASET_UNAVAILABLE", "CLAIM_WITHOUT_DATA"]
    for gone in ("c1", "c3"):
        assert f"{gone} is not tested: its dataset cannot be fetched" in plan.notes
    swapped = "c8 is tested in place of a selected claim without data"
    assert swapped in plan.notes and swapped in warnings[1].message


async def test_a_name_hugging_face_did_not_answer_for_is_not_called_missing(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Boston Housing": None, "Concrete Strength": [CONCRETE]})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert '"c1: Boston Housing"' not in models.asked[0]
    assert '"c3: Energy Efficiency": []' in models.asked[0]


async def test_mc_dropout_ends_at_planning_when_no_claim_has_data(
    store: Store, tmp_path: Path
) -> None:
    answer = _answer(MADE_UP, [_hf(i) for i in MADE_UP.values()])
    with pytest.raises(P2PError) as failed:
        await _run(store, tmp_path, _Planner(answer, answer), MC_DROPOUT, FIRST, _Search({}))
    assert failed.value.code is ErrorCode.NO_CLAIMS


async def test_the_same_when_the_planner_says_nothing_about_the_data(
    store: Store, tmp_path: Path
) -> None:
    answer = _answer({}, [_hf(i) for i in MADE_UP.values()], claims=[*MADE_UP])
    with pytest.raises(P2PError) as failed:
        await _run(store, tmp_path, _Planner(answer, answer), MC_DROPOUT, FIRST)
    assert failed.value.code is ErrorCode.NO_CLAIMS


KIM = [
    _claim("c1", "MR", "CNN-non-static model"),
    _claim("c2", "MR", "CNN-non-static vs CNN-rand"),
    _claim("c3", "SST-2", "CNN-multichannel model"),
    _claim("c4", "SST-2", "CNN-multichannel vs CNN-rand"),
]


async def test_kim_cnn_is_asked_about_the_claims_it_planned_without_data(
    store: Store, tmp_path: Path
) -> None:
    """Every dataset of that plan could be fetched: nothing asked about MR's."""
    said = {"c1": "unavailable", "c2": "unavailable", "c4": "stanfordnlp/sst2"}
    models = _Planner(
        _answer(said, [SST2]),
        _answer({"c3": "stanfordnlp/sst2", "c4": "stanfordnlp/sst2"}, [SST2]),
    )
    plan, warnings = await _run(store, tmp_path, models, KIM, {"c1", "c2", "c4"}, _Search({}))
    assert "- c1\n- c2" in models.asked[1] and '"c3"' in models.asked[1]
    assert plan.claim_ids == ["c4", "c3"]  # the selected one first
    assert {d.id for d in plan.datasets} == {"stanfordnlp/sst2"}
    assert "c1 is not tested: the plan says its data is not available" in plan.notes
    [warning] = warnings
    assert warning.code == "CLAIM_WITHOUT_DATA" and "c3 is tested in place" in warning.message


async def test_an_unusable_second_answer_keeps_the_claims_with_data(
    store: Store, tmp_path: Path
) -> None:
    said = {"c1": "unavailable", "c4": "stanfordnlp/sst2"}
    models = _Planner(_answer(said, [SST2]), None)
    plan, warnings = await _run(store, tmp_path, models, KIM, {"c1", "c4"})
    assert plan.claim_ids == ["c4"]
    assert [w.code for w in warnings] == ["CLAIM_WITHOUT_DATA"]


async def test_a_hint_that_names_no_claim_lets_one_without_data_be_swapped(
    store: Store, tmp_path: Path
) -> None:
    """The hint of the MC Dropout run only said which table to read."""
    search = _Search({"Wine Quality Red": [WINE]})
    models = _Planner(
        _answer({"c1": "unavailable"}, []), _answer({"c8": WINE.id}, [_hf(WINE.id, "red")])
    )
    hint = "Table 1: test RMSE of dropout on the UCI regression datasets"
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, {"c1"}, search, hint=hint)
    assert plan.claim_ids == ["c8"]


async def test_claims_the_user_asked_for_are_not_swapped(store: Store, tmp_path: Path) -> None:
    said = {"c1": "unavailable", "c4": "stanfordnlp/sst2"}
    models = _Planner(_answer(said, [SST2]), _answer({"c3": "stanfordnlp/sst2"}, [SST2]))
    plan, _ = await _run(store, tmp_path, models, KIM, {"c1", "c4"}, hint="MR")
    assert plan.claim_ids == ["c4"]  # the second plan tests only a claim nobody asked for
    assert '"c3"' not in models.asked[1]


async def test_a_second_plan_tests_no_more_claims_than_were_selected(
    store: Store, tmp_path: Path
) -> None:
    both = {"c3": "stanfordnlp/sst2", "c4": "stanfordnlp/sst2"}
    models = _Planner(_answer({"c1": "unavailable"}, [SST2]), _answer(both, [SST2]))
    plan, _ = await _run(
        store, tmp_path, models, [KIM[0], *KIM[2:]], {"c1"}, _Search({"MR": [CONCRETE]})
    )
    assert plan.claim_ids == ["c3"]


@pytest.mark.parametrize(
    ("dataset", "said", "planned", "lost", "missing"),
    [
        ("scikit-learn digits", "code", [], ["a/b"], False),
        ("Friedman #1", "", [], ["a/b"], False),  # not said, but made in code
        ("two moons (noise 0.3)", "", [], ["a/b"], False),
        ("arithmetic datasets", "generated", [], [], False),  # other words say nothing
        ("Boston Housing", "", [], ["a/b"], True),
        ("Boston Housing", "", ["x/y"], ["a/b"], False),  # perhaps it is x/y
        ("Boston Housing", "", [], [], False),
        ("Boston Housing", " Unavailable ", ["x/y"], [], True),
        ("Boston Housing", "X/y", ["x/Y"], [], False),
        ("Boston Housing", "a/b", ["x/y"], [], True),  # an id the plan does not have
        ("scikit-learn digits", "sklearn/load_digits", [], [], False),  # not an id at all
        ("Boston Housing", "boston", ["x/y"], ["boston"], True),
    ],
)
def test_only_a_clear_case_leaves_a_claim_without_data(
    dataset: str, said: str, planned: list[str], lost: list[str], missing: bool
) -> None:
    found = claims_without_data(
        ["c1"],
        {"c1": said},
        claims={"c1": _claim("c1", dataset)},
        planned=planned,
        lost=lost,
        named={},
    )
    assert found == (["c1"] if missing else [])


@pytest.mark.parametrize("value", [None, [], "x", {"c1": None, "c2": 3}])
def test_a_badly_shaped_claim_data_says_nothing(value: object) -> None:
    proposal = PlanProposal.model_validate({**_answer({"c1": "code"}, []), "claim_data": value})
    assert proposal.claim_data == {}
    assert "claim_data" not in json.loads(proposal.plan().model_dump_json())


async def test_an_invented_claim_takes_no_place(store: Store, tmp_path: Path) -> None:
    second = _answer({"zz": "code", "c3": "stanfordnlp/sst2"}, [SST2])
    models = _Planner(_answer({"c1": "unavailable"}, [SST2]), second)
    plan, _ = await _run(store, tmp_path, models, [KIM[0], *KIM[2:]], {"c1"}, _Search({}))
    assert plan.claim_ids == ["c3"]


async def test_a_dataset_named_for_a_claim_but_not_planned_is_planned(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Wine Quality Red": [WINE], "Concrete Strength": [CONCRETE]})
    models = _Planner(_answer({"c2": CONCRETE.id, "c8": WINE.id}, [_hf(CONCRETE.id)]))
    plan, warnings = await _run(store, tmp_path, models, MC_DROPOUT, {"c2", "c8"}, search)
    assert [(d.id, d.split) for d in plan.datasets] == [(CONCRETE.id, "train"), (WINE.id, "red")]
    assert plan.claim_ids == ["c2", "c8"] and not warnings and len(models.asked) == 1


async def test_a_model_that_does_not_answer_is_not_a_paper_without_data(
    store: Store, tmp_path: Path
) -> None:
    models = _Planner(_answer(MADE_UP, [_hf(i) for i in MADE_UP.values()]), None)
    with pytest.raises(P2PError) as failed:
        await _run(store, tmp_path, models, MC_DROPOUT, FIRST)
    assert failed.value.code is ErrorCode.SCHEMA_ERROR  # the second answer's own error


async def test_claims_with_data_are_never_swapped(store: Store, tmp_path: Path) -> None:
    """The model, or a paper that steers it, must not pick easier claims than those selected."""
    claims = [*MC_DROPOUT[:2], *KIM[2:]]  # c1, c2 selected; c3, c4 on SST-2 to spare
    first = _answer({"c1": "uci/boston", "c2": CONCRETE.id}, [_hf(CONCRETE.id), _hf("uci/boston")])
    both = {"c3": "stanfordnlp/sst2", "c4": "stanfordnlp/sst2"}
    models = _Planner(first, _answer(both, [SST2]))
    plan, _ = await _run(store, tmp_path, models, claims, {"c1", "c2"}, _Search({}))
    assert plan.claim_ids == ["c2", "c3"]
    assert CONCRETE.id in {d.id for d in plan.datasets}


async def test_what_only_the_planner_says_is_not_told_as_a_fact(
    store: Store, tmp_path: Path
) -> None:
    said = {"c1": "unavailable", "c2": "unavailable", "c4": "stanfordnlp/sst2"}
    claims = [*MC_DROPOUT[:2], KIM[3]]
    answer = _answer(said, [SST2])
    search = _Search({"Concrete Strength": [CONCRETE]})
    models = _Planner(answer, answer)
    plan, _ = await _run(store, tmp_path, models, claims, {"c1", "c2", "c4"}, search)
    assert "c1 is not tested: the plan says its data is not available" in plan.notes
    [note] = [n for n in plan.notes if n.startswith("c2 is not tested")]
    assert f"{CONCRETE.id} was found under that name" in note


async def test_a_dataset_the_discovery_lists_is_no_copy_found_by_name(
    store: Store, tmp_path: Path
) -> None:
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    search = _Search({"Concrete Strength": [CONCRETE]})
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, {"c2"}, search, listed=CONCRETE.id)
    assert not [n for n in plan.notes if "found by name" in n]


async def test_a_copy_with_other_rows_is_said_to_have_them(store: Store, tmp_path: Path) -> None:
    other = CONCRETE.model_copy(update={"splits": {"train": 700}})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    plan, _ = await _run(
        store, tmp_path, models, MC_DROPOUT, {"c2"}, _Search({"Concrete Strength": [other]})
    )
    assert any("its rows are not as many as the paper states" in n for n in plan.notes)


SELECTED_2 = {"c1", "c2"}
OTHER = _hf("stanfordnlp/sst2")


async def test_a_selected_claim_left_out_first_may_come_back(store: Store, tmp_path: Path) -> None:
    models = _Planner(
        _answer({"c1": "uci/boston"}, [_hf("uci/boston")]),
        _answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, SELECTED_2, _Search({}))
    assert plan.claim_ids == ["c2"]
    assert not [n for n in plan.notes if "in place of" in n]  # it was selected


async def test_a_planned_copy_counts_though_the_old_id_is_repeated(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE]})
    models = _Planner(
        _answer({"c2": "uci/concrete"}, [_hf("uci/concrete")]),
        _answer({"c2": "uci/concrete"}, [_hf(CONCRETE.id)]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, {"c2"}, search)
    assert plan.claim_ids == ["c2"] and [d.id for d in plan.datasets] == [CONCRETE.id]


async def test_the_data_of_a_claim_that_stays_is_never_crowded_out(
    store: Store, tmp_path: Path
) -> None:
    many = {"c3": WINE.id, "c4": "stanfordnlp/sst2", "c5": "ylecun/mnist"}
    claims = [*MC_DROPOUT[:2], *KIM[2:], _claim("c5", "MNIST")]
    models = _Planner(
        _answer({"c1": "uci/boston", "c2": CONCRETE.id}, [_hf("uci/boston"), _hf(CONCRETE.id)]),
        _answer(many, [_hf(WINE.id, "red"), OTHER, _hf("ylecun/mnist")]),
    )
    plan, _ = await _run(store, tmp_path, models, claims, SELECTED_2, _Search({}))
    assert "c2" in plan.claim_ids and plan.datasets[0].id == CONCRETE.id


@pytest.mark.parametrize("said", [{"c2": f"{CONCRETE.id} (train split)"}, {}])
async def test_a_claim_stays_with_the_first_plan_s_data_when_its_source_is_unclear(
    store: Store, tmp_path: Path, said: dict[str, str]
) -> None:
    first = _answer({"c1": "unavailable", **said}, [_hf(CONCRETE.id)], claims=["c1", "c2"])
    models = _Planner(first, _answer({"c4": "stanfordnlp/sst2"}, [SST2]))
    plan, _ = await _run(
        store, tmp_path, models, [*MC_DROPOUT[:2], KIM[3]], SELECTED_2, _Search({})
    )
    assert plan.claim_ids == ["c2", "c4"]
    assert CONCRETE.id in {d.id for d in plan.datasets}


@pytest.mark.parametrize("claims", [["c1", "c2"], ["zz"]])
async def test_silence_does_not_take_back_what_the_first_plan_said(
    store: Store, tmp_path: Path, claims: list[str]
) -> None:
    models = _Planner(
        _answer({"c1": "unavailable", "c2": CONCRETE.id}, [_hf(CONCRETE.id)]),
        _answer({}, [_hf(CONCRETE.id)], claims=claims),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, SELECTED_2, _Search({}))
    assert plan.claim_ids == ["c2"]


async def test_a_claim_that_stays_keeps_both_its_splits(store: Store, tmp_path: Path) -> None:
    both = [_hf(CONCRETE.id), _hf(CONCRETE.id, "test")]
    models = _Planner(
        _answer({"c1": "unavailable", "c2": CONCRETE.id}, both),
        _answer({"c2": CONCRETE.id}, [both[1]]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, SELECTED_2, _Search({}))
    assert [d.split for d in plan.datasets] == ["train", "test"]


@pytest.mark.parametrize(
    ("dataset", "splits", "added"),
    [
        ("Wine Quality White", {"red": 1599, "white": 4898}, ["white"]),
        ("Wine Quality", {"red": 1599, "white": 4898}, []),  # which one? the Planner is asked
        ("Wine Quality", {"red": 1599, "train": 6497}, ["train"]),
        ("Wine Quality", {"all": 6497}, ["all"]),
        ("Wine Quality test set", {"train": 5000, "test": 1497}, ["train"]),
    ],
)
def test_the_split_of_a_dataset_named_but_not_planned(
    dataset: str, splits: dict[str, int | None], added: list[str]
) -> None:
    plan = PlanProposal.model_validate(_answer({"c1": WINE.id}, [])).plan()
    found = Found({"c1": [WINE.model_copy(update={"splits": splits})]})
    claims = {"c1": _claim("c1", dataset)}
    assert [d.split for d in named_not_planned(plan, {"c1": WINE.id}, claims, found)] == added


async def test_a_worse_second_source_does_not_take_a_claim_s_data_away(
    store: Store, tmp_path: Path
) -> None:
    models = _Planner(
        _answer({"c1": "uci/boston", "c2": CONCRETE.id}, [_hf("uci/boston"), _hf(CONCRETE.id)]),
        _answer({"c2": "uci/concrete"}, [_hf("uci/concrete")]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, SELECTED_2, _Search({}))
    assert plan.claim_ids == ["c2"] and [d.id for d in plan.datasets] == [CONCRETE.id]


async def test_every_selected_claim_may_come_back_not_only_the_first(
    store: Store, tmp_path: Path
) -> None:
    """One place was free and went to c2, which has no data, though c3 has it."""
    claims = [*MC_DROPOUT[:2], KIM[2]]
    models = _Planner(
        _answer({"c1": "uci/boston"}, [_hf("uci/boston")]),
        _answer({"c2": "uci/concrete", "c3": "stanfordnlp/sst2"}, [_hf("uci/concrete"), SST2]),
    )
    plan, _ = await _run(store, tmp_path, models, claims, FIRST, _Search({}))
    assert plan.claim_ids == ["c3"]


async def test_a_free_place_goes_to_the_claim_whose_data_was_found(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    models = _Planner(
        _answer({"c1": "uci/boston"}, [_hf("uci/boston")]),
        _answer({"c2": "uci/concrete", "c8": WINE.id}, [_hf("uci/concrete"), _hf(WINE.id, "red")]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, {"c1"}, search)
    assert plan.claim_ids == ["c8"]


@pytest.mark.parametrize(
    ("second", "kept"), [("test", ["train"]), ("validation", ["train", "validation"])]
)
async def test_the_training_split_stays_when_the_second_plan_lists_another(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: str, kept: list[str]
) -> None:
    async def no_test(datasets: list[DatasetReq], run_cpu: RunCpu) -> DatasetReport:
        lost = [d for d in datasets if d.split == "test"]
        problems = [DatasetProblem(id=d.id, split=d.split, reason="no files") for d in lost]
        left = [d for d in datasets if d not in lost]
        return DatasetReport(kept=left, dropped=problems, unchecked=[])

    monkeypatch.setitem(globals(), "_check", no_test)
    models = _Planner(
        _answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id), _hf(CONCRETE.id, "test")]),
        _answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id, second)]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, {"c2"}, _Search({}))
    assert plan.claim_ids == ["c2"] and [d.split for d in plan.datasets] == kept


async def test_two_claims_on_one_dataset_are_one_search(store: Store, tmp_path: Path) -> None:
    search = _Search({"MR": [CONCRETE]})
    said = {"c1": CONCRETE.id, "c2": CONCRETE.id}
    models = _Planner(_answer(said, [_hf(CONCRETE.id)]))
    plan, _ = await _run(store, tmp_path, models, KIM, {"c1", "c2"}, search)
    assert search.names == [("MR", None)]
    assert '"c1: MR"' in models.asked[0] and '"c2: MR"' in models.asked[0]
    assert plan.claim_ids == ["c1", "c2"]


async def test_a_search_that_breaks_does_not_end_the_run(store: Store, tmp_path: Path) -> None:
    class Broken(_Search):
        async def __call__(
            self, name: str, *, rows: int | None, run_cpu: RunCpu | None = None
        ) -> list[Candidate] | None:
            if name == "MR":
                raise KeyError("a defect")
            return await super().__call__(name, rows=rows, run_cpu=run_cpu)

    search = Broken({"Concrete Strength": [CONCRETE]})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    claims = [KIM[0], MC_DROPOUT[1]]
    plan, _ = await _run(store, tmp_path, models, claims, {"c1", "c2"}, search)
    assert plan.claim_ids == ["c2"] and CONCRETE.id in models.asked[0]


async def test_claims_left_out_of_the_first_plan_free_their_places(
    store: Store, tmp_path: Path
) -> None:
    """MC Dropout, 2027-01-02: the first plan left out Boston and Energy by itself, nobody
    offered Wine, and one claim was tested instead of two."""
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    both = {"c2": CONCRETE.id, "c8": WINE.id}
    models = _Planner(
        _answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]),
        _answer(both, [_hf(CONCRETE.id), _hf(WINE.id, "red")]),
    )
    plan, [warning] = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert len(models.asked) == 2 and "- c1" in models.asked[1] and "- c3" in models.asked[1]
    assert plan.claim_ids == ["c2", "c8"]
    assert "c8 is tested in place of a selected claim without data" in warning.message
    assert "c1 is not tested" in warning.message


async def test_a_claim_left_out_for_another_reason_is_the_planner_s_choice(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({n: [CONCRETE] for n in ("Boston Housing", "Concrete Strength")})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    claims = [MC_DROPOUT[0], MC_DROPOUT[1], _claim("c8", "MNIST")]
    plan, warnings = await _run(store, tmp_path, models, claims, {"c1", "c2"}, search)
    assert len(models.asked) == 1 and plan.claim_ids == ["c2"] and not warnings


async def test_no_second_answer_keeps_the_first_plan_when_places_were_free(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]), None)
    plan, [warning] = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert plan.claim_ids == ["c2"] and "c3 is not tested" in warning.message


async def test_a_claim_without_data_takes_no_free_place(store: Store, tmp_path: Path) -> None:
    """Kim CNN, 2027-01-02: the second plan gave up the two claims on SST-2, and a third one on
    SST-2, also "unavailable", was tested in their place."""
    claims = [
        _claim("c1", "MR"),
        _claim("c2", "SST-2"),
        _claim("c3", "SST-2"),
        _claim("c5", "SST-2", kind="ABSOLUTE"),
    ]
    sst2 = "stanfordnlp/sst2"
    gone = dict.fromkeys(("c2", "c3", "c5"), "unavailable")
    models = _Planner(
        _answer({"c1": "unavailable", "c2": sst2, "c3": sst2}, [SST2]),
        _answer(gone, [], ["c5"]),
    )
    plan, [warning] = await _run(store, tmp_path, models, claims, FIRST, _Search({}))
    assert plan.claim_ids == ["c2", "c3"]
    assert "c1 is not tested" in warning.message and "c5" not in warning.message


async def test_an_offer_never_costs_a_claim_that_had_its_data(store: Store, tmp_path: Path) -> None:
    """Security review of A-97: the second answer gave up the claim the first plan could test,
    for one whose data does not exist, and the run ended with NO_CLAIMS."""
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    models = _Planner(
        _answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]),
        _answer({"c2": "unavailable", "c8": "made/up"}, [_hf("made/up")], ["c8"]),
    )
    plan, warnings = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert plan.claim_ids == ["c2"] and [d.id for d in plan.datasets] == [CONCRETE.id]
    assert any("c1 is not tested" in w.message for w in warnings)


@pytest.mark.parametrize("first", [{}, {"c1": "unavailable"}])
async def test_a_claim_without_data_does_not_come_back_in_silence(
    store: Store, tmp_path: Path, first: dict[str, str]
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    both = {"c2": CONCRETE.id, "c8": WINE.id}
    models = _Planner(
        _answer({"c2": CONCRETE.id, **first}, [_hf(CONCRETE.id)], ["c2"]),
        _answer(both, [_hf(CONCRETE.id), _hf(WINE.id, "red")], ["c1", "c2", "c8"]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search)
    assert plan.claim_ids == ["c2", "c8"]


async def test_data_made_in_code_is_not_missing(store: Store, tmp_path: Path) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    models = _Planner(_answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]))
    claims = [_claim("c1", "toy regression function"), MC_DROPOUT[1], MC_DROPOUT[4]]
    plan, warnings = await _run(store, tmp_path, models, claims, {"c1", "c2"}, search)
    assert plan.claim_ids == ["c2"] and len(models.asked) == 1 and not warnings


@pytest.mark.parametrize(
    ("second", "said", "planned"),
    [
        (_claim("c2", "Concrete Strength"), None, CONCRETE.id),  # its search had no answer
        (_claim("c2", "MNIST"), "unavailable", "ylecun/mnist"),  # known: planned all the same
    ],
)
async def test_an_offer_leaves_the_first_plan_s_claims_as_they_were(
    store: Store, tmp_path: Path, second: Claim, said: str | None, planned: str
) -> None:
    """Security review of A-97, second round."""
    search = _Search({"Concrete Strength": None, "Wine Quality Red": [WINE]})
    first = {"c2": said} if said else {}
    models = _Planner(
        _answer(first, [_hf(planned)], ["c2"]),
        _answer({"c2": "made/up", "c8": WINE.id}, [_hf(WINE.id, "red")], ["c2", "c8"]),
    )
    claims = [MC_DROPOUT[0], second, MC_DROPOUT[4]]
    plan, _ = await _run(store, tmp_path, models, claims, {"c1", "c2"}, search)
    assert plan.claim_ids == ["c2", "c8"] and planned in {d.id for d in plan.datasets}


async def test_a_found_dataset_listed_without_a_word_brings_its_claim_back(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE]})
    models = _Planner(
        _answer({"c1": "made/up", "c2": "unavailable"}, [_hf("made/up")], ["c1"]),
        _answer({}, [_hf(CONCRETE.id)], ["c2"]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT[:2], {"c1", "c2"}, search)
    assert plan.claim_ids == ["c2"]


async def test_a_blank_source_is_silence(store: Store, tmp_path: Path) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    said = {"c1": " ", "c2": CONCRETE.id, "c8": WINE.id}
    models = _Planner(
        _answer({"c2": CONCRETE.id}, [_hf(CONCRETE.id)]),
        _answer(said, [_hf(CONCRETE.id), _hf(WINE.id, "red")]),
    )
    claims = [MC_DROPOUT[0], MC_DROPOUT[1], MC_DROPOUT[4]]
    plan, _ = await _run(store, tmp_path, models, claims, {"c1", "c2"}, search)
    assert plan.claim_ids == ["c2", "c8"]


async def test_an_offer_leaves_the_planned_datasets_as_they_were(
    store: Store, tmp_path: Path
) -> None:
    """Random trial of A-97: two more splits went over the cap and took the planned one away."""
    search = _Search({"Concrete Strength": [CONCRETE]})
    more = [_hf(CONCRETE.id), _hf(WINE.id, "test"), _hf(WINE.id)]
    models = _Planner(
        _answer({}, [_hf(WINE.id, "red")], ["c8"]),
        _answer({"c2": CONCRETE.id}, more),
    )
    claims = [MC_DROPOUT[0], MC_DROPOUT[1], MC_DROPOUT[4]]
    plan, _ = await _run(store, tmp_path, models, claims, {"c1", "c8"}, search)
    assert plan.claim_ids == ["c8", "c2"]
    assert [(d.id, d.split) for d in plan.datasets] == [(WINE.id, "red"), (CONCRETE.id, "train")]


async def test_a_run_uses_one_dataset_until_a_smoke_run_has_them_all(
    store: Store, tmp_path: Path
) -> None:
    """MC Dropout, 2027-01-02: the smoke run had the concrete rows only, and the script, which
    read the wine too, failed 10 times (A-101)."""
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    both = {"c2": CONCRETE.id, "c8": WINE.id}
    models = _Planner(_answer(both, [_hf(CONCRETE.id), _hf(WINE.id, "red")]))
    plan, warnings = await _run(
        store, tmp_path, models, MC_DROPOUT, {"c2", "c8"}, search, one_dataset=True
    )
    assert plan.claim_ids == ["c2"] == list(plan.claim_types)
    assert [d.id for d in plan.datasets] == [CONCRETE.id]
    [told] = [w for w in warnings if w.code == "ONE_DATASET_PER_RUN"]
    assert all(note in plan.notes for note in told.message.split("; "))
    assert "c8 is not tested" in told.message and f"dataset {WINE.id} is not used" in told.message


CLAIMS = {c.id: c for c in MC_DROPOUT}


def _planned(claims: list[str], *datasets: tuple[str, str]) -> Plan:
    return PlanProposal.model_validate(
        _answer(dict.fromkeys(claims, ""), [_hf(i, split) for i, split in datasets])
    ).plan()


def test_the_dataset_that_serves_most_claims_is_kept() -> None:
    plan = _planned(["c2", "c8", "c9"], (CONCRETE.id, "train"), (WINE.id, "red"))
    said = {"c2": CONCRETE.id, "c8": WINE.id, "c9": WINE.id.upper()}
    every = set(plan.claim_ids)
    assert beyond_one_dataset(plan, said, {}, Found(), CLAIMS, every) == (WINE.id, ["c2"])
    found = Found({"c2": [CONCRETE], "c8": [WINE]})
    assert beyond_one_dataset(plan, {}, {}, found, CLAIMS, every) == (CONCRETE.id, ["c8"])
    in_code = {"c2": "code", "c8": WINE.id}
    assert beyond_one_dataset(plan, in_code, {}, Found(), CLAIMS, every) == (WINE.id, [])
    assert beyond_one_dataset(plan, {}, {}, Found(), CLAIMS, every) == (
        CONCRETE.id,
        [],
    )  # not known


def test_a_selected_claim_comes_before_those_offered_in_place_of_others() -> None:
    plan = _planned(["c2", "c8", "c10"], (CONCRETE.id, "train"), (WINE.id, "red"))
    said = {"c2": CONCRETE.id, "c8": WINE.id, "c10": WINE.id}
    assert beyond_one_dataset(plan, said, {}, Found(), CLAIMS, {"c1", "c2"}) == (
        CONCRETE.id,
        ["c8", "c10"],
    )
    assert beyond_one_dataset(plan, said, {}, Found(), CLAIMS, {"c1"}) == (WINE.id, ["c2"])


def test_a_claim_on_two_datasets_is_left_out() -> None:
    mnist, sst2 = ("ylecun/mnist", "train"), ("stanfordnlp/sst2", "train")
    plan = _planned(["c1", "c2"], mnist, sst2)
    claims = {"c1": _claim("c1", "MNIST to SST-2"), "c2": _claim("c2", "SST-2")}
    both, one = named_in("MNIST to SST-2", ""), named_in("SST-2", "")
    assert len(both) == 2
    said = {"c1": mnist[0]}
    got = beyond_one_dataset(plan, said, {"c1": both, "c2": one}, Found(), claims, {"c1", "c2"})
    assert got == (sst2[0], ["c1"])


def test_two_splits_are_one_dataset() -> None:
    plan = _planned(["c8"], (WINE.id, "red"), (WINE.id, "white"))
    assert beyond_one_dataset(plan, {"c8": WINE.id}, {}, Found(), CLAIMS, {"c8"}) is None


def test_the_text_of_a_claim_never_gives_it_another_dataset() -> None:
    """Third review: c1, on MNIST, stayed in a plan that kept SST-2 only."""
    c1 = _claim("c1", "MNIST").model_copy(update={"text": "Better on MNIST and SST-2"})
    claims = {"c1": c1, "c2": _claim("c2", "SST-2")}
    named = {i: named_in(c.dataset, c.text) for i, c in claims.items()}
    plan = _planned(["c1", "c2"], ("stanfordnlp/sst2", "train"), ("ylecun/mnist", "train"))
    got = beyond_one_dataset(plan, {}, named, Found(), claims, {"c1", "c2"})
    assert got == ("stanfordnlp/sst2", ["c1"])


async def test_a_claim_that_needs_two_datasets_ends_at_planning_when_alone(
    store: Store, tmp_path: Path
) -> None:
    claims = [_claim("c1", "MNIST to SST-2")]
    models = _Planner(_answer({"c1": "ylecun/mnist"}, [_hf("ylecun/mnist"), SST2]))
    with pytest.raises(P2PError) as raised:
        await _run(store, tmp_path, models, claims, {"c1"}, one_dataset=True)
    assert raised.value.code is ErrorCode.NO_CLAIMS


@pytest.mark.parametrize(
    ("dataset", "text"),
    [
        ("image classification benchmark", "4.2% error on MNIST, a larger gain than on SST-2"),
        ("MNIST and SST-2", "4.2% error on MNIST"),
    ],
)
async def test_a_claim_that_only_mentions_a_second_dataset_is_tested(
    store: Store, tmp_path: Path, dataset: str, text: str
) -> None:
    claim = _claim("c1", dataset).model_copy(update={"text": text})
    models = _Planner(_answer({"c1": "ylecun/mnist"}, [_hf("ylecun/mnist")]))
    plan, _ = await _run(store, tmp_path, models, [claim], {"c1"}, one_dataset=True)
    assert plan.claim_ids == ["c1"] and [d.id for d in plan.datasets] == ["ylecun/mnist"]


async def test_a_claim_left_out_for_its_dataset_is_not_said_to_be_tested(
    store: Store, tmp_path: Path
) -> None:
    search = _Search({"Concrete Strength": [CONCRETE], "Wine Quality Red": [WINE]})
    models = _Planner(
        _answer(MADE_UP | {"c2": CONCRETE.id}, [_hf("uci/energy"), _hf(CONCRETE.id)]),
        _answer({"c2": CONCRETE.id, "c8": WINE.id}, [_hf(CONCRETE.id), _hf(WINE.id, "red")]),
    )
    plan, _ = await _run(store, tmp_path, models, MC_DROPOUT, FIRST, search, one_dataset=True)
    assert plan.claim_ids == ["c2"]
    assert [n for n in plan.notes if n.startswith("c8 ")] == [
        f"c8 is not tested: it needs another dataset than {CONCRETE.id}"
    ]

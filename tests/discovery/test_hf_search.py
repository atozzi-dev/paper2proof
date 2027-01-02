"""The search of a claim's dataset by name on Hugging Face (A-93): real names for the Planner,
which wrote ids from memory. Production, 2027-01-01: MC Dropout's three ids did not exist."""

import asyncio
import json
import time
from datetime import timedelta
from typing import Any

import httpx
import pytest
import respx

from app.discovery import hf_search
from app.discovery.hf_datasets import fetchable_splits
from app.discovery.hf_papers import HF_API
from app.discovery.hf_search import INFO_API, HfSearch, query_of, rows_of
from app.storage.store import Store

CONCRETE = "foundry-ml/dataset_concrete_compressive_strength"
WINE = "codesignal/wine-quality"


def _hit(ident: str, **fields: Any) -> dict[str, Any]:
    return {"id": ident, "private": False, "gated": False, "disabled": False, **fields}


def _hub(
    router: respx.MockRouter,
    found: dict[str, list[dict[str, Any]]],
    files: dict[str, list[str]],
    rows: dict[str, dict[str, int]],
    columns: dict[str, str] | None = None,
) -> respx.Route:
    """Hugging Face with these search answers, parquet files and rows of each split."""

    def search(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=found.get(request.url.params["search"], []))

    def info(request: httpx.Request) -> httpx.Response:
        ident = request.url.path.removeprefix("/api/datasets/")
        siblings = [{"rfilename": f, "size": 1_000} for f in files.get(ident, [])]
        return httpx.Response(200, json=_hit(ident, siblings=siblings))

    def described(request: httpx.Request) -> httpx.Response:
        ident = request.url.params["dataset"]
        if ident not in rows:
            return httpx.Response(404)
        config = {
            "features": {n: {"dtype": t} for n, t in (columns or {"y": "float64"}).items()},
            "splits": {s: {"name": s, "num_examples": n} for s, n in rows[ident].items()},
        }
        return httpx.Response(200, json={"dataset_info": {"default": config}})

    route = router.get(f"{HF_API}/datasets").mock(side_effect=search)
    router.get(url__startswith=f"{HF_API}/datasets/").mock(side_effect=info)
    router.get(INFO_API).mock(side_effect=described)
    return route


@pytest.mark.parametrize(
    ("field", "query"),
    [
        ("Boston Housing", "Boston Housing"),
        ("UCI Concrete Strength dataset", "Concrete Strength"),
        ("adult-income (32561, 14)", "adult income"),
        ("MR", "MR"),
        ("10-parameter function task t = (x1 + x2) * (x1 + x2 + x3 + x4)", None),  # no name
        ("speech (Android voice search acoustic model)", "speech"),
        ("", None),
        ("datasets", None),
        ("x" * 5_000, None),
        ("a b c d e f g", None),  # a description
    ],
)
def test_the_query_is_the_name_alone(field: str, query: str | None) -> None:
    assert query_of(field) == query


@pytest.mark.parametrize(
    ("text", "rows"),
    [
        ("UCI regression dataset, N=1,030, Q=8, dropout", 1030),
        ("N = 506", 506),
        ("UCI, N=8,192", 8192),
        ("SPAN=100 and n=20 seeds", None),
        ("UCI regression, 1,030 samples, 8 inputs", 1030),
        ("trained on 506 examples", 506),
        ("100 Monte Carlo samples", None),
        ("N=10", None),  # too small to be a dataset's size
        ("200 epochs", None),
    ],
)
def test_the_rows_a_claim_states(text: str, rows: int | None) -> None:
    assert rows_of(text) == rows


@respx.mock
async def test_a_copy_that_can_be_fetched_is_found_with_its_splits_and_rows(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    _hub(
        respx_mock,
        {"Concrete Strength": [_hit(CONCRETE)]},
        {CONCRETE: ["data/train-00000-of-00001.parquet"]},
        {CONCRETE: {"train": 1030}},
        {"Age (day)": "int64", "strength": "float64"},
    )
    [found] = await HfSearch(store).find("Concrete Strength", rows=1030)
    assert found.id == CONCRETE
    assert found.splits == {"train": 1030}
    assert found.columns == {"Age (day)": "int64", "strength": "float64"}


@respx.mock
async def test_a_dataset_with_other_rows_than_the_paper_s_comes_last(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    """An "N=" may be something else ("N=100 Monte Carlo samples"): never a reason to hide the
    dataset, and to have the Planner told that nothing has its name."""
    ids = ["a/power-plant-hourly", "b/power-plant-by-region-and-fuel", "c/power-plant"]
    _hub(
        respx_mock,
        {"Power Plant": [_hit(i) for i in ids]},
        {i: ["train.parquet"] for i in ids},
        {ids[0]: {"train": 50_000}, ids[1]: {"train": 50_000}, ids[2]: {"train": 9_568}},
    )
    found = await HfSearch(store).find("Power Plant", rows=9_568)
    assert found is not None and [c.id for c in found] == [ids[2], ids[0]]


@respx.mock
async def test_one_split_or_all_of_them_may_have_the_paper_s_rows(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    kin = "someone/kin8nm"
    _hub(
        respx_mock,
        {"Wine Quality": [_hit(WINE)], "Kin8nm": [_hit(kin)]},
        {
            WINE: ["data/red-00000-of-00001.parquet", "data/white-00000-of-00001.parquet"],
            kin: ["data/train-0.parquet", "data/validation-0.parquet"],
        },
        {WINE: {"red": 1599, "white": 4898}, kin: {"train": 5785, "validation": 2407}},
    )
    search = HfSearch(store)
    # no dataset has the whole name "Wine Quality Red": its last word is left out, once
    [wine] = await search.find("Wine Quality Red", rows=1599)
    assert wine.splits == {"red": 1599, "white": 4898}
    assert [c.id for c in await search.find("Kin8nm", rows=8192)] == [kin]


@respx.mock
async def test_only_repositories_named_like_the_dataset_are_offered(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    """ "MR" is in `mrfakename/...` and in `openai/mrcr`, which are not the dataset."""
    _hub(
        respx_mock,
        {"MR": [_hit("mrfakename/music"), _hit("openai/mrcr"), _hit("someone/mr")]},
        {i: ["train.parquet"] for i in ("mrfakename/music", "openai/mrcr", "someone/mr")},
        {i: {"train": 10_662} for i in ("mrfakename/music", "openai/mrcr", "someone/mr")},
    )
    assert [c.id for c in await HfSearch(store).find("MR", rows=None)] == ["someone/mr"]


@respx.mock
async def test_without_the_rows_to_tell_only_a_close_name_is_offered(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    ids = [
        "a/africa-death-rate-from-heart-disease-by-age",
        "b/heart-disease-fake",
        "c/uci-heart-disease-303",
        "d/heart-disease-clean",
    ]
    _hub(
        respx_mock,
        {"heart disease": [_hit(i) for i in ids]},
        {i: ["train.parquet"] for i in ids},
        {i: {"train": 303} for i in ids},
    )
    search = HfSearch(store)
    assert [c.id for c in await search.find("heart-disease", rows=None)] == ids[2:]
    assert [c.id for c in await search.find("heart-disease", rows=303)] == [ids[0], *ids[2:]]


@respx.mock
async def test_what_jobs_cannot_fetch_is_left_out(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    """maxcembalest/boston_housing: its one parquet file is not named after a split."""
    ids = ["a/boston_housing", "b/boston_housing", "c/boston_housing", "../boston_housing"]
    _hub(
        respx_mock,
        {
            "Boston Housing": [
                _hit(ids[0]),
                _hit(ids[1], gated="manual"),
                _hit(ids[2], private=True),
                _hit(ids[3]),
            ]
        },
        {ids[0]: ["boston_housing_pred.parquet"], ids[1]: ["train.parquet"]},
        {i: {"train": 506} for i in ids},
    )
    assert await HfSearch(store).find("Boston Housing", rows=506) == []


@respx.mock
async def test_an_outage_is_not_an_empty_answer_and_is_not_remembered(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.get(f"{HF_API}/datasets").respond(503)
    search = HfSearch(store)
    assert await search.find("Concrete Strength", rows=None) is None
    assert await search.find("Concrete Strength", rows=None) is None
    assert route.call_count == 2


@respx.mock
async def test_one_dataset_that_does_not_answer_leaves_the_others(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get(f"{HF_API}/datasets/a/concrete-strength").respond(503)
    route = _hub(
        respx_mock,
        {"Concrete Strength": [_hit("a/concrete-strength"), _hit("b/concrete-strength")]},
        {"b/concrete-strength": ["train.parquet"]},
        {"b/concrete-strength": {"train": 1030}},
    )
    search = HfSearch(store)
    for _ in range(2):
        found = await search.find("Concrete Strength", rows=1030)
        assert found is not None and [c.id for c in found] == ["b/concrete-strength"]
    assert route.call_count == 2  # an answer with a part missing is not remembered


@respx.mock
async def test_a_search_is_made_once_a_day(
    store: Store, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = _hub(
        respx_mock,
        {"Concrete Strength": [_hit(CONCRETE)]},
        {CONCRETE: ["train.parquet"]},
        {CONCRETE: {"train": 1030}},
    )
    search = HfSearch(store)
    first = await search.find("Concrete Strength", rows=None)
    assert await search.find("Concrete Strength", rows=1030) == first
    assert route.call_count == 1
    monkeypatch.setattr(hf_search, "CACHE_TTL", timedelta(0))
    await search.find("Concrete Strength", rows=None)
    assert route.call_count == 2


@respx.mock
async def test_rows_and_columns_are_optional_and_bounded(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    _hub(
        respx_mock,
        {"heart disease": [_hit("a/heart-disease"), _hit("b/heart-disease")]},
        {i: ["train.parquet"] for i in ("a/heart-disease", "b/heart-disease")},
        {"b/heart-disease": {"train": 303}},
        {f"column\n{'x' * 500}{i}": "int64" for i in range(400)},
    )
    wide, unknown = await HfSearch(store).find("heart-disease", rows=303)
    assert unknown.splits == {"train": None}  # not known: the Planner is told so
    assert unknown.columns == {}
    assert len(wide.columns) <= 20
    assert all(len(name) <= 40 and name.isprintable() for name in wide.columns)
    assert len(json.dumps(wide.model_dump())) < 2_500


@pytest.mark.parametrize("body", [b"not json", b'{"error": "x"}', b"[1, null, {}]", b"[" * 100_000])
@respx.mock
async def test_a_malformed_answer_finds_nothing(
    store: Store, respx_mock: respx.MockRouter, body: bytes
) -> None:
    respx_mock.get(f"{HF_API}/datasets").respond(200, content=body)
    assert not await HfSearch(store).find("Concrete Strength", rows=None)


@respx.mock
async def test_a_description_that_did_not_come_is_not_remembered(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    route = _hub(
        respx_mock, {"Concrete Strength": [_hit(CONCRETE)]}, {CONCRETE: ["train.parquet"]}, {}
    )
    respx_mock.get(INFO_API).respond(503)
    for calls in (1, 2):
        found = await HfSearch(store).find("Concrete Strength", rows=None)
        assert found is not None and found[0].splits == {"train": None}
        assert route.call_count == calls


@respx.mock
async def test_a_remembered_answer_of_another_shape_is_asked_again(
    store: Store, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hub(
        respx_mock,
        {"Concrete Strength": [_hit(CONCRETE)]},
        {CONCRETE: ["train.parquet"]},
        {CONCRETE: {"train": 1030}},
    )

    async def old(provider: str, key: str, **kwargs: Any) -> dict[str, Any] | None:
        return {"other": 1} if provider == hf_search.CACHE_PROVIDER else None

    monkeypatch.setattr(store, "cache_get", old)
    found = await HfSearch(store).find("Concrete Strength", rows=None)
    assert found is not None and [c.id for c in found] == [CONCRETE]


@respx.mock
async def test_few_requests_are_made_and_fewer_at_once(
    store: Store, respx_mock: respx.MockRouter
) -> None:
    running, most = 0, 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        if request.url.path == "/api/datasets":
            word = request.url.params["search"]
            return httpx.Response(200, json=[_hit(f"u{i}/{word}") for i in range(10)])
        return httpx.Response(200, json={"siblings": [{"rfilename": "train.parquet", "size": 1}]})

    route = respx_mock.get(url__startswith="https://").mock(side_effect=slow)
    search = HfSearch(store)
    await asyncio.gather(*(search.find(f"name{i}", rows=None) for i in range(6)))
    assert most <= 4
    assert route.call_count <= 6 * 11


def test_a_dataset_of_thousands_of_odd_files_costs_nothing() -> None:
    """Each name was taken for a split and looked up in every file: minutes on the event loop."""
    files = {f"station_{i:05d}x.parquet": 1 for i in range(30_000)}
    started = time.perf_counter()
    assert fetchable_splits({"closed": False, "files": files}) == []
    assert time.perf_counter() - started < 1
    some = {f"part{i}/train-0.parquet": 1 for i in range(50)}
    assert fetchable_splits({"closed": False, "files": some}) == ["train"]


@respx.mock
async def test_one_name_searched_twice_at_once(store: Store, respx_mock: respx.MockRouter) -> None:
    """Production, 2027-01-02: Kim CNN's two claims are both on "MR". The second answer could not
    be stored next to the first, and the run ended with INTERNAL_ERROR."""
    _hub(
        respx_mock,
        {"Concrete Strength": [_hit(CONCRETE)]},
        {CONCRETE: ["train.parquet"]},
        {CONCRETE: {"train": 1030}},
    )
    search = HfSearch(store)
    asked = (search.find("Concrete Strength", rows=None) for _ in range(5))
    for found in await asyncio.gather(*asked):
        assert found is not None and [c.id for c in found] == [CONCRETE]

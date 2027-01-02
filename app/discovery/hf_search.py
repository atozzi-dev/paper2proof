"""Hugging Face datasets by name (A-93). The Planner wrote dataset ids from memory and a wrong
guess lost the claim, while a plain search finds a copy. A candidate is named like the dataset,
can be fetched by the provisioner (hf_datasets' rules); those with the rows the paper states come
first. Whether it is the paper's data is for the Planner to judge: its id, splits and
columns are written by whoever published it, so they are untrusted text."""

import asyncio
import hashlib
import json
import logging
import re
from typing import Any
from urllib.parse import quote, urlencode

import httpx
from pydantic import BaseModel, ConfigDict

from app.discovery.hf_datasets import (
    USUAL_SPLITS,
    HfDatasets,
    Info,
    RunCpu,
    fetchable_splits,
)
from app.discovery.hf_papers import CACHE_TTL, HF_API, HfUnavailable
from app.domain.discovery import HF_DATASET_ID, HF_SPLIT
from app.storage.store import Store

log = logging.getLogger(__name__)
INFO_API = "https://datasets-server.huggingface.co/info"
CACHE_PROVIDER = "hf_search"
# asked of the search, looked at, offered: the most downloaded first
HITS, DESCRIBED, CANDIDATES = 10, 5, 3
AT_ONCE = 4  # requests: more would get the other Hugging Face checks refused too
MAX_FIELD_CHARS, MAX_WORDS, MAX_WORD_CHARS = 200, 5, 30  # longer: a description, not a name
MAX_SPLITS_SHOWN, MAX_COLUMNS, MAX_COLUMN_CHARS, MAX_TYPE_CHARS = 6, 20, 40, 20
MIN_ROWS = 50  # "N=10" is more likely a number of runs
MAX_OTHER_WORDS = 1  # in a repository's name, when its rows do not show it is the dataset
ROWS_TOLERANCE = 0.01  # a header read as a row, a few rows left out

_WORD = re.compile(r"[^\W_]+")
_GENERIC = frozenset({"uci", "dataset", "datasets", "data", "set", "benchmark", "the", "task"})
# a part or an imitation of a dataset, by its own name
_NOT_THE_DATA = frozenset({"fake", "synthetic", "sample", "subset", "demo", "mini", "tiny", "toy"})
_COUNT = r"(\d{1,3}(?:,\d{3}){1,3}|\d{1,9})"
_ROWS = re.compile(
    rf"(?<![A-Za-z0-9_])N ?= ?{_COUNT}(?![\d.])"
    rf"|(?<![\d.,]){_COUNT} (?:samples|examples|instances|observations|rows|data points)\b"
)


class Candidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    splits: dict[str, int | None]  # those that can be fetched, with their rows (None: unknown)
    columns: dict[str, str]


def query_of(field: str) -> str | None:
    """The name to search for in a claim's `dataset` field; None when it describes the data
    instead ("a 10-parameter function t = ...")."""
    if len(field) > MAX_FIELD_CHARS:
        return None
    name = field.split("(")[0]
    if "=" in name:
        return None
    words = [w for w in _WORD.findall(name) if w.lower() not in _GENERIC]
    if not words or len(words) > MAX_WORDS or max(map(len, words)) > MAX_WORD_CHARS:
        return None
    if field[:1].isdigit() and len(words) > 2:  # "10-parameter function task"
        return None
    return " ".join(words)


def rows_of(text: str) -> int | None:
    """The data size a claim states, as `N=1,030` or "1,030 samples"."""
    found = _ROWS.search(text[:4096])
    rows = int((found[1] or found[2]).replace(",", "")) if found else 0
    return rows if rows >= MIN_ROWS else None


def _named_like(ident: str, query: str) -> bool:
    name = {w.lower() for w in _WORD.findall(ident.split("/")[-1])}
    return {w.lower() for w in _WORD.findall(query)} <= name and not name & _NOT_THE_DATA


def _other_words(ident: str, query: str) -> int:
    """How much more than the dataset's name a repository's name says."""
    name = {w.lower() for w in _WORD.findall(ident.split("/")[-1])}
    asked = {w.lower() for w in _WORD.findall(query)}
    return len([w for w in name - asked - _GENERIC if not w.isdigit()])


def same_rows(candidate: Candidate, rows: int | None) -> bool | None:
    """Whether a split or the whole dataset has the paper's rows; None when either is unknown."""
    known = [n for n in candidate.splits.values() if n is not None]
    if rows is None or len(known) != len(candidate.splits):
        return None
    return any(abs(n - rows) <= 1 + rows * ROWS_TOLERANCE for n in (*known, sum(known)))


def _clean(text: str, limit: int) -> str:
    return "".join(c if c.isprintable() else " " for c in text[: 2 * limit])[:limit].strip()


def _loaded(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (ValueError, RecursionError):
        raise HfUnavailable("Hugging Face returned a malformed body") from None


def parse_hits(body: bytes) -> Info:
    """The open datasets of a search answer, in its order."""
    data = _loaded(body)
    if not isinstance(data, list):
        raise HfUnavailable("Hugging Face returned a malformed body")
    ids = [
        d["id"]
        for d in data[:HITS]
        if isinstance(d, dict)
        and isinstance(d.get("id"), str)
        and HF_DATASET_ID.fullmatch(d["id"])
        and not (d.get("private") or d.get("gated") or d.get("disabled"))
    ]
    return {"ids": ids}


def parse_description(body: bytes) -> Info:
    """The rows of each split, and the columns of the first configuration (bounded text)."""
    data = _loaded(body)
    configs = data.get("dataset_info") if isinstance(data, dict) else None
    rows: dict[str, int] = {}
    columns: dict[str, str] = {}
    several: set[str] = set()
    for config in list(configs.values())[:20] if isinstance(configs, dict) else []:
        if not isinstance(config, dict):
            continue
        splits, features = config.get("splits"), config.get("features")
        for name, split in list(splits.items())[:50] if isinstance(splits, dict) else []:
            count = split.get("num_examples") if isinstance(split, dict) else None
            if HF_SPLIT.fullmatch(name) and isinstance(count, int) and count >= 0:
                several |= {name} & rows.keys()
                rows[name] = count
        if not columns and isinstance(features, dict):
            for name, feature in list(features.items())[:MAX_COLUMNS]:
                kind = feature.get("dtype") if isinstance(feature, dict) else None
                shown = kind if isinstance(kind, str) else type(feature).__name__
                columns[_clean(name, MAX_COLUMN_CHARS)] = _clean(shown, MAX_TYPE_CHARS)
    # a split of several configurations: which rows its files hold is not known here
    return {"rows": {s: n for s, n in rows.items() if s not in several}, "columns": columns}


class HfSearch:
    def __init__(self, store: Store, http: httpx.AsyncClient | None = None) -> None:
        self._store = store
        self._datasets = HfDatasets(store, http)
        self._slots = asyncio.Semaphore(AT_ONCE)

    async def find(
        self, name: str, *, rows: int | None, run_cpu: RunCpu | None = None
    ) -> list[Candidate] | None:
        """Up to CANDIDATES copies of the dataset a claim names. None when nothing can be said:
        the field is no name, or Hugging Face does not answer. The search only helps."""
        query = query_of(name)
        if query is None:
            return None
        try:
            found = await self._search(query, run_cpu)
            words = query.split()
            if not found and len(words) > 2:  # "Wine Quality Red" is a part of "Wine Quality"
                found = await self._search(" ".join(words[:-1]), run_cpu)
        except HfUnavailable as err:
            log.warning("dataset_search_unavailable", extra={"reason": str(err)})
            return None
        same = [c for c in found if same_rows(c, rows)]
        # "N=100" may be a number of samples: other rows are a reason to come last, not to hide
        close = [c for c in found if c not in same and _other_words(c.id, query) <= MAX_OTHER_WORDS]
        return [*same, *close][:CANDIDATES]

    async def _search(self, query: str, run_cpu: RunCpu | None) -> list[Candidate]:
        key = hashlib.sha256(query.lower().encode()).hexdigest()
        hit = await self._store.cache_get(CACHE_PROVIDER, key, max_age=CACHE_TTL)
        try:
            if hit is not None:
                return [Candidate.model_validate(c) for c in hit["candidates"]]
        except (KeyError, TypeError, ValueError):
            log.warning("dataset_search_cache_unreadable")  # of another release: asked again
        params = {"search": query, "filter": "format:parquet", "sort": "downloads"}
        url = f"{HF_API}/datasets?{urlencode({**params, 'direction': -1, 'limit': HITS})}"
        async with self._slots:
            answer = await self._datasets.fetch(url, run_cpu, parse_hits)
        ids = [i for i in (answer or {}).get("ids", []) if _named_like(i, query)][:DESCRIBED]
        described = await asyncio.gather(
            *(self._candidate(i, run_cpu) for i in ids), return_exceptions=True
        )
        found, whole = [], True
        for answer_of in described:
            if isinstance(answer_of, HfUnavailable):
                whole = False
            elif isinstance(answer_of, BaseException):
                raise answer_of
            elif answer_of is not None:
                found.append(answer_of[0])
                whole = whole and answer_of[1]
        if not whole:  # not remembered
            if not found:
                raise HfUnavailable("no dataset found by the search could be read")
            return found
        kept = {"candidates": [c.model_dump() for c in found]}
        await self._store.cache_put(CACHE_PROVIDER, key, kept)
        return found

    async def _candidate(self, ident: str, run_cpu: RunCpu | None) -> tuple[Candidate, bool] | None:
        """The dataset with the splits the provisioner can fetch, and whether its description
        came; None when it has none."""
        async with self._slots:
            splits = fetchable_splits(await self._datasets.info(ident, run_cpu))
        if not splits:
            return None
        try:
            url = f"{INFO_API}?dataset={quote(ident, safe='')}"
            async with self._slots:
                described = await self._datasets.fetch(url, run_cpu, parse_description) or {}
            came = True
        except HfUnavailable:  # only the description: the files are known
            described, came = {}, False
        rows = described.get("rows", {})
        # a file named after neither a usual split nor one Hugging Face shows holds something
        # else: the only file of a "boston_housing" is `boston_housing_pred.parquet`
        splits = [s for s in splits if s in rows or s in USUAL_SPLITS]
        if not splits:
            return None
        candidate = Candidate(
            id=ident,
            splits={s: rows.get(s) for s in splits[:MAX_SPLITS_SHOWN]},
            columns=described.get("columns", {}),
        )
        return candidate, came

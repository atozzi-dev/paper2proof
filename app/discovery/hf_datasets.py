"""Whether a planned Hugging Face dataset can be fetched: it exists, is public and ungated (jobs
never receive tokens), has parquet files for its split and fits its byte cap. These are the
rules of images/provisioner/provision.py::hf_fetch, checked at PLANNING so that a dataset id
the Planner made up is caught before any provisioning or GPU work."""

import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict

from app.discovery.hf_papers import CACHE_TTL, HF_API, HfUnavailable
from app.domain.discovery import DEFAULT_SPLIT, HF_SPLIT, MAX_SPLITS_BYTES
from app.domain.models import DatasetReq
from app.ingestion.arxiv import USER_AGENT
from app.storage.store import Store

MAX_INFO_BYTES = 8 * 2**20  # a dataset with tens of thousands of files: treated as unchecked
CACHE_PROVIDER = "hf_dataset"

Info = dict[str, Any]
MAX_SPLIT_FILES, MAX_NAMED_SPLITS = 5_000, 12  # of a dataset whose splits are looked for
USUAL_SPLITS = ("train", "validation", "test")
_SHARD = re.compile(r"-\d+(?:-of-\d+)?(?:-[0-9a-f]{16})?$")
_FOLDERS = frozenset({"data", "default", "plain_text"})  # usual folders that are no split
RunCpu = Callable[[Callable[[bytes], Info], bytes], Awaitable[Info]]


def split_files(names: Sequence[str], split: str) -> list[str]:
    """Parquet files of a split: a path segment named after it, or a file named
    `<split>.parquet` / `<split>-*.parquet` (the provisioner's rule, kept equal by a test)."""
    wanted = []
    for name in names:
        parts = name.split("/")
        if not name.endswith(".parquet"):
            continue
        file = parts[-1]
        if split in parts[:-1] or file == f"{split}.parquet" or file.startswith(f"{split}-"):
            wanted.append(name)
    return wanted


def _config(name: str, split: str) -> tuple[str, str]:
    """The folders of a split's file before and after the split's own part, if it has one. A
    dataset with several configurations, or folds, has different ones."""
    folders = name.split("/")[:-1]
    at = folders.index(split) if split in folders else len(folders)
    return "/".join(folders[:at]), "/".join(folders[at + 1 :])


def paired_files(names: Sequence[str], splits: Sequence[str]) -> list[list[str]] | None:
    """The files of two splits planned together: both from the one configuration that has them.
    None when none or several do, because the rows of one split may then be in the other's files
    (dair-ai/emotion's `unsplit/train` holds its test rows; folds share all of theirs)."""
    by_config: list[dict[tuple[str, str], list[str]]] = []
    for split in splits:
        found: dict[tuple[str, str], list[str]] = {}
        for name in split_files(names, split):
            found.setdefault(_config(name, split), []).append(name)
        by_config.append(found)
    common = set(by_config[0]).intersection(*by_config[1:])
    if len(common) != 1:
        return None
    [config] = common
    files = [found[config] for found in by_config]
    return files if len(set().union(*files)) == sum(map(len, files)) else None


def info_url(dataset_id: str) -> str:
    """The ids already match HF_DATASET_ID (correct_plan); quoted all the same."""
    return f"{HF_API}/datasets/{quote(dataset_id, safe='/')}?blobs=true"


def summarize(body: bytes) -> Info:
    """What the check needs from a dataset info answer, and all that is cached: the access
    flags and the parquet files with their sizes (CPU-bound: runs in the process pool)."""
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise HfUnavailable("Hugging Face returned a malformed body") from None
    if not isinstance(data, dict):
        raise HfUnavailable("Hugging Face returned a malformed body")
    siblings = data.get("siblings")
    files = (
        {
            s["rfilename"]: s["size"] if isinstance(s.get("size"), int) else 0
            for s in siblings
            if isinstance(s, dict)
            and isinstance(s.get("rfilename"), str)
            and s["rfilename"].endswith(".parquet")
        }
        if isinstance(siblings, list)
        else None
    )
    return {
        "closed": bool(data.get("private") or data.get("gated") or data.get("disabled")),
        "files": files,
    }


class DatasetProblem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    split: str | None
    reason: str  # written by this module, never by a model


class DatasetReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    kept: list[DatasetReq]
    dropped: list[DatasetProblem]
    unchecked: list[str]  # Hugging Face did not answer: kept, the provisioner checks again


def _problem(info: Info | None, req: DatasetReq, only: Sequence[str] | None = None) -> str | None:
    """`only`: the files it is fetched from next to the dataset's other split (A-75)."""
    if info is None:
        return "not found on Hugging Face (or private)"
    if info["closed"]:
        return "gated, private or disabled: jobs never receive Hugging Face tokens"
    files = info["files"]
    if not isinstance(files, dict):
        return "Hugging Face did not list its files"
    split = req.split or DEFAULT_SPLIT
    wanted = split_files(list(files), split) if only is None else only
    if not wanted:
        return f"has no parquet files for split {split}"
    total = sum(int(files[n]) for n in wanted)
    if total > req.max_bytes:
        return f"split {split} is {total} bytes, over its cap of {req.max_bytes}"
    return None


def _problems(info: Info | None, reqs: Sequence[DatasetReq]) -> list[str | None]:
    """What is wrong with each planned split of one dataset (one, or two: correct_plan)."""
    if len(reqs) != 2:
        return [_problem(info, req) for req in reqs]
    splits = [req.split or DEFAULT_SPLIT for req in reqs]
    listed = (info or {}).get("files")
    files: dict[str, Any] = listed if isinstance(listed, dict) else {}
    pair = paired_files(list(files), splits)
    found = [_problem(info, req, pair[i] if pair else None) for i, req in enumerate(reqs)]
    train = splits.index(DEFAULT_SPLIT) if DEFAULT_SPLIT in splits else 0
    if not any(found):
        if pair is None:
            found[1 - train] = (
                f"the files of split {splits[1 - train]} are not clearly apart from those of split "
                f"{splits[train]}"
            )
        elif sum(int(files[n]) for names in pair for n in names) > MAX_SPLITS_BYTES:
            found[1 - train] = f"the two splits together are over {MAX_SPLITS_BYTES} bytes"
    if found[1 - train] and not found[train]:  # alone, it is fetched from every configuration
        found[train] = _problem(info, reqs[train])
    if found[train] and not found[1 - train]:  # or the Coder would train on the test rows
        found[1 - train] = f"split {splits[1 - train]} is not fetched without split {splits[train]}"
    return found


def fetchable_splits(info: Info | None) -> list[str]:
    """The splits of a dataset the provisioner can fetch, as its files name them: a folder, or
    `<split>.parquet` / `<split>-00000-of-00001.parquet`."""
    files = (info or {}).get("files")
    if not isinstance(files, dict) or len(files) > MAX_SPLIT_FILES:
        return []  # this runs on the event loop: bounded
    named: dict[str, None] = {}
    for name in files:
        *folders, file = name.split("/")
        stem = file.removesuffix(".parquet")
        named |= dict.fromkeys([_SHARD.sub("", stem), *reversed(folders[-2:])])
    usual = [s for s in USUAL_SPLITS if s in named]
    splits = usual or [s for s in named if s not in _FOLDERS and HF_SPLIT.fullmatch(s)]
    if len(splits) > MAX_NAMED_SPLITS:  # names of files, not of splits
        return []
    return [s for s in splits if _problem(info, DatasetReq(kind="hf", id="x", split=s)) is None]


async def _inline(fn: Callable[[bytes], Info], body: bytes) -> Info:
    return fn(body)


class HfDatasets:
    def __init__(self, store: Store, http: httpx.AsyncClient | None = None) -> None:
        self._store = store
        self._http = http

    async def fetch(
        self, url: str, run_cpu: RunCpu | None, parse: Callable[[bytes], Info]
    ) -> Info | None:
        """GET with a byte cap; None for any non-200 but an outage (HF answers 401 for a
        repository that does not exist). An outage raises HfUnavailable, never cached."""
        client = self._http or httpx.AsyncClient(timeout=30)
        try:
            async with client.stream("GET", url, headers={"User-Agent": USER_AGENT}) as response:
                if response.status_code == 429 or response.status_code >= 500:
                    raise HfUnavailable(f"Hugging Face returned HTTP {response.status_code}")
                if response.status_code != 200:
                    return None
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_INFO_BYTES:
                        raise HfUnavailable("Hugging Face answer over the size cap")
        except httpx.HTTPError as err:
            raise HfUnavailable(f"Hugging Face unreachable: {type(err).__name__}") from None
        finally:
            if self._http is None:
                await client.aclose()
        return await (run_cpu or _inline)(parse, bytes(body))

    async def info(self, dataset_id: str, run_cpu: RunCpu | None) -> Info | None:
        url = info_url(dataset_id)
        key = hashlib.sha256(url.encode()).hexdigest()
        hit = await self._store.cache_get(CACHE_PROVIDER, key, max_age=CACHE_TTL)
        if hit is not None:
            cached: Info | None = hit.get("info")
            return cached
        info = await self.fetch(url, run_cpu, summarize)
        await self._store.cache_put(CACHE_PROVIDER, key, {"info": info})
        return info

    async def check(
        self, datasets: list[DatasetReq], run_cpu: RunCpu | None = None
    ) -> DatasetReport:
        problems: dict[int, str | None] = {}
        unchecked: list[str] = []
        for ident in dict.fromkeys(req.id for req in datasets):
            of = [i for i, req in enumerate(datasets) if req.id == ident]
            try:
                info = await self.info(ident, run_cpu)
            except HfUnavailable:
                unchecked.append(ident)
                continue
            problems |= zip(of, _problems(info, [datasets[i] for i in of]), strict=True)
        return DatasetReport(
            kept=[req for i, req in enumerate(datasets) if not problems.get(i)],
            dropped=[
                DatasetProblem(id=req.id, split=req.split, reason=reason)
                for i, req in enumerate(datasets)
                if (reason := problems.get(i))
            ],
            unchecked=unchecked,
        )

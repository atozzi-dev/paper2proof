"""Which data each claim of a plan is tested on (A-92). Production, 2027-01-01: the three dataset
ids of the MC Dropout plan did not exist; the plan went on with no dataset and the same three
claims, and the Coder looked for the data for 70 turns. The Planner says where the data of each
claim comes from, and code leaves out a claim whose data is not there. The Planner's word only
removes claims: it never counts as a measurement or a verdict (invariant 2)."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import Field, field_validator

from app.discovery.hf_search import Candidate
from app.discovery.known_datasets import KnownDataset, comes_with_code
from app.domain.discovery import DEFAULT_SPLIT, HF_DATASET_ID
from app.domain.models import Claim, DatasetReq, Plan

UNAVAILABLE = "unavailable"
IN_CODE = "code"
MAX_SPARE = 3  # claims offered in place of those without data


class PlanProposal(Plan):
    """What the Planner answers: a plan and, for each claim, the dataset it is tested on. The
    second part is used here and never stored."""

    claim_data: dict[str, str] = Field(default_factory=dict)

    @field_validator("claim_data", mode="before")
    @classmethod
    def _lenient(cls, value: object) -> object:
        """An entry of another shape says nothing; it is no reason to refuse the whole plan."""
        if not isinstance(value, dict):
            return {}
        return {k: v[:200] for k, v in value.items() if isinstance(k, str) and isinstance(v, str)}

    def plan(self) -> Plan:
        return Plan.model_validate(self.model_dump(exclude={"claim_data"}))


@dataclass(frozen=True)
class Found:
    """What the search found for the claims' dataset names, by claim id. A name that was not
    searched (a known dataset, data made in code) is not in it."""

    by_claim: Mapping[str, Sequence[Candidate]] = field(default_factory=dict)

    def ids(self) -> dict[str, Candidate]:
        return {c.id.lower(): c for found in self.by_claim.values() for c in found}


def is_dataset_id(source: str) -> bool:
    return "/" in source and HF_DATASET_ID.fullmatch(source) is not None


def _split_of(ident: str, claim_id: str, found: Found) -> str | None:
    """The split to fetch of a dataset the Planner named without planning it: the first of those
    the search found, its training split when it has one. None: the provisioner's default."""
    for candidate in found.by_claim.get(claim_id, ()):
        if candidate.id.lower() == ident.lower():
            splits = [*candidate.splits]
            return DEFAULT_SPLIT if DEFAULT_SPLIT in splits else splits[0]
    return None


def named_not_planned(
    plan: Plan, said: Mapping[str, str], claims: Mapping[str, Claim], found: Found
) -> list[DatasetReq]:
    """The datasets the Planner gives as a claim's data and forgot to list (A-92): they are
    planned and checked like the others, rather than taken for missing."""
    have = {d.id.lower() for d in plan.datasets}
    added: list[DatasetReq] = []
    for claim_id in plan.claim_ids:
        source, claim = said.get(claim_id, "").strip(), claims.get(claim_id)
        if claim is None or not is_dataset_id(source) or source.lower() in have or _in_code(claim):
            continue
        have.add(source.lower())
        added.append(DatasetReq(kind="hf", id=source, split=_split_of(source, claim_id, found)))
    return added


def claims_without_data(
    claim_ids: Sequence[str],
    said: Mapping[str, str],
    *,
    claims: Mapping[str, Claim],
    planned: Collection[str],
    lost: Collection[str],
    named: Mapping[str, Sequence[KnownDataset]],
) -> list[str]:
    """The claims whose data is not there. `planned` and `lost`: the ids of the datasets that can
    and cannot be fetched. Only a clear case counts: a claim nothing was said about stays, unless
    every dataset of the plan was lost and its data is not made in code."""
    have, gone = {i.lower() for i in planned}, {i.lower() for i in lost}
    missing = []
    for claim_id in claim_ids:
        if any(known.ids & have for known in named.get(claim_id, ())):
            continue
        source = said.get(claim_id, "").strip().lower()
        if source in have:
            continue
        claim = claims.get(claim_id)
        if source:
            an_id = is_dataset_id(source) and claim is not None and not _in_code(claim)
            without = source == UNAVAILABLE or source in gone or an_id
        else:
            without = bool(gone) and not have and claim is not None and not _in_code(claim)
        if without:
            missing.append(claim_id)
    return missing


_PERHAPS_IN_CODE = re.compile(  # as papers call the data of scikit-learn or of a generator
    r"\b(?:digits|iris|wine(?! quality)|breast[- ]cancer|diabetes|friedman|moons|circles|blobs"
    r"|gaussians?|generated|simulated|toy|arithmetic|functions?|equation)\b",
    re.IGNORECASE,
)


def _in_code(claim: Claim) -> bool:
    text = claim.dataset[:4096]
    return comes_with_code(text) or _PERHAPS_IN_CODE.search(text) is not None

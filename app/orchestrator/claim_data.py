"""Which data each claim of a plan is tested on (A-92). Production, 2027-01-01: the three dataset
ids of the MC Dropout plan did not exist; the plan went on with no dataset and the same three
claims, and the Coder looked for the data for 70 turns. The Planner says where the data of each
claim comes from, and code leaves out a claim whose data is not there. The Planner's word only
removes claims: it never counts as a measurement or a verdict (invariant 2)."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import Field, field_validator

from app.discovery.hf_datasets import USUAL_SPLITS
from app.discovery.hf_search import Candidate
from app.discovery.known_datasets import KnownDataset, comes_with_code, named_in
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


def _split_of(ident: str, claim: Claim, found: Found) -> str | None:
    """The split to fetch of a dataset the Planner named without planning it: the one the claim
    names ("Wine Quality Red"), else the training split or the only one. None: no telling."""
    for candidate in found.by_claim.get(claim.id, ()):
        if candidate.id.lower() == ident.lower():
            splits = [*candidate.splits]
            words = re.findall(r"\w+", claim.dataset[:200].lower())
            # "the test set" says what the paper reports on, not what to train on
            in_name = [s for s in splits if s.lower() in words and s not in USUAL_SPLITS]
            if len(in_name) == 1:
                return in_name[0]
            if DEFAULT_SPLIT in splits:
                return DEFAULT_SPLIT
            return splits[0] if len(splits) == 1 else None
    return DEFAULT_SPLIT


def named_not_planned(
    plan: Plan, said: Mapping[str, str], claims: Mapping[str, Claim], found: Found
) -> list[DatasetReq]:
    """The datasets the Planner gives as a claim's data and forgot to list (A-92): they are
    planned and checked like the others, rather than taken for missing."""
    have = {d.id.lower() for d in plan.datasets}
    added: list[DatasetReq] = []
    for claim_id in plan.claim_ids:
        source, claim = said.get(claim_id, "").strip(), claims.get(claim_id)
        if claim is None or not is_dataset_id(source) or source.lower() in have or in_code(claim):
            continue
        split = _split_of(source, claim, found)
        if split is None:
            continue
        have.add(source.lower())
        added.append(DatasetReq(kind="hf", id=source, split=split))
    return added


def claims_without_data(
    claim_ids: Sequence[str],
    said: Mapping[str, str],
    *,
    claims: Mapping[str, Claim],
    planned: Collection[str],
    lost: Collection[str],
    named: Mapping[str, Sequence[KnownDataset]],
    copies: Mapping[str, Collection[str]] | None = None,
) -> list[str]:
    """The claims whose data is not there. `planned` and `lost`: the ids of the datasets that can
    and cannot be fetched; `copies`: those the search found for a claim (lowercase). Only a clear
    case counts: a claim nothing was said about stays, unless every dataset of the plan was lost
    and its data is not made in code."""
    have, gone = {i.lower() for i in planned}, {i.lower() for i in lost}
    missing = []
    for claim_id in claim_ids:
        if any(known.ids & have for known in named.get(claim_id, ())):
            continue
        source = said.get(claim_id, "").strip().lower()
        found = (copies or {}).get(claim_id, ())
        if source in have or (source != UNAVAILABLE and have.intersection(found)):
            continue
        claim = claims.get(claim_id)
        if source:
            an_id = is_dataset_id(source) and claim is not None and not in_code(claim)
            without = source == UNAVAILABLE or source in gone or an_id
        else:
            without = bool(gone) and not have and claim is not None and not in_code(claim)
        if without:
            missing.append(claim_id)
    return missing


def needs_them_all(claim: Claim) -> bool:
    """ "MNIST to SST-2": the claim's data is several datasets, and its text does not name one of
    them as the one measured."""
    of_data, of_text = (named_in(field[:4096], "") for field in (claim.dataset, claim.text))
    return len(of_data) > 1 and len(of_text) != 1


def beyond_one_dataset(
    plan: Plan,
    said: Mapping[str, str],
    named: Mapping[str, Sequence[KnownDataset]],
    found: Found,
    claims: Mapping[str, Claim],
    selected: Collection[str],
) -> tuple[str, list[str]] | None:
    """(the dataset to keep, the claims that need another one), for a plan with several (A-101):
    a smoke run has the rows of one dataset only, so a script that reads two never passes it. The
    one kept serves most of the `selected` claims; those offered in place of others (A-97) only
    decide between equals. A claim whose data is not known stays. None when one is planned."""
    planned = {d.id.lower(): d.id for d in plan.datasets}
    if len(planned) < 2:
        return None
    uses: dict[str, set[str]] = {}
    for claim_id in plan.claim_ids:
        source = said.get(claim_id, "").strip().lower()
        known = [
            of.ids & planned.keys() for of in named.get(claim_id, ()) if of.ids & planned.keys()
        ]
        copies = {c.id.lower() for c in found.by_claim.get(claim_id, ())}
        claim = claims.get(claim_id)
        if len(known) > 1 and claim is not None and needs_them_all(claim):
            uses[claim_id] = set.intersection(*map(set, known))
            continue
        in_text = {i for of in named_in(claim.text[:4096], "") for i in of.ids} if claim else set()
        of_claim = set[str]().union(*known)
        for its in ({source}, of_claim & in_text, of_claim, copies):  # the text only narrows
            if its & planned.keys():
                uses[claim_id] = {*its} & planned.keys()
                break

    def serves(ident: str) -> tuple[int, int]:
        claims = [c for c, its in uses.items() if ident in its]
        return sum(c in selected for c in claims), len(claims)

    chosen = max(planned, key=serves)  # the first planned, of two that serve as many
    return planned[chosen], [c for c in plan.claim_ids if c in uses and chosen not in uses[c]]


_PERHAPS_IN_CODE = re.compile(  # as papers call the data of scikit-learn or of a generator
    r"\b(?:digits|iris|wine(?! quality)|breast[- ]cancer|diabetes|friedman|moons|circles|blobs"
    r"|gaussians?|generated|simulated|toy|arithmetic|functions?|equation)\b",
    re.IGNORECASE,
)


def in_code(claim: Claim) -> bool:
    text = claim.dataset[:4096]
    return comes_with_code(text) or _PERHAPS_IN_CODE.search(text) is not None

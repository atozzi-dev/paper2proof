"""A model reads the Coder's script before the run and says where it may measure the wrong thing
(A-74). Its findings are hints for the Coder and notes next to the result: they never stop a run
and never reach the verdict (invariant 2). Spike S16: two readings together found the defect in
8 of 9 wrong scripts, and flagged every right one at least once, hence the second look and the
"hints only".

The script, the claims and the findings are untrusted text: the request wraps them, the answers
are parsed strictly and bounded here."""

import asyncio
import json
import logging
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.domain.errors import P2PError
from app.models.client import Message, ModelClient, Role
from app.models.prompt_files import load_prompt
from app.models.untrusted import UNTRUSTED_NOTICE, wrap_untrusted
from app.orchestrator.budget import BudgetExceeded, KillSwitchActive
from app.orchestrator.setup_check import clean

log = logging.getLogger(__name__)

REVIEW_TIMEOUT_S = 150  # all the calls; the deep reading took 63 s at most, and every retry
# is booked in full
DEEP_TOKENS = 32_000  # what the deep reading may take: its max_output in config/models.yaml
DEEP_TIMEOUT_S = 90  # of them, for the deep reading: late, it must not cost the quick one (A-84)
MAX_FINDINGS = 10  # of one reading
PROBLEM_CHARS = 600
LINE_CHARS = 300
MIN_QUOTE = 8  # a shorter quote is in too many lines to name one
ANSWER_CHARS = 100_000
FILES_CHARS = 60_000
EXCERPT_CHARS = 16_000


class Finding(BaseModel):
    """`where` is written by code; `line`, `problem` and `fix` are model text."""

    model_config = ConfigDict(extra="forbid")

    claim_ids: list[str]
    where: str | None  # workspace/<path>:<line>, when the quoted line is in the script
    line: str
    problem: str
    fix: str


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # False: no reading, or no second look at what a reading found; what an earlier review
    # confirmed may still be in `findings`
    answered: bool
    findings: list[Finding]


def review_request(
    *,
    claims: Sequence[dict[str, Any]],
    measures: Sequence[dict[str, Any]],
    setup: Sequence[dict[str, Any]],
    facts: Sequence[str],
    excerpt: str,
    files: dict[str, str],
    script: str,
) -> str:
    """What both the readings and the second look are sent, the running script first."""

    def table(rows: Sequence[dict[str, Any]], source: str, limit: int) -> str:
        text = json.dumps(list(rows), indent=1, ensure_ascii=False)
        return wrap_untrusted(text, source=source, max_chars=limit)

    ordered = sorted(files, key=lambda name: (name != script, name))
    code = "\n\n".join(
        f"# file: {name}{' (the one that runs)' if name == script else ''}\n{files[name]}"
        for name in ordered
    )
    return "\n\n".join(
        [
            "Claims to test:",
            table(claims, "paper", 8000),
            "The metrics.json keys the script's author declared for each claim:",
            table(measures, "workspace", 4000),
            "Facts about the machine the script runs on:",
            wrap_untrusted("\n".join(facts), source="run", max_chars=4000),
            "Setup listed from the paper:",
            table(setup, "plan", 4000),
            "The paper, the experiment sections first:",
            wrap_untrusted(excerpt, source="paper", max_chars=EXCERPT_CHARS),
            "The script to review:",
            wrap_untrusted(code, source="workspace", max_chars=FILES_CHARS),
        ]
    )


def shown_files(files: dict[str, bytes], script: str) -> dict[str, str]:
    """The workspace as the reviewer sees it: the running script first, FILES_CHARS in all."""
    shown, left = {}, FILES_CHARS
    for name in sorted(files, key=lambda n: (n != script, n)):
        text = files[name][: 4 * left].decode("utf-8", "replace")[:left]
        left -= len(text)
        if text:
            shown[name] = text
    return shown


def _rows(text: str | None, key: str) -> list[dict[str, Any]] | None:
    """The objects of the list `key` in the JSON object the answer holds; None without one."""
    text = (text or "")[:ANSWER_CHARS]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data: Any = json.loads(text[start : end + 1])
    except (ValueError, RecursionError):
        return None
    rows = data.get(key) if isinstance(data, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else None


def _where(quote: str, files: dict[str, list[str]]) -> str | None:
    """The first line of the workspace that holds the first line of the quote."""
    wanted = next((part.strip() for part in quote.splitlines() if part.strip()), "")
    if len(wanted) < MIN_QUOTE:
        return None
    for path in sorted(files):
        for number, line in enumerate(files[path], 1):
            if wanted in line:
                return f"workspace/{path}:{number}"
    return None


def parse_defects(
    text: str | None, files: dict[str, str], measured: set[str]
) -> list[Finding] | None:
    """The defects that would invalidate a measured claim; None when there is no answer."""
    rows = _rows(text, "defects")
    if rows is None:
        return None
    lines = {path: source.splitlines() for path, source in files.items()}
    found: list[Finding] = []
    for row in rows:
        if len(found) == MAX_FINDINGS:
            break
        ids, line, problem = row.get("claim_ids"), row.get("line"), row.get("problem")
        if row.get("severity") != "invalidates" or not isinstance(ids, list):
            continue
        if not isinstance(line, str) or not isinstance(problem, str) or not clean(problem):
            continue
        named = sorted({i for i in ids if isinstance(i, str)} & measured)
        if not named:  # about a claim this experiment does not measure
            continue
        fix = row.get("fix")
        found.append(
            Finding(
                claim_ids=named,
                where=_where(line, lines),
                line=clean(line)[:LINE_CHARS],
                problem=clean(problem)[:PROBLEM_CHARS],
                fix=clean(fix)[:PROBLEM_CHARS] if isinstance(fix, str) else "",
            )
        )
    return found


def parse_checks(text: str | None) -> dict[int, str] | None:
    """The second look's decision for each finding id; None when there is no answer."""
    rows = _rows(text, "checks")
    if rows is None:
        return None
    return {
        row["id"]: row["decision"]
        for row in rows
        if type(row.get("id")) is int and isinstance(row.get("decision"), str)
    }


def _still_there(
    earlier: Sequence[Finding], files: dict[str, str], measured: set[str]
) -> list[Finding]:
    """The findings on the script as it was whose line the Coder left in, where it is now."""
    lines = {path: source.splitlines() for path, source in files.items()}
    found = [
        f.model_copy(update={"claim_ids": ids, "where": _where(f.line, lines)})
        for f in earlier
        if (ids := [i for i in f.claim_ids if i in measured])
    ]
    return [f for f in found if f.where is not None]


def _merged(findings: Sequence[Finding]) -> list[Finding]:
    """One finding per place: the readings often name the same line in other words."""
    kept: list[Finding] = []
    for finding in findings:
        same = next((k for k in kept if k.where is not None and k.where == finding.where), None)
        if same is None:
            kept.append(finding)
        else:
            same.claim_ids = sorted({*same.claim_ids, *finding.claim_ids})
    return kept


async def _ask(
    models: ModelClient, role: Role, prompt: str, request: str, run_id: str, step: str
) -> str | None:
    """The answer, or None: without a reviewer, or money for one, the run goes on."""
    system = load_prompt(prompt).render(untrusted_notice=UNTRUSTED_NOTICE)
    try:
        completion = await models.complete(
            role,
            [Message(role="system", content=system), Message(role="user", content=request)],
            run_id=run_id,
            step=step,
            prompt=prompt,
        )
    except (P2PError, BudgetExceeded, KillSwitchActive):
        return None
    except Exception as err:  # a bug or an odd answer here is no reason to lose the run
        log.warning("script review call failed: %s", type(err).__name__)
        return None
    return completion.content


async def review_experiment(
    models: ModelClient,
    request: str,
    files: dict[str, str],
    measured: set[str],
    *,
    run_id: str,
    step: str,
    earlier: Sequence[Finding] = (),
    deep: bool = True,
) -> Review:
    """`deep` False asks the quick reading alone: the run has no tokens for the other (A-84).
    `earlier` is what the review of the script before its last changes confirmed (A-83): the
    Coder may have fixed none of it, and new readings often do not repeat it."""
    left = _still_there(earlier, files, measured)
    try:
        async with asyncio.timeout(REVIEW_TIMEOUT_S):
            return await _review(models, request, files, measured, left, run_id, step, deep)
    except TimeoutError:
        return Review(answered=False, findings=_merged(left))


async def _review(
    models: ModelClient,
    request: str,
    files: dict[str, str],
    measured: set[str],
    left: Sequence[Finding],
    run_id: str,
    step: str,
    with_deep: bool,
) -> Review:

    async def read(role: Role) -> str | None:
        return await _ask(models, role, "reviewer_experiment", request, run_id, step)

    async def deep() -> str | None:
        try:
            async with asyncio.timeout(DEEP_TIMEOUT_S):
                return await read(Role.REVIEWER_DEEP)
        except TimeoutError:
            return None

    answers = await asyncio.gather(read(Role.REVIEWER), *([deep()] if with_deep else []))
    readings = [r for a in answers if (r := parse_defects(a, files, measured)) is not None]
    found = [*left, *(finding for reading in readings for finding in reading)]
    if not readings or not found:
        return Review(answered=bool(readings), findings=_merged(left))
    listed = [
        {"id": i, **f.model_dump(include={"claim_ids", "line", "problem"})}
        for i, f in enumerate(found, start=1)
    ]
    second = f"{request}\n\nThe findings to check:\n" + wrap_untrusted(
        json.dumps(listed, indent=1), source="reviewer", max_chars=20_000
    )
    checks = parse_checks(
        await _ask(models, Role.REVIEWER, "reviewer_confirm", second, run_id, step)
    )
    if checks is None:  # most first findings on a right script are wrong: never unchecked
        return Review(answered=False, findings=_merged(left))
    sure = [  # one confirmed before stays open unless this look clears it
        f
        for i, f in enumerate(found, start=1)
        if checks.get(i, "invalidates" if i <= len(left) else None) == "invalidates"
    ]
    return Review(answered=True, findings=_merged(sure))

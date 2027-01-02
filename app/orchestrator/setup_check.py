"""The paper's setup against what a run uses (docs/specs/execution-contracts.md §6.1).

The Planner lists the conditions the paper states (`Plan.setup`) and the Coder declares, at
finish, what its script uses for each. Everything here is deterministic and pure: models
supply the facts, this code compares them and decides whether the run is at the paper's scale.

Numbers are compared by value and looked up in the file the declaration cites: in a Python file
of the workspace, among the numbers its code uses too (A-76: not a comment, not a constant
nobody reads; said once, then the number does not count as the paper's). A tripwire and not a
proof: a constant that is only printed passes it.
Choices are stated by papers in prose that no text comparison matches with code, so for them
the Coder's declaration decides, as for a metric's unit (docs/LIMITATIONS.md).

The gate fails closed: a reduction the Planner states is never lost with a condition code
cannot keep, and every text is cleaned before it is stored (it is shown next to verdicts).
"""

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from app.domain.models import PlanSchedule, SetupItem, SetupKind, SetupRecord
from app.orchestrator.rate_check import optimizer_rates
from app.orchestrator.script_checks import constants, held_out_line, names_read, parsed
from app.verdict.calibration import LEARNING_RATE, TRAINING_LENGTH

MAX_SETUP_ITEMS = 8
MIN_CHOICE_CHARS = 2  # a shorter normalized choice says nothing
STORED_CHARS = 80  # the bound of SetupRecord's text fields
# A parsed file takes some 300 bytes a character, and the CPU workers serve every run: a larger
# workspace is searched as text only.
MAX_PARSED_CHARS = 500_000
_UNSIGNED = r"(?:\d[\d_]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUMBER = re.compile(rf"[-+]?{_UNSIGNED}")
# A numeric token of a file: never part of a name or of a longer number, and without commas,
# which separate arguments in code (`f(1,2)` holds 1 and 2).
_TOKEN = re.compile(rf"(?<![\w.]){_UNSIGNED}(?![\w.])")
_ROWS = r"(?:cases|examples|samples|rows|images|instances|points)"
# "training data size", "number of training examples": never "training batch size"
_TRAINING_ROWS = re.compile(
    rf"\btrain(?:ing)?[ -](?:(?:set|data|dataset|split) size|(?:(?:set|data) )?{_ROWS})$"
    r"|\b(?:size|rows) of (?:the )?train(?:ing)? (?:set|data|dataset|split)$"
)
# Rows the script makes, or takes from other data than the plan's dataset.
_OTHER_ROWS = re.compile(r"synthetic|generated|simulated|augmented|pre-?train")

# A-85: training by gradients, as the script's own text shows it.
_GRADIENTS = re.compile(
    r"\.\s*backward\b|['\"]backward['\"]|\bautograd\b|\btorch\.func\b|\boptim\b|Trainer\b"
    r"|\bGradientTape\b|\bvalue_and_grad\b"
)
_NUMBER_NEXT = r"[~≈]?\.?\d"
_PRETRAIN = re.compile(r"pre-?train")
_RATE_WORDS = r"(?:learning[ -]rate|\blr\b)"
_RATE_STATED = re.compile(rf"{_RATE_WORDS}s? ?(?:of|=|:|is)? ?{_NUMBER_NEXT}")
_RATE_AFTER = re.compile(rf"\d ?(?:(?:initial|constant|fixed|base) )?{_RATE_WORDS}")
# What may stand before the number when the condition itself is the learning rate.
_RATE_VALUE = re.compile(
    r"(?:(?:initial|constant|fixed|base|of|with|adam|adamw|sgd|rmsprop|adagrad|nadam|lion)[ ,:]+)*"
    rf"{_NUMBER_NEXT}"
)
# The shape of its schedule or one of its ends: not the learning rate itself.
_RATE_SHAPE = re.compile(
    rf"{_RATE_WORDS} (?:decay|schedul|warm|drop|milestone|factor|anneal|step)"
    rf"|(?:decay|warm-?\s?up|final|end|min|minimum|max|maximum)(?: of)?(?: the)? {_RATE_WORDS}"
)
_RATE_END = re.compile(
    r"(?:decay\w*|warm-?\s?up|final|end|min|minimum|max|maximum|to)(?: an?| the)? $"
)
_LBFGS = re.compile(r"\bl-?bfgs\b")  # a line search finds its step
_OTHER_OPTIMIZER = re.compile(r"\badam|\bsgd\b|\brmsprop\b|\badagrad\b|\bmomentum\b|\bnadam\b")
_UNIT = r"(?:epochs?|iterations?|steps?|updates?)"
_LENGTH_NAME = re.compile(
    rf"\bepochs?\b|^{_UNIT}\b|\btrain(?:ing)? (?:length|time|duration)\b"
    r"|\b(?:train(?:ing)?|total|max(?:imum)?|number of|num|gradient|optimi[sz](?:er|ation)|sgd)"
    rf" (?:(?:training|gradient|optimi[sz](?:er|ation)|sgd) )?{_UNIT}\b"
    r"|\b(?:train(?:ing)?|total) (?:environment )?timesteps\b"
)
_LENGTH_VALUE = re.compile(rf"(?:(?:up to|about|approximately|for|around) )?{_NUMBER_NEXT}")
# A length inside a longer text, where the text is about the training as a whole.
_LENGTH_TEXT = re.compile(r"^(?:train|schedule|optimi[sz])")
_LENGTH_STATED = re.compile(
    rf"(?<![\w.])\d[\d.,]* ?(?:k|m|thousand|million)? ?(?:(?:training|gradient) )?{_UNIT}\b"
    r"(?! (?:without|of warm|warm|per|decay|patience|interval))"
)
_NOT_THE_LENGTH = re.compile(
    r"\b(?:every|each|at|after|and|or|last|first|next|patience|warm-?\s?up|decay\w*)"
    r"(?: (?:of|for|the|at|over))*[ :=(]*$"
)
# Another phase or another loop than the training, or a rhythm inside it.
_OTHER_LOOP = re.compile(
    r"warm-?\s?up|pre-?train|decay|milestone|drop|patience|early|interval|eval|inference|sampling"
    r"|diffusion (?!training)|attack|\bpgd\b|langevin|solver|\bode\b|\btime steps\b|\blocal\b"
    r"|\binner\b|rollout|unroll|\bper\b|\bevery\b|\bstep[ -]size\b"
)


class Declared(NamedTuple):
    """What `finish` declares for one condition: the value the script uses, the file that
    states it, and whether that is the paper's choice (read for a CHOICE only)."""

    id: str
    value: str
    where: str
    as_paper: bool


def clean(text: str) -> str:
    """One line with no control, format or other invisible characters (ANSI escapes, bidi
    overrides): model text that is stored and later shown next to verdicts."""
    spaced = "".join(" " if ch.isspace() else ch for ch in text)
    visible = "".join(ch for ch in spaced if not unicodedata.category(ch).startswith("C"))
    return " ".join(visible.split())


def _cut(text: str) -> str:
    """The Planner's text is read leniently and cut here to what a record holds."""
    return text[:STORED_CHARS].rstrip()


def as_number(text: str) -> float | None:
    """The finite number a value states ("2000", "2e3", "2,000"), or None."""
    cleaned = text.strip().replace(",", "")
    if not _NUMBER.fullmatch(cleaned):
        return None
    try:
        value = float(cleaned)
    except ValueError:  # "2__000" passes the pattern, not float()
        return None
    return value if math.isfinite(value) else None


def normal(text: str) -> str:
    """Casefolded, letters and digits only: "L-BFGS" and "lbfgs" are the same choice."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def same_value(kind: SetupKind, a: str, b: str) -> bool:
    if kind is SetupKind.NUMBER:
        x, y = as_number(a), as_number(b)
        return x is not None and y is not None and math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0)
    return bool(normal(a)) and normal(a) == normal(b)


def _planned(item: SetupItem) -> str:
    """Left out, the planned value is the paper's."""
    return item.paper if item.planned is None else item.planned


def _plans_other(item: SetupItem) -> bool:
    """The Planner states a value other than the paper's: a reduction, however it is written
    and whether or not code can keep the condition."""
    if item.planned is None:
        return False
    if same_value(SetupKind.NUMBER, item.planned, item.paper):
        return False
    if same_value(SetupKind.CHOICE, item.planned, item.paper):
        return False
    return clean(item.planned) != clean(item.paper)


def _tidy(item: SetupItem) -> SetupItem | None:
    """The condition with its text cleaned, or None when nothing is left of its name or of the
    paper's value. A NUMBER the paper states in words ("200 epochs") is kept as a CHOICE:
    dropped, it would take the reduction planned on it out of the gate."""
    name, paper = _cut(clean(item.name)), _cut(clean(item.paper))
    planned = None if item.planned is None else _cut(clean(item.planned)) or None
    if not name or not paper:
        return None
    # The kind follows the values, not the Planner's label: numbers are compared as numbers
    # (as text, "1.0" and "10" would normalize to the same choice), words as a choice.
    numeric = as_number(paper) is not None and (planned is None or as_number(planned) is not None)
    kind = SetupKind.NUMBER if numeric else SetupKind.CHOICE
    return item.model_copy(
        update={
            "name": name,
            "kind": kind,
            "paper": paper,
            "planned": planned,
            "id": item.id[:8],
            "source_ref": _cut(clean(item.source_ref)),
        }
    )


def usable(item: SetupItem) -> bool:
    """Whether code can compare this condition at all."""
    if item.kind is SetupKind.NUMBER:
        return as_number(item.paper) is not None and as_number(_planned(item)) is not None
    return min(len(normal(item.paper)), len(normal(_planned(item)))) >= MIN_CHOICE_CHARS


def _select(items: Sequence[SetupItem]) -> tuple[list[SetupItem], list[SetupItem]]:
    """(kept, dropped): the conditions code can check, one per name, at most MAX_SETUP_ITEMS,
    those that plan a reduction first so that the cap or a repeated name never drops one; and
    the listed conditions that were not kept, as the Planner wrote them."""
    tidied = [(index, _tidy(item)) for index, item in enumerate(items)]
    candidates = [(i, t) for i, t in tidied if t is not None and usable(t)]
    candidates.sort(key=lambda pair: not _plans_other(pair[1]))  # stable: reductions first
    kept: list[tuple[int, SetupItem]] = []
    names: set[str] = set()
    for index, item in candidates:
        name = normal(item.name)
        if name in names or len(kept) == MAX_SETUP_ITEMS:
            continue
        names.add(name)
        kept.append((index, item))
    taken = {index for index, _ in kept}
    return [item for _, item in kept], [item for i, item in enumerate(items) if i not in taken]


def correct_setup(items: Sequence[SetupItem]) -> tuple[list[SetupItem], list[str]]:
    """The conditions code can check (`_select`), renumbered s1, s2, ..., each with its text
    cleaned and its planned value filled in. The note is code-written and gives only a
    count."""
    selected, dropped = _select(items)
    kept = [
        item.model_copy(update={"id": f"s{number}", "planned": _planned(item)})
        for number, item in enumerate(selected, start=1)
    ]
    if not dropped:
        return kept, []
    plural = "s" if len(dropped) != 1 else ""
    return kept, [
        f"{len(dropped)} setup condition{plural} dropped (not comparable, repeated or beyond "
        f"the first {MAX_SETUP_ITEMS})"
    ]


def reduced_by(items: Sequence[SetupItem], listed: Sequence[SetupItem] | None = None) -> list[str]:
    """Why a plan with these (corrected) conditions cannot be at full scale: nothing to check
    it against, a value planned away from the paper's, or, among the conditions the Planner
    `listed`, one that could not be kept but planned something else. Empty when nothing
    reduces it."""
    lost = sum(_plans_other(item) for item in _select(listed)[1]) if listed is not None else 0
    notes = (
        [
            f"scale REDUCED: {item.name} planned {_planned(item)}, the paper uses {item.paper}"
            for item in items
            if not same_value(item.kind, _planned(item), item.paper)
        ]
        if items
        else ["scale REDUCED: the plan lists no condition of the paper's setup to check"]
    )
    if lost:  # code-written, a count only: the dropped text is not repeated
        plural = "s" if lost != 1 else ""
        notes.append(
            f"scale REDUCED: {lost} listed condition{plural} that could not be kept planned "
            "something else than the paper's value"
        )
    return notes


def _numbers_in(text: str) -> list[float]:
    """Every number written in a file as a whole numeric token (unsigned: the sign is
    punctuation there), found in one pass."""
    found = (as_number(token.group()) for token in _TOKEN.finditer(text))
    return [value for value in found if value is not None]


def number_written_in(value: str, text: str) -> bool:
    """Whether `text` (a file) states the number `value`."""
    return _written(value, _numbers_in(text))


def _written(value: str, numbers: Sequence[float]) -> bool:
    target = as_number(value)
    if target is None:
        return False
    return any(math.isclose(n, abs(target), rel_tol=1e-9, abs_tol=0.0) for n in numbers)


def _numbers_of(values: Sequence[object]) -> list[float]:
    """The numbers among a file's literals; a text may hold one ("--epochs=200")."""
    found: list[float] = []
    for value in values:
        if isinstance(value, str):
            found += _numbers_in(value)
        elif isinstance(value, int | float) and not isinstance(value, bool):
            number = as_number(str(value)) if abs(value) < 1e300 else None
            found += [] if number is None else [abs(number)]
    return found


class _Numbers(NamedTuple):
    """The numbers of a Python file: those its code uses, and those of names nobody reads."""

    used: list[float]
    idle: list[tuple[str, list[float]]]


def _why_unused(value: str, where: str, code: _Numbers) -> str | None:
    if _written(value, code.used):
        return None
    for name, numbers in code.idle:
        if _written(value, numbers):
            name = name[:STORED_CHARS]
            return f"{value} is only given to {name} in {where}, which nothing reads"
    return f"{value} is in {where}, but not as a number its code uses"


def _code_numbers(cited: set[str], sources: Mapping[str, str]) -> dict[str, _Numbers]:
    """The numbers of the cited files; empty when they cannot be told apart. One tree at a time
    is kept, besides the cited ones."""
    if sum(map(len, sources.values())) > MAX_PARSED_CHARS:
        return {}
    read: set[str] = set()
    trees = {}
    for path, text in sources.items():
        tree = parsed(text)
        if tree is None:
            continue
        names = names_read(tree)
        if names is None:
            return {}
        read |= names
        if path in cited:
            trees[path] = tree
    found = {}
    for path, tree in trees.items():
        literals = constants(tree, frozenset(read))
        idle = [(name, _numbers_of([value])) for name, value in literals.idle]
        found[path] = _Numbers(_numbers_of(literals.used), idle)
    return found


def unused_numbers(
    items: Sequence[SetupItem],
    declared: Sequence[Declared],
    files: Mapping[str, str],
    sources: Mapping[str, str],
) -> dict[str, str]:
    """The declared numbers that the cited workspace Python file states but does not use, with
    the reason, for a declaration `setup_problems` accepted. `sources` is all the Python of the
    workspace: what may read a constant. A file that does not parse is left to the text search,
    like one of the repository, whose names files we do not see may read. The reasons carry the
    Coder's own words only."""
    numbers = {item.id for item in items if item.kind is SetupKind.NUMBER}
    looked = [d for d in declared if d.id in numbers and d.where in files and d.where in sources]
    code = _code_numbers({d.where for d in looked}, sources) if looked else {}
    found = {}
    for d in looked:
        if d.where in code:
            why = _why_unused(clean(d.value), clean(d.where), code[d.where])
            if why is not None:
                found[d.id] = why
    return found


def _is_learning_rate(item: SetupItem) -> bool:
    name = clean(item.name).casefold()
    return (
        item.kind is SetupKind.NUMBER
        and re.search(_RATE_WORDS, name) is not None
        and not _RATE_SHAPE.search(name)
        and not _PRETRAIN.search(name)
    )


def other_rates(
    items: Sequence[SetupItem],
    declared: Sequence[Declared],
    sources: Mapping[str, str],
    args: Sequence[str] = (),
) -> dict[str, str]:
    """The learning rates declared from a workspace Python file that no optimizer is given
    (A-95), each with the ones they are given. Empty when a rate cannot be followed in the code;
    a number of the run's own `args` counts as given."""
    wanted = {item.id for item in items if _is_learning_rate(item)}
    looked = [d for d in declared if d.id in wanted and d.where in sources]
    rates = optimizer_rates(sources) if looked else None
    if rates is None:
        return {}
    given = [*(abs(rate) for rate in rates), *_numbers_of(args)]
    shown = ", ".join(f"{rate:g}" for rate in rates[:4])
    return {d.id: shown for d in looked if not _written(clean(d.value), given)}


def setup_problems(
    items: Sequence[SetupItem],
    declared: Sequence[Declared],
    files: Mapping[str, str],
) -> list[str]:
    """What is wrong with a finish declaration: ids first, then unknown files, then values
    that are empty, numbers that are not numbers or not written in the file they cite; one
    kind at a time. `files` maps `workspace/<path>` and `repo/<path>` to their text; each
    cited file is scanned once. The messages go back to the Coder outside the untrusted
    wrapper, so they carry ids and the Coder's own words only, never a condition's name or
    values (the paper's text)."""
    ids = [d.id for d in declared]
    known = {item.id: item for item in items}
    problems = [f"{i} is declared more than once" for i in dict.fromkeys(ids) if ids.count(i) > 1]
    problems += [
        f"{i} is not a condition of the plan" for i in dict.fromkeys(ids) if i not in known
    ]
    problems += [f"{item.id} is not declared" for item in items if item.id not in ids]
    if problems:
        return problems
    problems = [
        f"{d.id}: {clean(d.where)} is not a file of the workspace or of the repository"
        for d in declared
        if d.where not in files
    ]
    if problems:
        return problems
    numbers: dict[str, list[float]] = {}
    for d in declared:
        value = clean(d.value)
        if not value:
            problems.append(f"{d.id}: the declared value is empty")
        elif known[d.id].kind is not SetupKind.NUMBER:
            continue  # a choice is declared, not looked up
        elif as_number(value) is None:
            problems.append(f"{d.id}: {value} is not a number")
        else:
            if d.where not in numbers:
                numbers[d.where] = _numbers_in(files[d.where])
            if not _written(value, numbers[d.where]):
                problems.append(f"{d.id}: {value} is not written in {clean(d.where)}")
    return problems


def impossible_rows(
    items: Sequence[SetupItem], declared: Sequence[Declared], rows: int | None
) -> list[str]:
    """The conditions on the number of training rows declared as large as the only split on disk
    (A-76). `rows` is what provisioning counted there: the test rows come out of it too."""
    if rows is None:
        return []
    sizes = {i.id for i in items if _is_training_rows(i)}
    values = {d.id: as_number(clean(d.value)) for d in declared if d.id in sizes}
    return [ident for ident, value in values.items() if value is not None and value >= rows]


def _is_training_rows(item: SetupItem) -> bool:
    name = clean(item.name).casefold()
    if item.kind is not SetupKind.NUMBER or _OTHER_ROWS.search(name):
        return False
    return _TRAINING_ROWS.search(name) is not None


def held_out_rows(
    items: Sequence[SetupItem],
    declared: Sequence[Declared],
    rows: int | None,
    sources: Mapping[str, str],
) -> dict[str, str]:
    """The conditions on the number of training rows declared as the whole training split (of
    `rows` rows) by a script that also sets the size of a validation set (A-85), each with the
    `file:line` that sets it. A tripwire on the names of the script's variables."""
    whole = impossible_rows(items, declared, rows)
    if not whole or sum(map(len, sources.values())) > MAX_PARSED_CHARS:
        return {}
    for path, code in sources.items():
        if (line := held_out_line(code)) is not None:
            return dict.fromkeys(whole, f"{path}:{line}")
    return {}


def held_out_doubt(value: str) -> str:
    """What a record shows for a count of `held_out_rows`."""
    return f"{clean(value)[:20]} declared; validation rows are taken out of them"


def unstated_schedule(
    items: Sequence[SetupItem], sources: Mapping[str, str], quoted: PlanSchedule | None = None
) -> list[str]:
    """Which of the training length and the learning rate the paper does not give with a number,
    for a script that trains by gradients (A-85): we chose them. The Planner's checked quotes say
    it (A-86); without them, the conditions' words do. Empty when the paper gives both, or when
    nothing in the workspace's own code is trained that way."""
    if not any(_GRADIENTS.search(code) for code in sources.values()):
        return []
    stated = [(clean(i.name).casefold(), clean(i.paper).casefold()) for i in items]
    missing = []
    if quoted is not None:
        length, rate = quoted.training_length is not None, quoted.learning_rate is not None
    else:
        length = any(_gives_length(name, paper) for name, paper in stated)
        rate = any(_gives_rate(name, paper) for name, paper in stated)
    if not length:
        missing.append(TRAINING_LENGTH)
    texts = " ; ".join(f"{name} {paper}" for name, paper in stated)
    line_search = _LBFGS.search(texts) is not None and _OTHER_OPTIMIZER.search(texts) is None
    if not line_search and not rate:
        missing.append(LEARNING_RATE)
    return missing


def _gives_length(name: str, paper: str) -> bool:
    if _OTHER_LOOP.search(name) or _RATE_SHAPE.search(name):
        return False
    if _LENGTH_NAME.search(name) and _LENGTH_VALUE.match(paper):
        return True
    return _LENGTH_TEXT.search(name) is not None and any(
        not _NOT_THE_LENGTH.search(paper[: found.start()])
        for found in _LENGTH_STATED.finditer(paper)
    )


def _gives_rate(name: str, paper: str) -> bool:
    if _RATE_SHAPE.search(name) or _PRETRAIN.search(name):
        return False
    if re.search(_RATE_WORDS, name) and _RATE_VALUE.match(paper):
        return True
    return _RATE_AFTER.search(paper) is not None or any(
        not _RATE_END.search(paper[: found.start()]) for found in _RATE_STATED.finditer(paper)
    )


def _matches_paper(item: SetupItem, declared: Declared) -> bool:
    """A number by its value against the paper's, never against the plan's (a reduction the
    plan chose is still a difference from the paper); a choice by the declaration."""
    if item.kind is SetupKind.NUMBER:
        return same_value(item.kind, declared.value, item.paper)
    return declared.as_paper


def rows_doubt(value: str, rows: int) -> str:
    """What a record shows for a count of `impossible_rows`: what was checked, no more."""
    return f"{clean(value)[:20]} declared; {rows} rows on disk, test rows included"


def unused_doubt(value: str) -> str:
    """The same, for a number of `unused_numbers`."""
    return f"{clean(value)[:20]} declared; not found in use in the code"


def rate_doubt(value: str, given: str) -> str:
    """The same, for a learning rate of `other_rates`."""
    return f"{clean(value)[:20]} declared; the optimizer is given {given}"[:STORED_CHARS]


def setup_records(
    items: Sequence[SetupItem],
    declared: Sequence[Declared],
    doubts: Mapping[str, str] | None = None,
) -> list[SetupRecord]:
    """One record per condition, in the plan's order, for a declaration `setup_problems`
    accepted. Every text is cleaned: the records are shown with the verdicts. `doubts` maps a
    condition to what is shown instead of the declared number (`rows_doubt`, `unused_doubt`,
    `rate_doubt`): it never counts as the paper's."""
    by_id = {d.id: d for d in declared}
    doubts = doubts or {}
    return [
        SetupRecord(
            id=item.id,
            name=clean(item.name),
            kind=item.kind,
            paper=clean(item.paper),
            planned=clean(_planned(item)),
            used=doubts.get(item.id) or clean(by_id[item.id].value),
            where=clean(by_id[item.id].where),
            matches_paper=item.id not in doubts and _matches_paper(item, by_id[item.id]),
        )
        for item in items
    ]


def off_plan(items: Sequence[SetupItem], declared: Sequence[Declared]) -> list[str]:
    """Ids whose declaration departs from the plan: a number other than the planned one, or a
    choice declared not the paper's while the plan follows the paper. Worth one hint: the
    planned value may simply not run here."""
    by_id = {d.id: d for d in declared}
    out = []
    for item in items:
        used = by_id[item.id]
        if item.kind is SetupKind.NUMBER:
            departs = not same_value(item.kind, used.value, _planned(item))
        else:
            departs = not used.as_paper and same_value(item.kind, _planned(item), item.paper)
        if departs:
            out.append(item.id)
    return out

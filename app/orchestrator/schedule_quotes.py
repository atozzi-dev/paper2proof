"""The sentences of the paper that give the training schedule (A-86). The Planner quotes them;
here code checks that the paper has the sentence and that it is about what it is quoted for.
Anything doubtful is dropped: the schedule then counts as ours, which can only make a verdict
more cautious."""

import re

from app.domain.models import PlanSchedule
from app.orchestrator.setup_check import clean

MIN_QUOTE = 10  # letters and digits: a sentence, not a number found anywhere
MAX_QUOTE = 300  # what the plan keeps of a quote

_NUMBER = r"(?<![\w.,])\d[\d.,]*(?:\s?\^\s?\{?-?\d+\}?|e-?\d+)?"
_WORDS = (
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty"
    r"|eighty|ninety|hundred)\b"
)
_UNITS = r"(?:epoch|iteration|step|timestep|update|round)"
_BETWEEN = r"[\s$}{~\\,-]{0,4}"
_LENGTH = re.compile(
    rf"(?:{_NUMBER}{_BETWEEN}(?:k|m|thousand|million|hundred)?|{_WORDS}){_BETWEEN}"
    r"(?:(?:full|total|training|gradient|optimi[sz]ation|optimi[sz]er|sgd|parameter|weight) ){0,2}"
    rf"{_UNITS}s?\b(?![ -]size)"
    rf"|\b{_UNITS}s(?: (?:is|are|was|were))?(?: (?:set|fixed|equal))?(?: to| of)?[\s$=:|&]{{1,5}}"
    rf"{_NUMBER}"
)
_TRAINS = re.compile(r"(?<!pre)(?<!pre[- ])\btrain(?:ed|ing|s)?\b")
# Another phase or another loop than the whole training, or a rhythm inside it.
_NOT_LENGTH = re.compile(
    r"warm|pre-?\s?train|fine-?\s?tun|patience|early|stopp|decay|milestone|drop|divid|reduc|halv"
    r"|multipl|interval|evaluat|validat|inference|sampling|solver|rollout|unroll|\binner\b"
    r"|\blocal\b|\b(?:every|each|at|after|last|first|next|from)(?: the)?[\s$(=:]*$"
)
_LENGTH_OF_ELSE = re.compile(
    r"\s*(?:per|every|each)\b"
    r"|(?:[ -](?!with|and|using|then|before|after|followed)[\w-]+){0,3}"
    r"[ -](?:warm|pre-?\s?train|patience|decay|interval)"
)

_RATE = re.compile(
    r"learning[ -]rates?|\blr\b|\bstep[ -]?sizes?\b|\\(?:eta|alpha)\b|[\u03b7\u03b1]"
)
_RATE_NUMBER = re.compile(r"(?<![\w.,])(?:\d[\d.,]*|\.\d+)(?:\s?\^\s?\{?-?\d+\}?|e-?\d+)?")
_RATE_FIRST = re.compile(
    rf"[\s$}}]{{0,3}}(?:(?:as|the|a|initial|constant|fixed|base) ){{0,3}}(?:{_RATE.pattern})"
    r"(?! (?:decay|schedul|warm|drop|factor))"
)
# Between the words "learning rate" and the number: its shape, its end, or a reference.
_NOT_RATE = re.compile(
    r"decay|schedul|warm|drop|divid|reduc|halv|multipl|factor|anneal|milestone|final|minim|momentum"
    r"|dropout|weight|batch|\bevery\b|epoch|iteration|\bsteps?\b|\btable|\bsec|\bfig|append|\["
)


def checked_schedule(schedule: PlanSchedule | None, paper: str | None) -> PlanSchedule | None:
    """The quotes that the paper's text really has (letters and digits compared) and that give
    the training length, or the learning rate, with a number. None without quotes or without a
    text: the conditions are then read by their words, as before."""
    if schedule is None or not paper:
        return None
    text = _letters(paper)

    def found(quote: str | None) -> str:
        line = clean(quote or "")
        letters = _letters(line)
        return line if len(letters) >= MIN_QUOTE and letters in text else ""

    length, rate = found(schedule.training_length), found(schedule.learning_rate)
    return PlanSchedule(
        training_length=length[:MAX_QUOTE].strip() if _gives_length(length.casefold()) else None,
        learning_rate=rate[:MAX_QUOTE].strip() if _gives_rate(rate.casefold()) else None,
    )


def _letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _gives_length(line: str) -> bool:
    """A number of epochs or steps that is not said to be of something else. The words since the
    number before it count, or since "train": "decays its learning rate and trains for 90"."""
    start = 0
    for found in _LENGTH.finditer(line):
        before = line[start : found.start()]
        for trains in _TRAINS.finditer(before):
            before = before[trains.end() :]
            break
        if not _NOT_LENGTH.search(before) and not _LENGTH_OF_ELSE.match(line, found.end()):
            return True
        start = found.end()
    return False


def _gives_rate(line: str) -> bool:
    """A number right after the words "learning rate", or right before them."""
    start = 0
    for found in _RATE_NUMBER.finditer(line):
        names = list(_RATE.finditer(line, start, found.start()))
        if names and not _NOT_RATE.search(line, names[-1].end(), found.start()):
            return True
        if _RATE_FIRST.match(line, found.end()):
            return True
        start = found.end()
    return False

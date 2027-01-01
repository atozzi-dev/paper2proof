"""The sentences of the paper that give the training schedule (A-86). The Planner quotes them;
here code checks that the paper has the sentence and that it is about what it is quoted for.
Anything doubtful is dropped: the schedule then counts as ours, which can only make a verdict
more cautious."""

import re

from app.domain.models import PlanSchedule
from app.orchestrator.setup_check import clean

MIN_QUOTE = 10  # letters and digits: a sentence, not a number found anywhere
_TIMES = re.compile(r"\\(?:cdot|times)(?![a-zA-Z])|\u00d7")
_FONT = re.compile(r"\\(?:text(?:bf|it|rm|tt|sf|sc)?|math(?:bf|rm|it|tt)|emph)(?![a-zA-Z])")
MAX_QUOTE = 300  # what the plan keeps of a quote

_NUMBER = r"(?<![\w.,])\d[\d.,]*(?:\s?\^\s?\{?-?\d+\}?|e-?\d+)?"
_WORDS = (
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty"
    r"|eighty|ninety|hundred)\b"
)
_UNITS = r"(?:epoch|iteration|step|timestep|update)"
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
    r"|\blocal\b"
    r"|\b(?:every|each|at|after|last|first|next|from|step[ -]?size)(?: the| of)?[\s$(=:]*$"
)
_LENGTH_OF_ELSE = re.compile(
    r"\s*(?:per|every|each)\b"
    r"|(?:[ -](?!with|and|using|then|before|after|followed)\w+){0,3}"
    r"[ -](?:warm|pre-?\s?train|patience|decay|interval)"
)
# Wherever it stands near the number, also before the word "train".
_OTHER_PHASE = re.compile(
    r"warm|pre-?\s?train|fine-?\s?tun|attack|\bpgd\b|adversar|diffusion (?!model|training)|denois"
    r"|\bddim\b|langevin|episode|averag|accumulat|boosting|\bbaseline\b|teacher|\bet al\b"
)
_NEAR = 40  # characters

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
    r"|between|range|grid|accura|reach|\bcut\b"
)
_RATE_END = re.compile(r"(?:warm-?\s?up|final|end|min|minimum|max|maximum)(?: of)?(?: the)? ?$")
# A value among others, or another model's.
_SEARCHED = re.compile(
    r"search|\btried\b|\btry\b|\btuned?\b|\bgrid\b|\bsweep|\bswept\b|\bbaseline\b|\bet al\b|teacher"
    r"|\b(?:select|choos|chose)[^.;]{0,60}\b(?:from|among|out of)\b"
)
_NEXT = r"[\s$]*(?:,[\s$]*(?:(?:and|or)\b[\s$]*)?|(?:and|or)\b[\s$]*)\.?\d[\d.e-]*"
_AND_ANOTHER = re.compile(_NEXT)
_ONE_OF = re.compile(rf"(?:{_NEXT}){{2}}|[\s$]*,?[\s$]*or\b[\s$]*\.?\d")  # "0.1, 0.01 or 0.001"
_LISTED = re.compile(r",|.[\s$]*,")  # from the number's last character
_NOT_A_RATE = re.compile(rf"[\s$}}]*(?:{_UNITS}s?\b|%|\\%)")
# A Greek letter or a "step size" is a learning rate only next to an optimizer.
_SAYS_RATE = re.compile(r"learning[ -]rate|\blr\b")
_OPTIMIZER = re.compile(r"\bsgd\b|\badam|\brmsprop\b|\badagrad\b|optimi[sz]|gradient descent")
_OTHER_LETTER = re.compile(
    r"smoothing|mixup|significan|attack|adversar|\bddim\b|langevin|diffusion|focal|relu"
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
        training_length=length[:MAX_QUOTE].strip() if _gives_length(_plain(length)) else None,
        learning_rate=rate[:MAX_QUOTE].strip() if _gives_rate(_plain(rate)) else None,
    )


def _letters(text: str) -> str:
    return "".join(c for c in _plain(text) if c.isalnum())


def _plain(text: str) -> str:
    """The LaTeX of a number or of a font as a model writes it: "5 \\cdot 10^6" with a dot."""
    return _FONT.sub("", _TIMES.sub(" \u00b7 ", text)).casefold()


def _gives_length(line: str) -> bool:
    """A number of epochs or steps that is not said to be of something else. The words since the
    number before it count, some of them only since "train": "decays its rate and trains for"."""
    start = 0
    for found in _LENGTH.finditer(line):
        before, after = line[start : found.start()], line[found.end() : found.end() + _NEAR]
        trains = _TRAINS.search(before)
        if not (
            _OTHER_PHASE.search(before)
            or _NOT_LENGTH.search(before[trains.end() :] if trains else before)
            or _LENGTH_OF_ELSE.match(after)
            or _OTHER_PHASE.search(re.split(r"[\d,;.]| with | and ", after, maxsplit=1)[0])
        ):
            return True
        start = found.end()
    return False


def _gives_rate(line: str) -> bool:
    """A number right after the words "learning rate", or right before them, that is not one of
    the values of a search."""
    if not _SAYS_RATE.search(line) and (not _OPTIMIZER.search(line) or _OTHER_LETTER.search(line)):
        return False
    start = 0
    for found in _RATE_NUMBER.finditer(line):
        before = line[start : found.start()]
        one_of_a_set = "{" in before and _LISTED.match(line, found.end() - 1)
        other = one_of_a_set or _SEARCHED.search(before) or _NOT_A_RATE.match(line, found.end())
        names = list(_RATE.finditer(before))
        if names and not other and len(before) - names[-1].end() <= _NEAR:
            name = names[-1]
            several = _AND_ANOTHER if name[0].endswith("s") else _ONE_OF
            number = found[0].rstrip(".,")
            if several.match(line, found.start() + len(number)):
                start = found.end()  # "learning rates of 0.1 and 0.01"
                continue
            if not _NOT_RATE.search(before, name.end()) and not _RATE_END.search(
                before[: name.start()]
            ):
                return True
        if not other and _RATE_FIRST.match(line, found.end()):
            return True
        start = found.end()
    return False

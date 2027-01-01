"""Mistakes in the Coder's script that no run shows: it passes and measures something else
(A-74), states a number it never uses (A-76) or reads two splits as one (A-75); and gradients
written by hand (A-78). Pure functions for the CPU pool; the caller turns what they find into
hints."""

import ast
import re
import warnings
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import NamedTuple

from app.domain.discovery import dataset_folder

MAX_FOUND = 3
_OBJECT_NAMES = frozenset({"object", "O"})
_PANDAS_3_READY = ("is_string_dtype", "is_numeric_dtype")
# What reads every name of a module at once: `config = {k: v for k, v in globals().items()}`.
# The builtins count as names only: `model.eval()` and `args.dir` read none.
_EVERY_NAME = frozenset(
    {"globals", "locals", "vars", "dir", "exec", "eval", "getmembers", "__dict__"}
)
_BY_HAND = re.compile(r"_*(backward(_?(pass|prop\w*))?|back_?prop\w*)", re.IGNORECASE)
MAX_BY_HAND_BYTES = 500_000
_AUTOGRAD = frozenset({"torch", "jax", "tensorflow", "autograd"})
_EVERY_ATTRIBUTE = frozenset({"getmembers", "__dict__"})


def _path_texts(tree: ast.Module) -> list[str]:
    """The strings that may be part of a path: no docstring or other lone string, no key of a
    dict or of a subscript (`parts["train"]`, `metrics["mlp/train/acc"]`)."""
    skipped: set[int] = set()
    for node in ast.walk(tree):
        keys: list[ast.expr | None] = []
        if isinstance(node, ast.Expr):
            keys = [node.value]
        elif isinstance(node, ast.Dict):
            keys = list(node.keys)
        elif isinstance(node, ast.Subscript):
            keys = [node.slice]
        for key in keys:
            if isinstance(key, ast.Constant | ast.JoinedStr):
                skipped.update(id(part) for part in ast.walk(key))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skipped
    ]


def _names_folder(text: str, dataset_folder: str, split: str) -> bool:
    """`train`, `train/…`, `/train/…` (joined to a path) or `…/<dataset folder>/train/…`."""
    if text.strip("/").split("/")[0] == split:
        return True
    parts = text.split("/")
    return any(pair == (dataset_folder, split) for pair in pairwise(parts))


def splits_not_apart(
    files: dict[str, bytes], planned: Mapping[str, Sequence[str]]
) -> list[tuple[str, int, str]]:
    """For each dataset fetched in two splits of which the code names one nowhere (A-75), the
    first line that reads the data: file, line, dataset. A script that reads the dataset's whole
    folder trains on the test rows, and nothing fails. A tripwire on the text, not a proof."""
    scripts = [path for path in sorted(files) if path.endswith(".py")]
    trees = {path: parsed(files[path].decode("utf-8", "replace")) for path in scripts}
    texts = [text for tree in trees.values() if tree is not None for text in _path_texts(tree)]
    lines = [
        (path, number, line.split("#", 1)[0])
        for path, tree in trees.items()
        if tree is not None
        for number, line in enumerate(files[path].decode("utf-8", "replace").splitlines(), 1)
    ]
    found = []
    for dataset, splits in planned.items():
        folder = dataset_folder(dataset)
        if len(splits) < 2 or all(any(_names_folder(t, folder, s) for t in texts) for s in splits):
            continue
        reads = (hit for hit in lines if folder in hit[2] or "P2P_DATA_DIR" in hit[2])
        if (first := next(reads, None)) is not None:
            found.append((first[0], first[1], dataset))
    return found


def parsed(code: str) -> ast.Module | None:
    try:
        with warnings.catch_warnings():  # invalid escapes: a warning per line, to stderr
            warnings.simplefilter("ignore")
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


MAX_NAME = 80
# A size of a validation set, not the set itself (`val_loader` may read the test split).
_SET = r"(?:val|valid|validation|held_?out|holdout|dev)"
_OF = r"(?:(?:set|data|rows|cases|samples|examples|images)_)?"  # never batch, classes, device
_HELD_OUT = re.compile(
    rf"(?:^|_){_SET}_{_OF}(?:n|num|size|frac|fraction|ratio|share|split|rows|cases|pct|percent)$"
    rf"|^(?:n|num|size|frac|fraction|ratio|rows)_{_OF}{_SET}$",
    re.IGNORECASE,
)


def held_out_line(code: str) -> int | None:
    """The first line that sets the size of a validation set to something else than 0."""
    tree = parsed(code)
    found = []
    for node in ast.walk(tree) if tree is not None else ():
        value = getattr(node, "value", None)
        if isinstance(value, ast.Constant) and not value.value:
            continue
        if isinstance(node, ast.keyword):
            names = [node.arg or ""]
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
        else:
            continue
        if any(len(name) <= MAX_NAME and _HELD_OUT.search(name) for name in names):
            found.append(node.lineno)
    return min(found, default=None)


def names_read(tree: ast.Module) -> frozenset[str] | None:
    """The names a file reads, as a variable, an attribute, an import under another name or a
    text (getattr); None when it can read them all at once."""
    read: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in _EVERY_NAME:
                return None
            read.add(node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr in _EVERY_ATTRIBUTE:
                return None
            read.add(node.attr)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            read.add(node.target.id)
        elif isinstance(node, ast.alias) and node.asname:
            read.add(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            read.add(node.value)
    return frozenset(read)


class Constants(NamedTuple):
    """The literals of a file the run can meet, and those only given to a name nobody reads."""

    used: list[object]
    idle: list[tuple[str, object]]


def constants(tree: ast.Module, read: frozenset[str]) -> Constants:
    """Comments are not in the tree and docstrings are skipped. A class body is its instances'
    fields, and a call has effects whatever its result is given to: both count as used."""
    found = Constants([], [])
    fields = {
        id(statement)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for statement in node.body
    }
    todo: list[tuple[ast.AST, str | None]] = [(tree, None)]
    while todo:
        node, idle = todo.pop()
        if isinstance(node, ast.Constant):
            if idle is None:
                found.used.append(node.value)
            else:
                found.idle.append((idle, node.value))
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # a docstring, or a value on a line of its own
        if isinstance(node, ast.Assign | ast.AnnAssign) and id(node) not in fields:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            calls = any(isinstance(n, ast.Call | ast.Await) for n in ast.walk(node))
            unread = not read & set(names)
            if names and len(names) == len(targets) and unread and not calls:
                idle = names[0]
        todo.extend((child, idle) for child in ast.iter_child_nodes(node))
    return found


def _is_dtype(node: ast.expr) -> bool:
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "str" and node.args:
        node = node.args[0]
    return isinstance(node, ast.Attribute) and node.attr == "dtype"


def _is_object(node: ast.expr) -> bool:
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return any(_is_object(item) for item in node.elts)
    if isinstance(node, ast.Constant):
        return node.value in _OBJECT_NAMES
    return isinstance(node, ast.Name) and node.id == "object"


def object_dtype_tests(files: dict[str, bytes]) -> list[str]:
    """Where a file that uses pandas looks for text columns with `dtype == object`, as
    "path:line": since pandas 3 their dtype is `str`, so the test finds none of them. A file that
    also calls one of pandas' own checks is left alone."""
    found: list[str] = []
    for path in sorted(files):
        code = files[path].decode("utf-8", "replace")
        if "pandas" not in code or any(name in code for name in _PANDAS_3_READY):
            continue
        tree = parsed(code)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            if any(map(_is_dtype, sides)) and any(map(_is_object, sides)):
                found.append(f"{path}:{node.lineno}")
    return sorted(set(found))[:MAX_FOUND]


def hand_written_gradients(files: dict[str, bytes]) -> str | None:
    """Where a workspace that imports no library with automatic gradients defines a backward pass
    of its own, as "path:line"; None too when a file does not parse (the smoke run says why)."""
    found: list[tuple[str, int]] = []
    if not any(b"back" in data.lower() for data in files.values()):  # only then is it parsed
        return None
    if sum(map(len, files.values())) > MAX_BY_HAND_BYTES:  # no single experiment is this long
        return None
    for path in sorted(p for p in files if p.endswith(".py")):
        tree = parsed(files[path].decode("utf-8", "replace"))
        if tree is None:
            return None
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported = {(node.module or "").split(".")[0]}
            else:
                imported = set()
            if imported & _AUTOGRAD:
                return None
            if isinstance(node, ast.FunctionDef) and _BY_HAND.fullmatch(node.name):
                found.append((path, node.lineno))
    return f"{min(found)[0]}:{min(found)[1]}" if found else None

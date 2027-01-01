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


_DEADLINE = "P2P_SEED_DEADLINE"
_SAME_TIME = frozenset({"float", "int", "str", "min", "max", "get", "getenv"})
_SHARES = (ast.Mult, ast.Div, ast.FloorDiv)
_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSION = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
MAX_FOLLOWED = 12  # assignments and calls the deadline is followed through


def _called(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def _own(scope: ast.AST) -> list[ast.AST]:
    """The nodes of a module or function without those of the functions and classes in it."""
    nodes, todo = [], list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        nodes.append(node)
        if not isinstance(node, (*_FUNCTION, ast.ClassDef, ast.Lambda)):
            todo.extend(ast.iter_child_nodes(node))
    return nodes


class _Deadline:
    """Which names of one file hold the seed's deadline itself, not a share of it."""

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.functions = {n.name: n for n in ast.walk(tree) if isinstance(n, _FUNCTION)}
        self.scopes: list[ast.AST] = [tree, *self.functions.values()]
        self.own = {id(scope): _own(scope) for scope in self.scopes}
        self.names: dict[int, set[str]] = {id(scope): set() for scope in self.scopes}
        self.givers: set[str] = set()  # functions that return it
        # functions that loop or call fit: one call of theirs is a training
        self.trains = {
            name
            for name, f in self.functions.items()
            if any(
                isinstance(n, ast.For | ast.While)
                or (isinstance(n, ast.Call) and _called(n) == "fit")
                for n in self.own[id(f)]
            )
        }
        self.reads = {  # functions that take it from the environment themselves
            name
            for name, f in self.functions.items()
            if any(isinstance(n, ast.Constant) and n.value == _DEADLINE for n in self.own[id(f)])
        }
        for _ in range(MAX_FOLLOWED):
            if not self._follow():
                break

    def holds(self, node: ast.expr | None, scope: ast.AST) -> bool:
        """Whether an expression is the deadline, or the time left to it."""
        if isinstance(node, ast.Name):
            return node.id in self.names[id(scope)] or node.id in self.names[id(self.tree)]
        if isinstance(node, ast.Constant):
            return node.value == _DEADLINE
        if isinstance(node, ast.BinOp):
            shares = isinstance(node.op, _SHARES)
            return not shares and (self.holds(node.left, scope) or self.holds(node.right, scope))
        if isinstance(node, ast.Call):
            name = _called(node)
            return name in self.givers or (
                name in _SAME_TIME and any(self.holds(a, scope) for a in node.args)
            )
        if isinstance(node, ast.Subscript):  # os.environ["..."]
            return isinstance(node.slice, ast.Constant) and node.slice.value == _DEADLINE
        if isinstance(node, ast.IfExp):
            return self.holds(node.body, scope) or self.holds(node.orelse, scope)
        return False

    def given(self, call: ast.Call, scope: ast.AST) -> list[tuple[int | str | None, ast.expr]]:
        """The arguments of a call that hold it, by position or keyword."""
        args: list[tuple[int | str | None, ast.expr]] = list(enumerate(call.args))
        args += [(k.arg, k.value) for k in call.keywords]
        return [(place, value) for place, value in args if self.holds(value, scope)]

    def _follow(self) -> bool:
        """One more step through assignments, returns and calls; False when nothing is new."""
        before = sum(map(len, self.names.values())) + len(self.givers)
        for scope in self.scopes:
            names = self.names[id(scope)]
            for node in self.own[id(scope)]:
                if isinstance(node, ast.Assign | ast.AnnAssign) and self.holds(node.value, scope):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names.update(t.id for t in targets if isinstance(t, ast.Name))
                elif isinstance(node, ast.Return) and self.holds(node.value, scope):
                    self.givers.add(getattr(scope, "name", ""))
                elif isinstance(node, ast.Call) and _called(node) in self.functions:
                    callee = self.functions[_called(node)]
                    params = [a.arg for a in (*callee.args.posonlyargs, *callee.args.args)]
                    params = params[params[:1] == ["self"] :]
                    known = {*params, *(a.arg for a in callee.args.kwonlyargs)}
                    for place, _ in self.given(node, scope):
                        name = place
                        if isinstance(place, int):
                            name = params[place] if place < len(params) else None
                        if isinstance(name, str) and name in known:
                            self.names[id(callee)].add(name)
        return sum(map(len, self.names.values())) + len(self.givers) > before

    def trainings(self, node: ast.AST, scope: ast.AST) -> list[int]:
        """The lines of the trainings that run one after another under `node`, each with the
        whole deadline. Not those of a loop over epochs, which train the models in turns."""
        if isinstance(node, (*_FUNCTION, ast.ClassDef, ast.Lambda, ast.While)):
            return []
        if isinstance(node, ast.If | ast.IfExp):
            body = node.body if isinstance(node.body, list) else [node.body]
            other = node.orelse if isinstance(node.orelse, list) else [node.orelse]
            return max(self._all(body, scope), self._all(other, scope), key=len)
        if isinstance(node, ast.For):
            return [] if _in_turns(node.iter) else 2 * self._all(node.body, scope)
        if isinstance(node, _COMPREHENSION):
            value = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            return [] if _in_turns(node.generators[0].iter) else 2 * self._all(value, scope)
        found = self._all(list(ast.iter_child_nodes(node)), scope)
        if (
            isinstance(node, ast.Call)
            and _called(node) in self.trains
            and (_called(node) in self.reads or self.given(node, scope))
        ):
            found.append(node.lineno)
        return found

    def _all(self, nodes: Sequence[ast.AST], scope: ast.AST) -> list[int]:
        return [line for node in nodes for line in self.trainings(node, scope)][:MAX_FOLLOWED]


def _in_turns(over: ast.expr) -> bool:
    """`range(epochs)`, and not `range(len(models))`."""
    return (
        isinstance(over, ast.Call)
        and _called(over) == "range"
        and not any(isinstance(a, ast.Call) and _called(a) == "len" for a in over.args)
    )


def shared_deadline(files: dict[str, bytes]) -> str | None:
    """Where a script trains several models one after another and gives each the seed's whole
    deadline (A-88), as "path:line" of the first: that one can take all the time, and the last
    is measured untrained. A tripwire on the code, not a proof."""
    if sum(map(len, files.values())) > MAX_BY_HAND_BYTES:  # no single experiment is this long
        return None
    for path in sorted(p for p in files if p.endswith(".py")):
        if _DEADLINE.encode() not in files[path]:
            continue
        tree = parsed(files[path].decode("utf-8", "replace"))
        if tree is None:
            continue
        try:
            deadline = _Deadline(tree)
            for scope in deadline.scopes:
                lines = deadline._all(list(getattr(scope, "body", [])), scope)
                if len(lines) > 1:
                    return f"{path}:{min(lines)}"
        except RecursionError:
            continue
    return None

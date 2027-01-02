"""Mistakes in the Coder's script that no run shows: it passes and measures something else
(A-74), states a number it never uses (A-76) or reads two splits as one (A-75); and gradients
written by hand (A-78). Pure functions for the CPU pool; the caller turns what they find into
hints."""

import ast
import builtins
import re
import symtable
import warnings
from collections.abc import Mapping, Sequence
from itertools import islice, pairwise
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


_CLEANS_NAMES = re.compile(r"\.(?:strip|split|replace|rstrip|sub)\b")


def misspaced_column(
    files: dict[str, bytes], columns: Sequence[str]
) -> tuple[str, int, str] | None:
    """A string equal to a column's name but for its spaces: file, line, the real name (A-104). MC
    Dropout, 2027-01-02: a name ends with a space, which no one sees in a list. A script that has
    the real name too, or cleans the names it reads, is left alone."""
    odd = {" ".join(name.split()): name for name in columns if name != " ".join(name.split())}
    odd = {plain: name for plain, name in odd.items() if plain and plain not in columns}
    if not odd:
        return None
    for path in sorted(files):
        if not path.endswith(".py") or len(files[path]) > MAX_CHECKED_BYTES:
            continue
        code = files[path].decode("utf-8", "replace")
        if _CLEANS_NAMES.search(code):
            continue
        tree = parsed(code)
        if tree is None:
            continue
        lone = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}  # docstrings
        texts = [
            (node.lineno, node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in lone
        ]
        written = {text for _, text in texts}
        for line, text in sorted(texts):
            name = odd.get(" ".join(text.split()))
            if name is not None and text != name and name not in written:
                return path, line, name
    return None


_ALWAYS_THERE = frozenset(
    {*dir(builtins), "__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__",
     "__builtins__", "__annotations__", "__class__", "__cached__", "__path__", "__qualname__",
     "__module__"}
)  # fmt: skip
_CATCH_ALL = frozenset({"Exception", "BaseException"})
MAX_CHECKED_BYTES = 500_000
_MAY_ADD_NAMES = frozenset({"globals", "locals", "vars", "exec", "eval", "setattr", "NameError"})


class _NoAnnotations(ast.NodeTransformer):
    """Annotations may name what does not exist: they are not always evaluated."""

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.returns = None
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.returns = None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        node.annotation = ast.Constant(value=None)
        return self.generic_visit(node)


def _loads_of(tree: ast.Module, names: frozenset[str]) -> list[tuple[int, str]]:
    """Where these names are read, outside the functions that have one of their own and the `try`
    blocks that catch whatever happens in them."""
    found: list[tuple[int, str]] = []
    left: list[tuple[ast.AST, frozenset[str]]] = [(tree, names)]
    while left:
        node, wanted = left.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            wanted -= {
                n.arg if isinstance(n, ast.arg) else n.id
                for n in ast.walk(node)
                if isinstance(n, ast.arg) or (isinstance(n, ast.Name) and _stored(n))
            }
        if isinstance(node, ast.Try) and any(
            h.type is None or getattr(h.type, "id", "") in _CATCH_ALL for h in node.handlers
        ):
            left.extend((n, wanted) for n in (*node.handlers, *node.orelse, *node.finalbody))
            continue
        if isinstance(node, ast.Name) and not _stored(node) and node.id in wanted:
            found.append((node.lineno, node.id))
        if wanted:
            left.extend((child, wanted) for child in ast.iter_child_nodes(node))
    return found


def _stored(node: ast.Name) -> bool:
    return not isinstance(node.ctx, ast.Load)


def undefined_name(files: dict[str, bytes]) -> tuple[str, int, str] | None:
    """A name that a script reads and that nothing in it defines: file, line, name (A-104). Such
    a script ends with a NameError as soon as it gets there. Scopes as Python itself sees them."""
    sources = [p for p in sorted(files) if p.endswith(".py")]
    if sum(len(files[p]) for p in sources) > MAX_CHECKED_BYTES:
        return None
    trees = {p: tree for p in sources if (tree := parsed(files[p].decode("utf-8", "replace")))}
    from_outside = {  # `model.DEVICE = ...` in another file
        (path, n.attr)
        for path, tree in trees.items()
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
    }
    for path, tree in trees.items():
        loads = [n for n in ast.walk(tree) if isinstance(n, ast.Name | ast.alias)]
        if any(
            n.name == "*" if isinstance(n, ast.alias) else n.id in _MAY_ADD_NAMES for n in loads
        ):
            continue
        try:
            code = ast.unparse(_NoAnnotations().visit(tree))
            top = symtable.symtable(code, path, "exec")
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        scopes, read = [top], set[str]()
        defined = set(_ALWAYS_THERE) | {  # a walrus in a comprehension binds outside it
            n.target.id for n in ast.walk(tree) if isinstance(n, ast.NamedExpr)
        }
        defined |= {name for other, name in from_outside if other != path}
        while scopes:
            scope = scopes.pop()
            scopes.extend(scope.get_children())
            for symbol in scope.get_symbols():
                outside = scope is top or symbol.is_global()
                if outside and (
                    symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
                ):
                    defined.add(symbol.get_name())
                if outside and symbol.is_referenced():
                    read.add(symbol.get_name())
        missing = read - defined
        places = sorted(_loads_of(tree, frozenset(missing))) if missing else []
        if places:
            return path, places[0][0], places[0][1]
    return None


_CATCHES_NAMES = _CATCH_ALL | {"NameError", "UnboundLocalError"}


def _catches_names(node: ast.Try) -> bool:
    caught = [h.type for h in node.handlers]
    return None in caught or any(
        isinstance(n, ast.Name) and n.id in _CATCHES_NAMES
        for kind in caught
        if kind is not None
        for n in ast.walk(kind)
    )


def _bound_by(node: ast.AST) -> list[str]:
    """The names a node sets in the function it is in."""
    if isinstance(node, ast.Name):
        return [node.id] if isinstance(node.ctx, ast.Store) else []
    if isinstance(node, ast.alias):
        return [(node.asname or node.name).split(".")[0]]
    if isinstance(node, (*_FUNCTION, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
        return [node.name] if node.name else []
    return [node.rest] if isinstance(node, ast.MatchMapping) and node.rest else []


def _early_read(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, str] | None:
    """The first read of a local name on a line above every line that sets it. Not in a loop that
    sets it (an earlier turn may have), nor where the error is caught."""
    given = {a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg)}  # or not local
    sets: dict[str, int] = {}
    set_in: set[tuple[int, str]] = set()  # the loops that set a name
    reads: list[tuple[int, str, tuple[int, ...]]] = []
    left: list[tuple[ast.AST, tuple[int, ...], bool]] = [(n, (), False) for n in function.body]
    while left:
        node, loops, caught = left.pop()
        for name in _bound_by(node):
            line = getattr(node, "lineno", function.lineno)
            sets[name] = min(line, sets.get(name, line))
            set_in |= {(loop, name) for loop in loops}
        if isinstance(node, ast.Global | ast.Nonlocal):
            given |= set(node.names)
        elif isinstance(node, _COMPREHENSION):  # names of its own, but for a walrus
            given |= {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}
        elif isinstance(node, ast.NamedExpr):  # set in the middle of an expression
            given.add(node.target.id)
            left.append((node.value, loops, caught))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and not caught:
            reads.append((node.lineno, node.id, loops))
        elif isinstance(node, ast.Try):
            body = caught or _catches_names(node)
            left.extend((n, loops, body) for n in node.body)
            after = (*node.handlers, *node.orelse, *node.finalbody)
            left.extend((n, loops, caught) for n in after)
        elif not isinstance(node, (*_FUNCTION, ast.ClassDef, ast.Lambda)):
            if isinstance(node, ast.For | ast.AsyncFor | ast.While):
                loops = (*loops, id(node))
            left.extend((n, loops, caught) for n in ast.iter_child_nodes(node))
    early = [
        (line, name)
        for line, name, loops in reads
        if name in sets
        and line < sets[name]
        and name not in given
        and not any((loop, name) in set_in for loop in loops)
    ]
    return min(early, default=None)


def read_before_set(files: dict[str, bytes]) -> tuple[str, int, str] | None:
    """A local name that a function reads before it sets it: file, line, name (A-108). The
    script ends with an UnboundLocalError as soon as it gets there."""
    sources = [p for p in sorted(files) if p.endswith(".py")]
    if sum(len(files[p]) for p in sources) > MAX_CHECKED_BYTES:
        return None
    for path in sources:
        tree = parsed(files[path].decode("utf-8", "replace"))
        if tree is None:
            continue
        functions = [
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        found = min((e for f in functions if (e := _early_read(f)) is not None), default=None)
        if found is not None:
            return path, *found
    return None


def syntax_mistake(files: dict[str, bytes]) -> tuple[str, int, str] | None:
    """A file Python cannot read: file, line, Python's own message (A-108)."""
    for path in sorted(files):
        if not path.endswith(".py") or len(files[path]) > MAX_CHECKED_BYTES:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ast.parse(files[path])
        except SyntaxError as err:
            return path, err.lineno or 1, str(err.msg)[:200]
        except (ValueError, RecursionError, MemoryError):
            continue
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
_SAME_TIME = frozenset({"float", "int", "str", "get", "getenv"})
_SHORTER = frozenset({"min", "max"})
_SHARES = (ast.Mult, ast.Div, ast.FloorDiv)
_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSION = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_EVALUATES = re.compile(r"_*(eval|evaluate|test|score|predict)(_|$)", re.IGNORECASE)
_TURNS = re.compile(r"(epoch|batch|loader|chunk|step|round)(?!.*size)", re.IGNORECASE)
MAX_FOLLOWED = 12  # assignments and calls the deadline is followed through
MAX_DEADLINE_BYTES = 32_000  # real scripts are 2 to 16 KB
MAX_FACTORS = 50
MARGIN = 0.8  # `0.9 * left` is the time left, less a margin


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


def _margin(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, float) and node.value >= MARGIN


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """By the name a call has: `f` for a function, `.f` for a method (`model.train()` is not the
    script's own `train`)."""
    methods = {id(f) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for f in c.body}
    return {
        ("." if id(n) in methods else "") + n.name: n
        for n in ast.walk(tree)
        if isinstance(n, _FUNCTION)
    }


def _key(call: ast.Call) -> str:
    return ("" if isinstance(call.func, ast.Name) else ".") + _called(call)


class _Deadline:
    """Which names of one file hold the seed's deadline itself, not a share of it."""

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.functions = _functions(tree)
        self.key = {id(tree): "", **{id(f): key for key, f in self.functions.items()}}
        self.scopes: list[ast.AST] = [tree, *self.functions.values()]
        self.own = {id(scope): _own(scope) for scope in self.scopes}
        self.positional: dict[int, list[str]] = {id(tree): []}
        self.params: dict[int, set[str]] = {id(tree): set()}
        for f in self.functions.values():
            names = [a.arg for a in (*f.args.posonlyargs, *f.args.args)]
            self.positional[id(f)] = names[names[:1] == ["self"] :]
            self.params[id(f)] = {*names, *(a.arg for a in f.args.kwonlyargs)}
        self.apart: dict[int, set[str]] = {id(scope): set() for scope in self.scopes}
        self.sharing: set[str] = set()  # functions that share the time out themselves
        self._follow_all()
        if self._find_shares():  # a name given a share somewhere no longer counts
            self._follow_all()
        self._find_trainings()

    def _follow_all(self) -> None:
        self.names: dict[int, set[str]] = {id(scope): set() for scope in self.scopes}
        self.givers: set[str] = set()  # functions that return it
        for _ in range(MAX_FOLLOWED):
            if not self._follow():
                break

    def _find_shares(self) -> bool:
        """Where the deadline is divided: `time.time() + (deadline - time.time()) / left`, or a
        time left divided by a parameter. Not a time left divided by the time of one round."""
        for scope in self.scopes:
            for node in self.own[id(scope)]:
                if (
                    isinstance(node, ast.Assign | ast.AnnAssign)
                    and node.value is not None
                    and any(self._new_end(n, scope) for n in ast.walk(node.value))
                ):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    self.apart[id(scope)].update(t.id for t in targets if isinstance(t, ast.Name))
                if self._new_end(node, scope) or self._share(node, scope, by_parameter=True):
                    self.sharing.add(self.key[id(scope)])
        return bool(self.sharing)

    def _share(self, node: ast.AST, scope: ast.AST, *, by_parameter: bool = False) -> bool:
        """`left / models`, `left * work / work_left` or `0.5 * left`, and not `0.9 * left`."""
        wholes: list[ast.expr] = []
        parts: list[ast.expr] = []
        while isinstance(node, ast.BinOp) and isinstance(node.op, _SHARES):
            (wholes if isinstance(node.op, ast.Mult) else parts).append(node.right)
            node = node.left
            if len(wholes) + len(parts) > MAX_FACTORS:
                return False
        if not (wholes or parts) or not isinstance(node, ast.expr):
            return False
        wholes.append(node)
        held = next((i for i, whole in enumerate(wholes) if self.holds(whole, scope)), None)
        if held is None:
            return False
        others = [p for p in (*parts, *wholes[:held], *wholes[held + 1 :]) if not _margin(p)]
        if not by_parameter:
            return bool(others)
        params = self.params[id(scope)]
        return any(
            isinstance(n, ast.Name) and n.id in params and not _TURNS.search(n.id)
            for other in others
            for n in islice(ast.walk(other), MAX_FACTORS)
        )

    def _new_end(self, node: ast.AST, scope: ast.AST) -> bool:
        """A point in time made from a share of the time left."""
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and (self._share(node.left, scope) or self._share(node.right, scope))
        )

    def _find_trainings(self) -> None:
        """`trains`: functions whose call is a training, as they loop or call `fit`, or call one
        that does. `reads`: those that find the deadline by themselves."""
        everywhere = self.names[id(self.tree)]
        calls: dict[str, set[str]] = {}
        self.trains: set[str] = set()
        self.reads: set[str] = set()
        for name, f in self.functions.items():
            own = self.own[id(f)]
            calls[name] = {_key(n) for n in own if isinstance(n, ast.Call)}
            fits = bool(calls[name] & {"fit", ".fit", ".backward"})
            loops = any(isinstance(n, ast.For | ast.While) for n in own)
            if fits or (loops and not _EVALUATES.match(f.name)):
                self.trains.add(name)
            outer = everywhere - self.params[id(f)]
            if any(
                (isinstance(n, ast.Constant) and n.value == _DEADLINE)
                or (isinstance(n, ast.Name) and n.id in outer)
                for n in own
            ):
                self.reads.add(name)
        self.trains -= self.sharing
        for _ in range(MAX_FOLLOWED):
            size = len(self.trains) + len(self.reads)
            self.reads |= {n for n, c in calls.items() if c & self.reads}
            self.trains |= {n for n, c in calls.items() if c & self.trains} - self.sharing
            if len(self.trains) + len(self.reads) == size:
                break

    def holds(self, node: ast.expr | None, scope: ast.AST) -> bool:
        """Whether an expression is the deadline, or the time left to it."""
        if isinstance(node, ast.Name):
            return node.id in self.names[id(scope)] or node.id in self.names[id(self.tree)]
        if isinstance(node, ast.Constant):
            return node.value == _DEADLINE
        if isinstance(node, ast.BinOp):
            left, right = node.left, node.right
            if isinstance(node.op, _SHARES):  # with a margin it is still all the time left
                return isinstance(node.op, ast.Mult) and (
                    (_margin(left) and self.holds(right, scope))
                    or (_margin(right) and self.holds(left, scope))
                )
            return self.holds(left, scope) or self.holds(right, scope)
        if isinstance(node, ast.Call):
            name = _called(node)
            if name in _SHORTER:  # min(deadline, an end of its own)
                return bool(node.args) and all(self.holds(a, scope) for a in node.args)
            return _key(node) in self.givers or (
                name in _SAME_TIME and any(self.holds(a, scope) for a in node.args)
            )
        if isinstance(node, ast.Subscript):  # os.environ["..."]
            return isinstance(node.slice, ast.Constant) and node.slice.value == _DEADLINE
        if isinstance(node, ast.IfExp):
            return self.holds(node.body, scope) or self.holds(node.orelse, scope)
        return False

    def given(self, call: ast.Call, scope: ast.AST) -> list[int | str | None]:
        """The places of a call's arguments that hold it: a position or a keyword."""
        places: list[int | str | None] = [
            i for i, value in enumerate(call.args) if self.holds(value, scope)
        ]
        return places + [k.arg for k in call.keywords if self.holds(k.value, scope)]

    def _follow(self) -> bool:
        """One more step through assignments, returns and calls; False when nothing is new."""
        before = sum(map(len, self.names.values())) + len(self.givers)
        for scope in self.scopes:
            names, apart = self.names[id(scope)], self.apart[id(scope)]
            for node in self.own[id(scope)]:
                if isinstance(node, ast.Assign | ast.AnnAssign) and self.holds(node.value, scope):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names.update(t.id for t in targets if isinstance(t, ast.Name))
                    names -= apart
                elif isinstance(node, ast.Return) and self.holds(node.value, scope):
                    if self.key[id(scope)] not in self.sharing:
                        self.givers.add(self.key[id(scope)])
                elif isinstance(node, ast.Call) and _key(node) in self.functions:
                    self._pass_on(node, scope)
        return sum(map(len, self.names.values())) + len(self.givers) > before

    def _pass_on(self, call: ast.Call, scope: ast.AST) -> None:
        places = self.given(call, scope)
        if not places:
            return
        callee = id(self.functions[_key(call)])
        positional, known = self.positional[callee], self.params[callee] - self.apart[callee]
        for place in places:
            name = place
            if isinstance(place, int):
                name = positional[place] if place < len(positional) else None
            if isinstance(name, str) and name in known:
                self.names[callee].add(name)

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
            and _key(node) in self.trains
            and (_key(node) in self.reads or self.given(node, scope))
        ):
            found.append(node.lineno)
        return found

    def _all(self, nodes: Sequence[ast.AST], scope: ast.AST) -> list[int]:
        return [line for node in nodes for line in self.trainings(node, scope)][:MAX_FOLLOWED]


def _in_turns(over: ast.expr) -> bool:
    """`range(epochs)`, `tqdm(range(epochs))` or `loader`, and not `range(len(models))`."""
    if isinstance(over, ast.Name | ast.Attribute):
        return bool(_TURNS.search(over.id if isinstance(over, ast.Name) else over.attr))
    if not isinstance(over, ast.Call):
        return False
    if _called(over) in ("range", "trange"):
        return not any(isinstance(a, ast.Call) and _called(a) == "len" for a in over.args)
    if _called(over) == "zip":
        return bool(over.args) and all(map(_in_turns, over.args))
    return bool(over.args) and _in_turns(over.args[0])


def shared_deadline(files: dict[str, bytes]) -> str | None:
    """Where a script trains several models one after another and gives each the seed's whole
    deadline (A-88), as "path:line" of the first: that one can take all the time, and the last
    is measured untrained. A tripwire on the code, not a proof."""
    if sum(map(len, files.values())) > MAX_DEADLINE_BYTES:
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


_SOFTENS = frozenset({"softmax", "log_softmax"})
# What returns the numbers it is given: a method of the values, or a function of them.
_KEEPS = frozenset(
    {"numpy", "detach", "cpu", "cuda", "to", "float", "double", "half", "clone", "copy", "astype"}
    | {"type", "contiguous", "view", "reshape", "squeeze", "unsqueeze", "requires_grad_"}
    | {"clamp", "clip"}
)
_WRAPS = frozenset(
    {"from_numpy", "tensor", "as_tensor", "asarray", "array", "FloatTensor", "cat", "concat"}
    | {"concatenate", "stack", "vstack", "clamp", "clip"}
)
_Scope = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef


def _softened(call: ast.Call, names: frozenset[str]) -> ast.expr | None:
    """What a call to one of these softmax functions softens: `softmax(x)`, `x.softmax(-1)` or
    `Softmax(dim=1)(x)`."""
    if isinstance(call.func, ast.Call):
        return call.args[0] if _called(call.func) == "Softmax" and call.args else None
    if _called(call) not in names:
        return None
    to = call.func.value if isinstance(call.func, ast.Attribute) else None
    if isinstance(to, ast.Name) and to.id == "self":  # whatever the class calls by that name
        return None
    first = call.args[0] if call.args else None
    if first is None or isinstance(first, ast.Constant | ast.UnaryOp):  # a dimension
        named = [k.value for k in call.keywords if k.arg in ("input", "x", "logits", "a")]
        return named[0] if named else to
    return first


class _Probabilities:
    """Which names of one file always hold the output of a softmax. A name set in a way this
    does not follow (a loop, an unpacking, `+=`, `p[:] =`, `p.log_()`, two different values)
    does not count, nor does what a method takes or returns: its object is not known."""

    def __init__(self, tree: ast.Module) -> None:
        self.scopes: list[_Scope] = [tree, *(n for n in ast.walk(tree) if isinstance(n, _FUNCTION))]
        self._nodes = {id(scope): _own(scope) for scope in self.scopes}
        self._outer: dict[int, _Scope] = {}
        self._stores: dict[tuple[int, str], int] = {}
        self._values: dict[tuple[int, str], list[ast.expr]] = {}
        self._added: dict[tuple[int, str], list[ast.expr]] = {}
        self._calls: dict[str, list[tuple[ast.Call, _Scope]]] = {}
        self._unclear: set[str] = set()  # in any scope: changed in place, or from elsewhere
        self._handed: set[str] = set()  # read and not called: `map(f, rows)`
        self._known: dict[tuple[int, str], bool] = {}
        self._returns: dict[str, bool] = {}
        for scope in self.scopes:
            for node in self._nodes[id(scope)]:
                self._read(node, scope)
        self._functions = _functions(tree)
        defined = [f.name for f in self.scopes if isinstance(f, _FUNCTION)]
        twice = {name for name in defined if defined.count(name) > 1} if len(defined) < 500 else ()
        self._functions = {
            k: f
            for k, f in self._functions.items()
            if f.name not in twice and not k.startswith(".")
        }
        called = {id(c.func) for calls in self._calls.values() for c, _ in calls}
        for scope in self.scopes:
            for node in self._nodes[id(scope)]:
                if isinstance(node, ast.Name) and id(node) not in called:
                    self._handed.add(node.id)
        self._keys = {id(f): key for key, f in self._functions.items()}

    def _read(self, node: ast.AST, scope: _Scope) -> None:
        if isinstance(node, _FUNCTION):
            self._outer[id(node)] = scope
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                self._outer[id(method)] = scope
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            key = (id(scope), node.id)
            self._stores[key] = self._stores.get(key, 0) + 1
        elif isinstance(node, ast.Global | ast.Nonlocal):
            self._unclear.update(node.names)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            if isinstance(node.value, ast.Name):
                self._unclear.add(node.value.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self._values.setdefault((id(scope), target.id), []).append(node.value)
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr):
            if isinstance(node.target, ast.Name) and node.value is not None:
                self._values.setdefault((id(scope), node.target.id), []).append(node.value)
        elif isinstance(node, ast.Call):
            self._calls.setdefault(_key(node), []).append((node, scope))
            self._changed(node)
            to = node.func.value if isinstance(node.func, ast.Attribute) else None
            if _called(node) == "append" and isinstance(to, ast.Name) and len(node.args) == 1:
                self._added.setdefault((id(scope), to.id), []).append(node.args[0])

    def _changed(self, call: ast.Call) -> None:
        """`p.log_()` and `rows.extend(other)` change what the name holds."""
        name, to = _called(call), getattr(call.func, "value", None)
        in_place = name.endswith("_") and not name.startswith("_") and name not in _KEEPS
        if isinstance(to, ast.Name) and (in_place or name in ("extend", "insert")):
            self._unclear.add(to.id)

    def second(self) -> int | None:
        """The line of the first softmax of probabilities."""
        lines = []
        for scope in self.scopes:
            for node in self._nodes[id(scope)]:
                if isinstance(node, ast.Call):
                    given = _softened(node, _SOFTENS)
                    while isinstance(given, ast.BinOp) and isinstance(given.op, ast.Div):
                        given = given.left  # by a temperature
                    if given is not None and self._holds(given, scope):
                        lines.append(node.lineno)
        return min(lines) if lines else None

    def _holds(self, node: ast.expr, scope: _Scope) -> bool:
        if isinstance(node, ast.Name):
            return self._name(node.id, scope)
        if isinstance(node, ast.Subscript):
            return self._holds(node.value, scope)
        if isinstance(node, ast.List | ast.Tuple):
            return bool(node.elts) and all(self._holds(e, scope) for e in node.elts)
        if isinstance(node, ast.ListComp):
            return self._holds(node.elt, scope)
        if not isinstance(node, ast.Call):
            return False
        if _softened(node, frozenset({"softmax"})) is not None:
            return True
        name = _called(node)
        if name in _WRAPS and node.args and self._holds(node.args[0], scope):
            return True
        if name in _KEEPS and isinstance(node.func, ast.Attribute):
            return self._holds(node.func.value, scope)
        return self._returned(_key(node))

    def _returned(self, key: str) -> bool:
        """Every `return` of the script's own function gives probabilities."""
        if key not in self._functions:
            return False
        if key not in self._returns:
            self._returns[key] = False  # while it is read: a function that calls itself
            scope = self._functions[key]
            values = [n.value for n in self._nodes[id(scope)] if isinstance(n, ast.Return)]
            self._returns[key] = bool(values) and all(
                value is not None and self._holds(value, scope) for value in values
            )
        return self._returns[key]

    def _name(self, name: str, scope: _Scope) -> bool:
        key = (id(scope), name)
        if key not in self._known:
            self._known[key] = False  # while it is read: a name set from itself
            self._known[key] = self._set(name, scope)
        return self._known[key]

    def _set(self, name: str, scope: _Scope) -> bool:
        key = (id(scope), name)
        values, stores = self._values.get(key, []), self._stores.get(key, 0)
        parameters = _parameters(scope)
        if name in self._unclear or name in _gathered(scope):
            return False
        if name in parameters:
            return not stores and self._given(name, parameters, scope)
        if not stores:
            outer = self._outer.get(id(scope))
            return outer is not None and self._name(name, outer)
        if stores != len(values):
            return False
        added = self._added.get(key, [])
        if added:  # `soft = []`, then `soft.append(...)`
            empty = all(isinstance(v, ast.List) and not v.elts for v in values)
            return empty and all(self._holds(v, scope) for v in added)
        return all(self._holds(v, scope) for v in values)

    def _given(self, name: str, parameters: list[str], scope: _Scope) -> bool:
        """Every call of the function passes probabilities for this parameter."""
        function = self._keys.get(id(scope))
        if function is None or function in self._handed:
            return False
        calls = self._calls.get(function, [])
        place = parameters.index(name)
        return bool(calls) and all(
            (value := _argument(call, place, name)) is not None and self._holds(value, where)
            for call, where in calls
        )


def _parameters(scope: _Scope) -> list[str]:
    if isinstance(scope, ast.Module):
        return []
    a = scope.args
    return [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]


def _gathered(scope: _Scope) -> list[str]:
    """`*args` and `**kwargs`."""
    if isinstance(scope, ast.Module):
        return []
    return [p.arg for p in (scope.args.vararg, scope.args.kwarg) if p is not None]


def _argument(call: ast.Call, place: int, name: str) -> ast.expr | None:
    if any(isinstance(a, ast.Starred) for a in call.args):
        return None
    if 0 <= place < len(call.args):
        return call.args[place]
    return next((k.value for k in call.keywords if k.arg == name), None)


def softmax_twice(files: dict[str, bytes]) -> str | None:
    """Where a script passes the output of a softmax to a softmax again (A-91), as "path:line"
    of the second: the probabilities come out almost uniform. Followed through names, calls and
    returns of one file; what is not clear is left alone. A tripwire, not a proof."""
    if sum(map(len, files.values())) > MAX_DEADLINE_BYTES:
        return None
    for path in sorted(p for p in files if p.endswith(".py")):
        if files[path].lower().count(b"softmax") < 2:
            continue
        tree = parsed(files[path].decode("utf-8", "replace"))
        if tree is None:
            continue
        try:
            line = _Probabilities(tree).second()
        except RecursionError:
            continue
        if line is not None:
            return f"{path}:{line}"
    return None

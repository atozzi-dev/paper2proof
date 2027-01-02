"""Finds a metric computed on a column (n, 1) and a flat array (n,): numpy and torch subtract
every pair of values, so the script runs and its error is wrong (MC Dropout, 2027-01-02: an RMSE
of 23.0 where the paper has 5.23, A-98). A reading of the source with a few known shapes, never a
run of it: what it does not know it leaves alone. Pure (CPU pool)."""

import ast
import contextlib
from collections.abc import Sequence

from app.orchestrator.script_checks import parsed

COLUMN, FLAT = "column", "flat"
FRAME = "frame"  # df[["y"]]: a column once it is an array
PAIRS = "pairs"  # a column minus a flat array: every pair
Kind = str | tuple[str | None, ...] | None  # a tuple in a tuple is not followed
Env = dict[str, Kind]

MAX_STEPS = 50_000
MAX_TOGETHER = 16  # values returned or assigned together
MAX_CALLS = 12  # functions inside functions
_MODULES = frozenset({"np", "numpy", "torch", "jnp"})
_KEEP = frozenset(
    [
        "asarray",
        "array",
        "tensor",
        "as_tensor",
        "from_numpy",
        "astype",
        "float",
        "double",
        "long",
        "int",
        "cpu",
        "numpy",
        "detach",
        "to",
        "clone",
        "copy",
        "abs",
        "absolute",
        "square",
        "sqrt",
        "exp",
        "log",
        "pow",
        "power",
        "round",
        "clip",
        "clamp",
        "to_numpy",
    ]
)
_WHOLE = frozenset({"mean", "sum", "median", "average", "nanmean"})
_AXIS = frozenset({"axis", "dim", "keepdims"})
_SIDE_BY_SIDE = frozenset({"concatenate", "cat", "hstack", "column_stack"})
_Function = ast.FunctionDef | ast.AsyncFunctionDef


class _TooLong(Exception):
    pass


def _number(node: ast.expr | None) -> int | None:
    match node:
        case ast.Constant(value=int() as value) if not isinstance(value, bool):
            return value
        case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=int() as value)):
            return -value
        case _:
            return None


def _axis(call: ast.Call, place: int) -> ast.expr | None:
    if len(call.args) > place:
        return call.args[place]
    return next((k.value for k in call.keywords if k.arg in ("axis", "dim")), None)


def _reshaped(shape: Sequence[ast.expr]) -> Kind:
    if len(shape) == 1 and isinstance(shape[0], ast.Tuple | ast.List):
        shape = shape[0].elts
    if len(shape) == 1:
        return FLAT if _number(shape[0]) == -1 else None
    return COLUMN if len(shape) == 2 and _number(shape[1]) == 1 else None


def _merged(one: Env, other: Env) -> Env:
    """After a branch: what both ways agree on, or the only way that says something."""
    same = {k: v if k not in other or other[k] == v else None for k, v in one.items()}
    return {**other, **same}


class _Reading:
    def __init__(self, tree: ast.Module, steps: int) -> None:
        self.functions: dict[str, _Function] = {}
        twice = set()
        for node in ast.walk(tree):
            if isinstance(node, _Function):
                if node.name in self.functions:
                    twice.add(node.name)
                self.functions[node.name] = node
        for name in twice:  # no telling which one is called
            del self.functions[name]
        self.found: tuple[int, int | None] | None = None
        self.calls: list[int] = []  # the lines of the calls being read
        self.read: dict[tuple[str, tuple[tuple[str, Kind], ...]], Kind] = {}
        self.steps = steps  # one allowance for all the files

    def block(self, body: Sequence[ast.stmt], env: Env, returns: list[Kind]) -> None:
        for stmt in body:
            self.step()
            self.statement(stmt, env, returns)

    def step(self, size: int = 1) -> None:
        self.steps += size
        if self.steps > MAX_STEPS:
            raise _TooLong

    def branch(self, body: Sequence[ast.stmt], env: Env, returns: list[Kind]) -> Env:
        self.step(len(env))  # copied here and compared after
        inner = dict(env)
        self.block(body, inner, returns)
        return inner

    def statement(self, stmt: ast.stmt, env: Env, returns: list[Kind]) -> None:
        match stmt:
            case ast.Assign(targets=targets, value=value):
                kind = self.kind(value, env)
                self.step(len(targets))
                for target in targets:
                    self.bind(target, kind, env)
            case ast.AnnAssign(target=target, value=ast.expr() as value):
                self.bind(target, self.kind(value, env), env)
            case ast.AugAssign(target=ast.Name(id=name) as target, op=op, value=value):
                left = self.kind(ast.Name(name, ast.Load()), env)
                env[name] = self.both(left, self.kind(value, env), isinstance(op, ast.Sub))
            case ast.Return(value=ast.expr() as value):
                returns.append(self.kind(value, env))
            case ast.Expr(value=value):
                self.kind(value, env)
            case ast.If(test=test, body=body, orelse=orelse):
                self.kind(test, env)
                one, other = self.branch(body, env, returns), self.branch(orelse, env, returns)
                self.update(env, _merged(one, other))
            case ast.For() | ast.AsyncFor() | ast.While():
                if not isinstance(stmt, ast.While):
                    self.kind(stmt.iter, env)
                    self.bind(stmt.target, None, env)
                self.update(env, _merged(self.branch(stmt.body, env, returns), env))
                self.block(stmt.orelse, env, returns)
            case ast.With(body=body) | ast.AsyncWith(body=body):
                self.block(body, env, returns)
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=final):
                done = self.branch([*body, *orelse], env, returns)
                for handler in handlers:
                    self.step(len(done))
                    done = _merged(done, self.branch(handler.body, env, returns))
                self.update(env, done)
                self.block(final, env, returns)
            case _:
                pass

    @staticmethod
    def update(env: Env, new: Env) -> None:
        env.clear()
        env.update(new)

    def bind(self, target: ast.expr, kind: Kind, env: Env) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = kind
        elif isinstance(target, ast.Tuple | ast.List):
            same = isinstance(kind, tuple) and len(kind) == len(target.elts)
            for place, part in enumerate(target.elts):
                self.bind(part, kind[place] if same and isinstance(kind, tuple) else None, env)

    @staticmethod
    def both(left: Kind, right: Kind, pairwise: bool) -> Kind:
        kinds = [k for k in (left, right) if isinstance(k, str)]
        if PAIRS in kinds:
            return PAIRS
        if COLUMN in kinds and FLAT in kinds:
            return PAIRS if pairwise else None
        known = [k for k in kinds if k in (COLUMN, FLAT)]
        return known[0] if known else None  # the other is taken for a number

    def kind(self, node: ast.expr, env: Env) -> Kind:
        self.step()
        match node:
            case ast.Name(id=name):
                return env.get(name)
            case ast.Tuple(elts=elts):
                kinds = [self.kind(e, env) for e in elts]
                single = tuple(None if isinstance(k, tuple) else k for k in kinds)
                return single if len(single) <= MAX_TOGETHER else None
            case ast.BinOp(left=left, op=op, right=right):
                one, other = self.kind(left, env), self.kind(right, env)
                if isinstance(op, ast.MatMult):
                    return None
                return self.both(one, other, isinstance(op, ast.Sub))
            case ast.Compare(left=left, ops=[ast.Eq() | ast.NotEq()], comparators=[right]):
                return self.both(self.kind(left, env), self.kind(right, env), True)
            case ast.UnaryOp(operand=operand):
                return self.kind(operand, env)
            case ast.IfExp(test=test, body=body, orelse=orelse):
                self.kind(test, env)
                one, other = self.kind(body, env), self.kind(orelse, env)
                return one if one == other else None
            case ast.Attribute(value=value, attr=attr):
                base = self.kind(value, env)
                if attr == "values":
                    return COLUMN if base == FRAME else base
                return None
            case ast.Subscript(value=value, slice=index):
                return self.part(self.kind(value, env), index)
            case ast.Call():
                return self.call(node, env)
            case ast.Lambda() | ast.Constant():
                return None
            case _:  # comprehensions and the rest: nothing is known about them
                return None

    @staticmethod
    def part(base: Kind, index: ast.expr) -> Kind:
        match index:
            case ast.List(elts=[ast.Constant(value=str()) | ast.Name()]) if base is None:
                return FRAME
            case ast.Tuple(elts=[ast.Slice(lower=None, upper=None, step=None), which]):
                if isinstance(which, ast.Constant) and which.value is None:
                    return COLUMN if base == FLAT else None
                return FLAT if base in (None, COLUMN) and _number(which) is not None else None
            case ast.Slice() | ast.Compare():
                return base if base in (COLUMN, FLAT, PAIRS) else None
            case ast.Name(id=name) if len(name) > 1:  # rows by their numbers; y[i] is one value
                return base if base in (COLUMN, FLAT) else None
            case _:
                return None

    def call(self, node: ast.Call, env: Env) -> Kind:
        args = [self.kind(a, env) for a in node.args if not isinstance(a, ast.Starred)]
        named = {k.arg: self.kind(k.value, env) for k in node.keywords}
        match node.func:
            case ast.Name(id=name) if name in self.functions:
                starred = any(isinstance(a, ast.Starred) for a in node.args) or None in named
                return self.enter(name, [] if starred else args, {} if starred else named, node)
            case ast.Name(id="float" | "abs"):
                return args[0] if args else None
            case ast.Attribute(value=ast.Name(id=module), attr=attr) if module in _MODULES:
                if attr in ("subtract", "sub", "equal", "eq") and len(args) == 2:
                    return self.both(args[0], args[1], True)
                return self.method(node, attr, args[0] if args else None, 1, env)
            case ast.Attribute(value=value, attr=attr):
                base = self.kind(value, env)
                if attr in ("sub", "eq") and len(args) == 1:
                    return self.both(base, args[0], True)
                if attr == "mean" and self.side_by_side(value) and _number(_axis(node, 0)) == 1:
                    return FLAT
                return self.method(node, attr, base, 0, env)
            case _:
                return None

    def method(self, node: ast.Call, attr: str, base: Kind, first: int, env: Env) -> Kind:
        """`np.attr(base, ...)` (first 1) or `base.attr(...)` (first 0)."""
        rest = node.args[first:]
        if attr in _WHOLE:
            whole = not rest and not any(k.arg in _AXIS for k in node.keywords)
            if base == PAIRS and whole and self.found is None:
                self.found = node.lineno, self.calls[-1] if self.calls else None
            return None
        if attr == "to_numpy" and base == FRAME:
            return COLUMN
        if attr in _KEEP:
            return base if base != FRAME else None
        if attr in ("reshape", "view"):
            return _reshaped(rest)
        if attr in ("ravel", "flatten"):
            return FLAT if not rest and not node.keywords else None
        if attr == "squeeze":
            axis = _axis(node, first)
            return FLAT if axis is None or _number(axis) in (1, -1) else None
        if attr in ("unsqueeze", "expand_dims"):
            return COLUMN if base == FLAT and _number(_axis(node, first)) in (1, -1) else None
        return None

    @staticmethod
    def side_by_side(node: ast.expr) -> bool:
        """Columns joined into a table: its mean over axis 1 is flat."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            return False
        name = node.func.attr
        joined = name in ("hstack", "column_stack") or _number(_axis(node, 1)) == 1
        return name in _SIDE_BY_SIDE and joined

    def enter(
        self, name: str, args: Sequence[Kind], named: dict[str | None, Kind], node: ast.Call
    ) -> Kind:
        function = self.functions[name]
        names = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
        given: Env = dict(zip(names, args, strict=False))
        given |= {k: v for k, v in named.items() if k is not None}
        self.step(len(given) + len(names))
        key = name, tuple(sorted(given.items(), key=lambda item: item[0]))
        if key in self.read:
            return self.read[key]
        if len(self.calls) >= MAX_CALLS:
            return None
        self.read[key] = None  # while it is read: a function that calls itself
        self.calls.append(node.lineno)
        returns: list[Kind] = []
        self.block(function.body, given, returns)
        self.calls.pop()
        same = returns and all(r == returns[0] for r in returns)
        self.read[key] = returns[0] if same else None
        return self.read[key]


def metric_on_two_shapes(files: dict[str, bytes]) -> str | None:
    """Where (`path:line`) a whole mean or sum is taken over a column minus (or compared with) a
    flat array, with the line of the call when it is in a function."""
    steps = 0
    for path in sorted(files):
        if not path.endswith(".py"):
            continue
        tree = parsed(files[path].decode("utf-8", "replace"))
        if tree is None:
            continue
        reading = _Reading(tree, steps)
        with contextlib.suppress(_TooLong, RecursionError):  # what was found before still counts
            reading.block(tree.body, {}, [])
        steps = reading.steps
        if reading.found is not None:
            line, caller = reading.found
            return f"{path}:{line}" + (f" (called at line {caller})" if caller else "")
    return None

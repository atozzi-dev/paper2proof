"""The learning rates a script gives to its optimizers (A-95). Mixup, 2027-01-01: the script
trained with LR = 0.01 and declared the paper's 0.1, which was in the file as the scheduler's
gamma. Pure, for the CPU pool.

Names are followed through assignments, parameters, argparse defaults and dictionaries, over the
whole workspace and whatever their scope: that can only add values, so it can only miss a wrong
declaration, never invent one. Anything else (an expression, a rate set during the training)
gives up: None, and the text search decides as before."""

import ast
from collections import defaultdict
from collections.abc import Mapping, Sequence

from app.orchestrator.script_checks import parsed

MAX_PARSED_CHARS = 500_000
MAX_DEPTH = 8
MAX_STEPS = 5_000
MAX_HELD = 200_000  # what reading the scripts may keep and look at, in all
_RATE_KEYS = frozenset({"lr", "learning_rate", "learning_rate_init"})
_OPTIMIZERS = frozenset(
    {"SGD", "Adam", "AdamW", "Adamax", "NAdam", "RAdam", "Adagrad", "Adadelta", "RMSprop", "ASGD"}
    | {"Rprop", "LBFGS"}
)
# The rate at the optimizer is then only a factor or a starting point.
_MOVES_THE_RATE = frozenset({"LambdaLR", "MultiplicativeLR", "OneCycleLR", "CyclicLR"})


class _GiveUp(Exception):
    pass


def _name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


class _Code:
    """What every name of the workspace may hold."""

    def __init__(self, trees: Sequence[ast.Module]) -> None:
        self.held: dict[str, list[ast.expr | None]] = defaultdict(list)  # None: not followed
        self.calls: list[ast.Call] = []
        self.sites: list[ast.expr] = []
        self.own: set[str] = set()
        self.steps = self.looked = 0
        nodes = [node for tree in trees for node in ast.walk(tree)]
        kinds = ast.FunctionDef | ast.AsyncFunctionDef
        self.own = {n.name for n in nodes if isinstance(n, kinds | ast.ClassDef)}
        self.calls = [n for n in nodes if isinstance(n, ast.Call)]
        by_name: dict[str, list[ast.Call]] = defaultdict(list)
        for call in self.calls:
            by_name[_name(call.func)].append(call)
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, kinds) and item.name == "__init__":
                        self._parameters(item, by_name[node.name], method=True)
                continue
            if isinstance(node, kinds):
                if node.name != "__init__":
                    first = node.args.args[0].arg if node.args.args else ""
                    self._parameters(node, by_name[node.name], method=first in ("self", "cls"))
            elif isinstance(node, ast.Lambda):
                for arg in [*node.args.args, *node.args.kwonlyargs]:
                    self._hold(arg.arg, None)
            else:
                self._bind(node)
        for call in self.calls:
            self._call(call)

    def _look(self, count: int = 1) -> None:
        """Every loop over two lists of the script pays here: 4 KB could ask for 9 MB."""
        self.looked += count
        if self.looked > MAX_HELD:
            raise _GiveUp

    def _hold(self, name: str, value: ast.expr | None) -> None:
        self._look()
        self.held[name].append(value)

    def _put(self, target: ast.expr, value: ast.expr | None) -> None:
        self._look()
        if isinstance(target, ast.Name):
            self._hold(target.id, value)
        elif isinstance(target, ast.Attribute):
            self._hold(target.attr, value)
        elif isinstance(target, ast.Subscript):
            key = target.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                self._hold(key.value, value)
                if key.value in _RATE_KEYS:  # group["lr"] = ...: set during the training
                    self.sites.append(value if value is not None else target)
        elif isinstance(target, ast.Tuple | ast.List):
            same = isinstance(value, ast.Tuple | ast.List) and len(value.elts) == len(target.elts)
            values = value.elts if same and isinstance(value, ast.Tuple | ast.List) else None
            for index, part in enumerate(target.elts):
                self._put(part, values[index] if values is not None else None)
        elif isinstance(target, ast.Starred):
            self._put(target.value, None)

    def _bind(self, node: ast.AST) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self._put(target, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._put(node.target, node.value)
        elif isinstance(node, ast.AugAssign):
            self._put(node.target, None)
        elif isinstance(node, ast.NamedExpr):
            self._put(node.target, node.value)
        elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            several = node.iter.elts if isinstance(node.iter, ast.Tuple | ast.List) else [None]
            for value in several:
                self._put(node.target, value)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            self._put(node.optional_vars, None)
        elif isinstance(node, ast.Dict):
            group = any(isinstance(k, ast.Constant) and k.value == "params" for k in node.keys)
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    self._hold(key.value, value)
                    if group and key.value in _RATE_KEYS:
                        self.sites.append(value)

    def _parameters(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        calls: Sequence[ast.Call],
        *,
        method: bool,
    ) -> None:
        names = [arg.arg for arg in [*node.args.posonlyargs, *node.args.args]]
        for name, default in zip(reversed(names), reversed(node.args.defaults), strict=False):
            self._hold(name, default)
        for arg, value in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
            if value is not None:
                self._hold(arg.arg, value)
        everything = dict.fromkeys([*names, *(arg.arg for arg in node.args.kwonlyargs)])
        for name in names[1:] if method else names:
            if not calls:  # called in a way we do not see
                self._hold(name, None)
        for call in calls:
            self._look(1 + len(call.args) + len(call.keywords))
            starred = any(isinstance(a, ast.Starred) for a in call.args)
            if starred or any(k.arg is None for k in call.keywords):
                for name in everything:
                    self._hold(name, None)
                continue
            for name, given in zip(names[1:] if method else names, call.args, strict=False):
                self._hold(name, given)
            for keyword in call.keywords:
                if keyword.arg in everything:
                    self._hold(keyword.arg, keyword.value)

    def _call(self, call: ast.Call) -> None:
        name = _name(call.func)
        if name in _MOVES_THE_RATE:
            raise _GiveUp
        given = {k.arg: k.value for k in call.keywords if k.arg is not None}
        if name == "add_argument":
            flags = [a.value for a in call.args if isinstance(a, ast.Constant)]
            for flag in flags:
                if isinstance(flag, str) and flag.startswith("-"):
                    self._hold(flag.lstrip("-").replace("-", "_"), given.get("default"))
            return
        if name in self.own or name in ("dict", "Namespace", "SimpleNamespace", "replace"):
            for key, value in given.items():
                self._hold(key, value)
            return
        rates = [value for key, value in given.items() if key in _RATE_KEYS]
        if name in _OPTIMIZERS and not rates:
            if len(call.args) < 2:  # the library's default, or **options
                raise _GiveUp
            rates = [call.args[1]]
        self.sites += rates

    def values(self, node: ast.expr | None, depth: int = 0) -> set[float]:
        self.steps += 1
        if node is None or depth > MAX_DEPTH or self.steps > MAX_STEPS:
            raise _GiveUp
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise _GiveUp
            return {float(node.value)}  # type: ignore[arg-type]
        if isinstance(node, ast.IfExp):
            return self.values(node.body, depth + 1) | self.values(node.orelse, depth + 1)
        if isinstance(node, ast.Call) and _name(node.func) == "float" and len(node.args) == 1:
            return self.values(node.args[0], depth + 1)
        if isinstance(node, ast.Name):
            key = node.id
        elif isinstance(node, ast.Attribute):
            key = node.attr
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            key = node.slice.value
        else:
            raise _GiveUp
        held = self.held.get(key)
        if not held:
            raise _GiveUp
        found: set[float] = set()
        for value in held:
            if isinstance(value, ast.Name | ast.Attribute) and _last(value) == key:
                self._look()
                continue  # lr=lr, self.lr = lr, lr = args.lr: the same name, all of it here
            found |= self.values(value, depth + 1)
        if not found:
            raise _GiveUp
        return found


def _last(node: ast.Name | ast.Attribute) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr


def optimizer_rates(sources: Mapping[str, str]) -> list[float] | None:
    """Every learning rate the scripts may give to an optimizer or a model, sorted. None when
    there is none, or when one of them cannot be followed to a number."""
    if sum(map(len, sources.values())) > MAX_PARSED_CHARS:
        return None
    trees = [tree for tree in map(parsed, sources.values()) if tree is not None]
    try:
        code = _Code(trees)
        rates = [code.values(site) for site in code.sites]
    except (_GiveUp, RecursionError, OverflowError):
        return None
    return sorted(set().union(*rates)) if rates else None

"""What the installed library offers, after a smoke run's script failed on a call into it (A-73),
and a prediction that broadcasts against its target (A-74).

images/runner/smoke.py copies this file as `sitecustomize.py` to a folder that comes first on the
script's PYTHONPATH, so Python imports it before the script. It adds an exception hook: the
traceback is printed as always, then up to MAX_LINES lines that start with `p2p-help: `. And it
watches the subtractions of PyTorch tensors until the first whose shapes look like a loss that
broadcasts, noted once at the end in a `p2p-note: ` line; no value ever changes. Both
come from inside the untrusted script's process, so the control plane treats them as the rest of
its stderr. Smoke runs only: the experiment itself never has this hook. Standard library only.
"""

from __future__ import annotations

import sys

MAX_LINES = 5
MAX_CHARS = 780
MAX_TOTAL = 2000  # the Coder reads the last 4000 characters of stderr, the error included
TIME_LIMIT_S = 5
MAX_NAMES = 40
_BINDING = (  # what Python says when a call does not match a signature
    r"[\w.<>]+\(\) (?:got an unexpected keyword argument '(\w+)'|missing \d+ required |"
    r"takes (?:from )?\d+ |takes no arguments|got multiple values for argument )"
)


def _names(mapping, wanted):
    """Public names, those most like `wanted` first."""
    import difflib

    names = sorted({n for n in mapping if isinstance(n, str) and n.isidentifier() and n[0] != "_"})
    if not wanted:
        return names
    words = set(wanted.lower().split("_"))
    near = {n: difflib.SequenceMatcher(None, wanted, n).ratio() for n in names[:3000]}
    shared = {n: len(words & set(n.lower().split("_"))) for n in names}
    return sorted(names, key=lambda n: (-shared[n], -near.get(n, 0.0), n))


def _signature(name, function):
    import inspect

    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return name
    parameters = [
        p.replace(annotation=inspect.Parameter.empty)
        for i, p in enumerate(signature.parameters.values())
        if not (i == 0 and p.name in ("self", "cls"))
    ]
    return name + str(inspect.Signature(parameters))


def _ours(thing):
    """Whether the Coder wrote it (its files are all in the script's folder) or Python did."""
    import os

    name = getattr(thing, "__module__", None) or getattr(thing, "__name__", None)
    if name in (None, "builtins", "__main__"):
        return True
    where = getattr(sys.modules.get(name), "__file__", None)
    return bool(where) and os.path.realpath(where).startswith(os.path.realpath(".") + os.sep)


def _class_members(cls):
    """A class's members by name, without those of its bases from other packages (every torch
    network has torch.nn.Module's). Nothing is evaluated: a property stays a property."""
    package = cls.__module__.split(".")[0]
    members = {}
    for base in reversed(cls.__mro__):
        if base is cls or (
            base.__module__.split(".")[0] == package and base.__module__ != "builtins"
        ):
            members.update(vars(base))
    return members


def _offers(owner, wanted):
    """`owner has: a(x), b, c` for a module, or for the class of any other object."""
    import types

    if isinstance(owner, types.ModuleType):
        title, names, members = owner.__name__, dir(owner), vars(owner)
    else:
        cls = owner if isinstance(owner, type) else type(owner)
        members = names = _class_members(cls)
        title = f"{cls.__module__}.{cls.__qualname__}"
    ordered = _names(names, wanted)
    shown = [
        _signature(n, members[n]) if i < 3 and isinstance(members.get(n), types.FunctionType) else n
        for i, n in enumerate(ordered[:MAX_NAMES])
    ]
    more = f", ... ({len(ordered)} in all)" if len(ordered) > MAX_NAMES else ""
    return f"{title} has: {', '.join(shown)}{more}"


def _static(owner, name):
    """`owner.name` without running any code: a property or a `__getattr__` read a second time
    could exit, hang or repeat its work. LookupError when only that would tell."""
    import types

    if isinstance(owner, types.ModuleType):
        return vars(owner)[name]
    if not isinstance(owner, type):
        own = object.__getattribute__(owner, "__dict__") if hasattr(type(owner), "__dict__") else {}
        children = own.get("_modules")  # where a torch network keeps its layers
        for held in (own, children):
            if type(held) is dict and name in held:
                return held[name]
    for base in (owner if isinstance(owner, type) else type(owner)).__mro__:
        if name in vars(base):
            found = vars(base)[name]
            if isinstance(found, staticmethod | classmethod):
                return found.__func__
            if isinstance(found, types.FunctionType | type) or not hasattr(type(found), "__get__"):
                return found
            break
    raise LookupError(name)


def _called(trace):
    """(owner, function) of the call the script's innermost frame was making, read again from
    its names: `model.train(...)` gives the model and its train method."""
    import ast
    import itertools
    import linecache
    import os

    here, found = os.path.realpath(".") + os.sep, None
    while trace is not None:
        if os.path.realpath(trace.tb_frame.f_code.co_filename).startswith(here):
            found = trace
        trace = trace.tb_next
    if found is None:
        return None, None
    frame, code = found.tb_frame, found.tb_frame.f_code
    first, last, start, end = next(
        itertools.islice(code.co_positions(), found.tb_lasti // 2, None), (None,) * 4
    )
    if None in (first, last, start, end):
        return None, None
    lines = [linecache.getline(code.co_filename, n).encode() for n in range(first, last + 1)]
    lines[-1] = lines[-1][:end]
    lines[0] = lines[0][start:]
    call = ast.parse(b"(" + b"".join(lines) + b")", mode="eval").body
    if not isinstance(call, ast.Call):
        return None, None

    def value(node):
        if isinstance(node, ast.Attribute):
            return _static(value(node.value), node.attr)
        if isinstance(node, ast.Name):
            scopes = (frame.f_locals, frame.f_globals, frame.f_builtins)
            return next(scope[node.id] for scope in scopes if node.id in scope)
        raise LookupError("not a plain name")

    owner = value(call.func.value) if isinstance(call.func, ast.Attribute) else None
    return owner, value(call.func)


def _call_help(trace, unexpected):
    import inspect
    import types

    owner, function = _called(trace)
    if function is None or _ours(function):
        return []
    module = getattr(function, "__module__", None)
    lines = [f"{module}.{_signature(getattr(function, '__qualname__', '?'), function)}"]
    if owner is None or isinstance(owner, type):
        return lines
    is_module = isinstance(owner, types.ModuleType)
    members = vars(owner) if is_module else _class_members(type(owner))
    title = owner.__name__ if is_module else f"{type(owner).__module__}.{type(owner).__qualname__}"
    for name in _names(members, None):
        member = members[name]
        if not unexpected or not isinstance(member, types.FunctionType):
            continue
        if unexpected in inspect.signature(member).parameters:
            lines.append(f"in {title}, this takes `{unexpected}`: {_signature(name, member)}")
    if not is_module:
        others = _names(members, None)[:MAX_NAMES]
        lines = [*lines[: MAX_LINES - 1], f"{title} also has: {', '.join(others)}"]
    return lines


def help_lines(error, trace):
    import re
    import types

    if isinstance(error, ImportError):
        module = sys.modules.get(error.name or "")
        wanted = getattr(error, "name_from", None)
        return [_offers(module, wanted)] if module and wanted and not _ours(module) else []
    if isinstance(error, AttributeError):
        owner = getattr(error, "obj", None)
        if owner is None or not error.name:
            return []
        kind = owner if isinstance(owner, (types.ModuleType, type)) else type(owner)
        return [] if _ours(kind) else [_offers(owner, error.name)]
    if isinstance(error, TypeError) and (match := re.match(_BINDING, str(error))):
        return _call_help(trace, match.group(1))
    return []


def _hook(kind, error, trace):
    import contextlib
    import signal

    def stop(signum, frame):
        raise TimeoutError

    sys.__excepthook__(kind, error, trace)
    sys.stderr.flush()
    # A help only, whatever it meets: SystemExit too, or the failed run would exit with its code.
    with contextlib.suppress(BaseException):
        if hasattr(signal, "setitimer"):
            signal.signal(signal.SIGALRM, stop)
            signal.setitimer(signal.ITIMER_REAL, TIME_LIMIT_S)
        left = MAX_TOTAL
        for line in help_lines(error, trace)[:MAX_LINES]:
            text = "".join(c if c.isprintable() else " " for c in line)
            limit = min(MAX_CHARS, left)
            if limit < 80:
                break
            text = text if len(text) <= limit else text[: limit - 3] + "..."
            left -= len(text)
            print("p2p-help: " + text, file=sys.stderr)
    with contextlib.suppress(BaseException):
        if hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0)


def _misaligned(left, right):
    """The (target, output) shapes when one side comes from the model, the other is data, both
    have a row per example and only one a column per value: PyTorch repeats the single column."""
    if left.requires_grad == right.requires_grad:
        return None  # centring, or data against data
    output, target = (left, right) if left.requires_grad else (right, left)
    a, b = tuple(output.shape), tuple(target.shape)
    if a == b or not a or not b or a[0] != b[0] or a[0] < 2:
        return None
    if not all(type(size) is int for size in a + b):  # symbolic, in torch.export
        return None
    columns = sorted((a[1:], b[1:]), key=len)
    if columns == [(), (1,)]:  # (N,) against (N, 1): an N x N matrix
        return b, a
    if len(a) == len(b) == 2 and a[1] == 1:  # not (N, k) minus (N, 1): logits minus their largest
        return b, a
    return None


def _watch(torch):
    """PyTorch warns about this in F.mse_loss, never in a loss written by hand."""
    import atexit

    original = torch.Tensor.__sub__
    # Under torch.jit.trace reading a shape adds nodes to the graph, and the trace check fails.
    tracing = getattr(getattr(torch, "_C", None), "_get_tracing_state", lambda: None)
    found = []

    def note(target, output):
        if sys.stderr is None:  # print would write to stdout
            return
        print(  # PyTorch's own words: the control plane reads both the same way (A-50)
            f"p2p-note: Using a target size (torch.Size({list(target)})) that is different to "
            f"the input size (torch.Size({list(output)}))",
            file=sys.stderr,
        )

    def subtract(self, other):
        if found or not isinstance(other, torch.Tensor):
            return original(self, other)
        try:
            shapes = _misaligned(self, other) if tracing() is None else None
        except Exception:  # a note only, whatever the tensor is
            shapes = None
        if shapes is not None:
            found.append(shapes)
            if torch.Tensor.__sub__ is subtract:  # else the script's own patch is on top
                torch.Tensor.__sub__ = original
            atexit.register(note, *shapes)
        return original(self, other)

    torch.Tensor.__sub__ = subtract


class _TorchFinder:
    """Runs _watch right after the script (or a library) imports torch. Looking for torch
    without importing it, as `datasets` does, changes nothing."""

    def __init__(self):
        import threading

        self.inner = threading.local()

    def find_spec(self, name, path=None, target=None):
        if name != "torch" or getattr(self.inner, "busy", False):
            return None
        import contextlib
        import importlib.util

        self.inner.busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.inner.busy = False
        load = getattr(getattr(spec, "loader", None), "exec_module", None)
        if load is None:
            return spec

        def exec_module(module):
            load(module)
            with contextlib.suppress(Exception):
                _watch(module)

        spec.loader.exec_module = exec_module
        return spec


sys.excepthook = _hook
sys.meta_path.insert(0, _TorchFinder())

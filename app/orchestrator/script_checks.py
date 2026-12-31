"""Mistakes in the Coder's script that no run shows: it passes and measures something else
(A-74). Pure functions for the CPU pool; the caller turns what they find into hints."""

import ast
import warnings

MAX_FOUND = 3
_OBJECT_NAMES = frozenset({"object", "O"})
_PANDAS_3_READY = ("is_string_dtype", "is_numeric_dtype")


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
        try:
            with warnings.catch_warnings():  # invalid escapes: a warning per line, to stderr
                warnings.simplefilter("ignore")
                tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            if any(map(_is_dtype, sides)) and any(map(_is_object, sides)):
                found.append(f"{path}:{node.lineno}")
    return sorted(set(found))[:MAX_FOUND]

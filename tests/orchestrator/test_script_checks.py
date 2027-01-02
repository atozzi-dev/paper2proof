"""Checks on the Coder's script that need no run (A-74)."""

import json
import time
from pathlib import Path

import pytest

from app.orchestrator.script_checks import (
    hand_written_gradients,
    misspaced_column,
    object_dtype_tests,
    read_before_set,
    shared_deadline,
    syntax_mistake,
    undefined_name,
)

ROOT = Path(__file__).resolve().parents[2]


def _found(code: str) -> list[str]:
    return object_dtype_tests({"train.py": ("import pandas as pd\n" + code).encode()})


def test_text_columns_looked_up_as_object_are_found() -> None:
    """CatBoost (1706.09516, production, 2026-12-29): under pandas 3 no text column has dtype
    object, so every categorical feature was turned into 0 and the run passed."""
    assert _found("cats = [c for c in X if X[c].dtype == object]") == ["train.py:2"]
    assert _found("if df['a'].dtype == 'object': pass") == ["train.py:2"]
    assert _found("if df['a'].dtype != 'O': pass") == ["train.py:2"]
    assert _found("if df.a.dtype in (object, 'category'): pass") == ["train.py:2"]
    assert _found("if str(df.a.dtype) == 'object': pass") == ["train.py:2"]


def test_tests_that_work_under_pandas_3_are_not_found() -> None:
    assert _found("if X.a.dtype == 'category': pass") == []
    assert _found("num = pd.api.types.is_numeric_dtype(X.a)\nif X.a.dtype == object: pass") == []
    assert _found("if X.a.dtype == object or pd.api.types.is_string_dtype(X.a): pass") == []
    assert object_dtype_tests({"a.py": b"import numpy as np\nif x.dtype == object: pass"}) == []
    assert object_dtype_tests({"a.py": b"import pandas\nif (", "b.txt": b"dtype == object"}) == []


def test_the_runner_images_have_pandas_3() -> None:
    """What the hint and the reviewer are told; change both texts when this fails."""
    for image in ("runner", "runner-cpu"):
        lock = (ROOT / "images" / image / "requirements.lock").read_text(encoding="utf-8")
        assert "\npandas==3." in lock


# --- gradients written by hand (A-78) -----------------------------------------------------------


def test_gradients_written_by_hand_are_found() -> None:
    """NAU, production, 2026-12-31: `def backward(model, X, d_y_pred)` in numpy, 14 smoke runs."""
    code = b"import numpy as np\n\n\ndef backward(model, X, d):\n    return X.T @ d\n"
    assert hand_written_gradients({"train.py": code}) == "train.py:4"
    method = b"import numpy\nclass Net:\n    def back_prop(self): ...\n"
    assert hand_written_gradients({"net.py": method}) == "net.py:3"


def test_what_is_no_hand_written_gradient_is_left_alone() -> None:
    for code in (
        b"import torch\nclass Sign(torch.autograd.Function):\n    def backward(ctx, g): ...\n",
        b"import numpy as np\ndef gradient(w): return 2 * w\n",  # a classical optimizer's
        b"def backward_selection(features): ...\n",  # of features
        b"import numpy as np\n# def backward(x)\nloss.backward()\n",
        b"def backward(\n",
    ):
        assert hand_written_gradients({"train.py": code}) is None, code
    huge = {"train.py": b"def backward(x): ...\n" + b"#" * 500_000}
    assert hand_written_gradients(huge) is None  # too long to read within the CPU pool's time
    split = {"model.py": b"import torch\n", "train.py": b"def backward(x): ...\n"}
    assert hand_written_gradients(split) is None


# --- one deadline for several trainings (A-88) ------------------------------------------------

_TRAIN = """import os, time
def train(model, epochs, deadline=None):
    for epoch in range(epochs):
        if deadline is not None and time.time() > deadline:
            break
"""
_READ = """def main():
    deadline = None
    if "P2P_SEED_DEADLINE" in os.environ:
        deadline = float(os.environ["P2P_SEED_DEADLINE"])
"""


def _shared(*lines: str, before: str = "", read: str = _READ) -> str | None:
    body = "".join(f"    {line}\n" for line in lines)
    return shared_deadline({"train.py": f"{_TRAIN}{before}{read}{body}".encode()})


@pytest.mark.parametrize(
    "lines",
    [
        ["train(teacher, 9, deadline=deadline)", "train(student, 9, deadline=deadline)"],
        ["for name, model in models.items():", "    train(model, 9, deadline)"],
        ["for i in range(len(models)):", "    train(models[i], 9, deadline)"],
        ["done = [train(m, 9, deadline) for m in models]"],
        ["limit = deadline - 5", "train(teacher, 9, limit)", "train(student, 9, limit)"],
        ["if big:", "    train(a, 9, deadline)", "train(b, 9, deadline)"],
    ],
)
def test_trainings_in_a_row_with_one_deadline_are_found(lines: list[str]) -> None:
    """Distillation, 2027-01-01: the teacher and the student took the seed's whole time, and
    the baseline, never trained, made 9,000 errors out of 10,000."""
    found = _shared(*lines)
    assert found is not None and found.startswith("train.py:")


def test_the_other_ways_scripts_read_the_deadline_are_followed() -> None:
    two = ["train(a, 9, deadline)", "train(b, 9, deadline)"]
    helper = 'def limit():\n    v = os.environ.get("P2P_SEED_DEADLINE")\n'
    helper += "    return float(v) if v else None\n"
    assert _shared(*two, before=helper, read="def main():\n    deadline = limit()\n")
    text = 'def main():\n    d = os.environ.get("P2P_SEED_DEADLINE")\n'
    assert _shared(*two, read=text + "    deadline = float(d) if d else None\n")
    # passed on through a function, and read by the training function itself
    run = "def run(deadline):\n    for m in MODELS:\n        train(m, 9, deadline)\n"
    assert _shared("run(deadline)", before=run)
    own = 'def fit_one(m):\n    end = float(os.environ["P2P_SEED_DEADLINE"])\n'
    own += "    while time.time() < end:\n        m.step()\n"
    assert _shared("fit_one(a)", "fit_one(b)", before=own, read="def main():\n")


@pytest.mark.parametrize(
    "lines",
    [
        ["train(model, 9, deadline)"],
        ["first = time.time() + (deadline - time.time()) / 2", "train(a, 9, first)",
         "train(b, 9, deadline)"],
        ["for i, m in enumerate(models):",
         "    end = time.time() + (deadline - time.time()) / (len(models) - i)",
         "    train(m, 9, end)"],
        ["for i, m in enumerate(models):",
         "    train(m, 9, time.time() + 0.5 * (deadline - time.time()))"],
        ["for epoch in range(50):", "    train(a, 1, deadline)", "    train(b, 1, deadline)"],
        ["if big:", "    train(a, 9, deadline)", "else:", "    train(b, 9, deadline)"],
        ["a.fit(x)", "b.fit(x)"],
        ["check(deadline)", "check(deadline)", "train(a, 9, deadline)"],
    ],
    ids=["one", "last-takes-the-rest", "shares", "inline", "in-turns", "either", "none", "check"],
)  # fmt: skip
def test_a_deadline_that_is_shared_out_or_used_once_is_left_alone(lines: list[str]) -> None:
    assert _shared(*lines, before="def check(d):\n    return time.time() < d\n") is None


def test_scripts_without_the_deadline_or_that_do_not_parse_say_nothing() -> None:
    assert shared_deadline({"train.py": b"def f(:\n  P2P_SEED_DEADLINE"}) is None
    assert shared_deadline({"train.py": b"print(1)", "notes.md": b"P2P_SEED_DEADLINE"}) is None


def test_following_the_deadline_is_bounded() -> None:
    chain = "".join(f"    d{i + 1} = d{i}\n" for i in range(3000))
    calls = "".join(f"def f{i}(d):\n    for x in y:\n        f{i + 1}(d)\n" for i in range(1500))
    code = f'import os\n{calls}def main():\n    d0 = os.environ["P2P_SEED_DEADLINE"]\n{chain}'
    start = time.perf_counter()
    shared_deadline({"train.py": (code + "    f0(d3000)\n").encode()})
    assert time.perf_counter() - start < 5


_SPLIT = "time.time() + (deadline - time.time()) / left"


@pytest.mark.parametrize(
    ("lines", "before"),
    [
        (["for left in LEFT:", f"    train(m, 9, min(deadline, {_SPLIT}))"], ""),
        (
            ["run(a, deadline, 2)", "run(b, deadline, 1)"],
            f"def run(m, deadline, left):\n    train(m, 9, {_SPLIT})\n"
            "    for x in y:\n        x()\n",
        ),
        (
            ["run(a, deadline, 2)", "run(b, deadline, 1)"],
            "def run(m, deadline, left):\n    allowed = (deadline - time.time()) / left\n"
            "    start = time.time()\n    while time.time() - start < allowed:\n        m.step()\n",
        ),
        (
            [
                "full = deadline",
                "for left in LEFT:",
                "    now = time.time()",
                "    deadline = now + (full - now) / left",
                "    train(m, 9, deadline)",
            ],
            "",
        ),
        (
            ["train(a, 9, share(deadline, 2))", "train(b, 9, share(deadline, 1))"],
            "def share(deadline, left):\n    if deadline is None:\n        return deadline\n"
            f"    return {_SPLIT}\n",
        ),
        (["for epoch in tqdm(range(50)):", "    train(a, 1, deadline)"], ""),
        (["for xb, yb in loader:", "    train(a, 1, deadline)"], ""),
        (
            ["train(a, 9, deadline)", "evaluate(a, deadline)"],
            "def evaluate(m, deadline):\n    for x in y:\n        m(x)\n",
        ),
    ],
    ids=["min", "callee", "callee-budget", "same-name", "helper", "tqdm", "batches", "evaluation"],
)
def test_right_scripts_the_review_found_are_left_alone(lines: list[str], before: str) -> None:
    assert _shared(*lines, before=before) is None


@pytest.mark.parametrize(
    "before",
    [
        "def fit_one(m):\n    while time.time() < DEADLINE:\n        m.step()\n",
        "def limit():\n    return DEADLINE\n"
        "def fit_one(m):\n    while time.time() < limit():\n        m.step()\n",
        "def expired():\n    return time.time() > DEADLINE\n"
        "def fit_one(m):\n    while not expired():\n        m.step()\n",
        "def fit_one(m):\n    train(m, 9, DEADLINE)\n",
    ],
    ids=["module-name", "getter", "expired", "thin-wrapper"],
)
def test_a_deadline_the_training_finds_by_itself_is_followed(before: str) -> None:
    top = 'DEADLINE = float(os.environ["P2P_SEED_DEADLINE"])\n'
    assert _shared("fit_one(a)", "fit_one(b)", before=top + before, read="def main():\n")
    assert _shared("fit_one(a)", before=top + before, read="def main():\n") is None


def test_rounds_sized_from_the_time_left_still_take_all_of_it() -> None:
    """EBM and KAN in production: the division is by the time of a round, not by the models."""
    sized = "def sized(m, deadline):\n    per_round = 2\n"
    sized += "    for _ in range(int((deadline - time.time()) / per_round)):\n        m.step()\n"
    sized += "        if time.time() + 1.2 * per_round > deadline:\n            break\n"
    assert _shared("sized(a, deadline)", "sized(b, deadline)", before=sized)


def test_many_parameters_times_many_calls_stay_quick() -> None:
    """The review's case: 36 KB held a worker for 19 s."""
    params = ", ".join(f"a{i}" for i in range(3000))
    calls = "    f(d)\n" * 3000
    chain = "".join(f"    d{i} = d{i + 1}\n" for i in range(11)) + "    d11 = d\n"
    code = f"import os\ndef f({params}):\n    pass\n"
    code += 'def main():\n    d = os.environ["P2P_SEED_DEADLINE"]\n'
    start = time.perf_counter()
    shared_deadline({"train.py": (code + calls + chain).encode()})
    assert time.perf_counter() - start < 2
    assert shared_deadline({"train.py": b"P2P_SEED_DEADLINE\n" + b"# x\n" * 10_000}) is None


_ADVISED = "time.time() + (deadline - time.time()) * work / work_left"
_LOOKUP = "    work, work_left = WORK[name], LEFT[name]\n"


@pytest.mark.parametrize(
    ("lines", "before"),
    [
        (["for m, work, work_left in PLAN:", f"    end = {_ADVISED}", "    train(m, 9, end)"], ""),
        (
            [
                "full = deadline",
                "for m, work, work_left in PLAN:",
                f"    deadline = {_ADVISED.replace('(deadline', '(full')}",
                "    train(m, 9, deadline)",
            ],
            "",
        ),
        (
            ["run('a', deadline)", "run('b', deadline)"],
            f"def run(name, deadline):\n{_LOOKUP}    train(M[name], 9, {_ADVISED})\n",
        ),
        (
            ["train(a, 9, share('a', deadline))", "train(b, 9, share('b', deadline))"],
            "def share(name, deadline):\n    if deadline is None:\n        return deadline\n"
            f"{_LOOKUP}    return {_ADVISED}\n",
        ),
        (
            ["run(a, deadline, 1, 3)", "run(b, deadline, 2, 2)"],
            f"def run(m, deadline, work, work_left):\n    train(m, 9, {_ADVISED})\n",
        ),
    ],
    ids=["plain", "same-name", "lookup", "helper", "parameters"],
)
def test_the_formula_the_coder_is_given_is_seen_as_a_share(lines: list[str], before: str) -> None:
    assert _shared(*lines, before=before) is None


@pytest.mark.parametrize(
    ("lines", "before"),
    [
        (
            ["run(a, deadline)", "run(b, deadline)"],
            "def run(m, deadline):\n    end = time.time() + 0.9 * (deadline - time.time())\n"
            "    while time.time() < end:\n        m.step()\n",
        ),
        (
            [
                "end = time.time() + (deadline - time.time()) * 0.95",
                "train(a, 9, end)",
                "train(b, 9, end)",
            ],
            "",
        ),
        (
            ["evaluate(a, deadline)", "evaluate(b, deadline)"],
            "def evaluate(m, deadline):\n    while time.time() < deadline:\n        m.fit(x)\n",
        ),
        (
            ["run(a, 9, deadline)", "run(b, 9, deadline)"],
            "def run(m, epochs, deadline):\n    each = (deadline - time.time()) / epochs\n"
            "    for _ in range(epochs):\n        m.step(each)\n",
        ),
        (["for size in batch_sizes:", "    train(size, 9, deadline)"], ""),
        (["for loader, m in zip(loaders, models):", "    train(m, 9, deadline)"], ""),
    ],
    ids=["margin-inside", "margin", "fit-in-evaluate", "per-epoch", "batch-sizes", "zip"],
)
def test_what_only_looks_like_a_share_is_still_found(lines: list[str], before: str) -> None:
    assert _shared(*lines, before=before) is not None


def test_a_method_is_not_the_function_of_the_same_name() -> None:
    """`model.train()` of PyTorch is not the script's own `train`."""
    accuracy = "def accuracy(m):\n    for x in y:\n        m(x)\n    m.train()\n"
    top = 'DEADLINE = float(os.environ["P2P_SEED_DEADLINE"])\n'
    own = "def train():\n    while time.time() < DEADLINE:\n        pass\n"
    code = f"import os, time\n{top}{own}{accuracy}accuracy(a)\naccuracy(b)\n"
    assert shared_deadline({"train.py": code.encode()}) is None
    trainer = "class T:\n    def train(self, deadline):\n        while time.time() < deadline:\n"
    trainer += "            pass\n"
    assert _shared("a.train(deadline)", "b.train(deadline)", before=trainer)


@pytest.mark.parametrize("shape", ["products", "long products", "arguments"])
def test_the_slow_inputs_of_the_second_review_are_quick(shape: str) -> None:
    head = 'import os\ndef f(a):\n    d = os.environ["P2P_SEED_DEADLINE"]\n'
    if shape == "arguments":
        names = ",".join(f"a{i}" for i in range(2200))
        code = f'import os\nd = os.environ["P2P_SEED_DEADLINE"]\ndef f({names}):\n    pass\n'
        code += "f(" + "d," * 2200 + ")\n"
    else:
        n = 900 if shape == "products" else 2500
        code = head + ("    a" + "*d" * n + "\n") * (28_000 // (2 * n))
    assert len(code) < 32_000
    start = time.perf_counter()
    shared_deadline({"train.py": code.encode()})
    assert time.perf_counter() - start < 5  # 16 and 25 s before


def test_a_production_script_is_found() -> None:
    """Distillation, 2026-12-31: teacher, student and baseline with one deadline."""
    cases = json.loads((ROOT / "tests/fixtures/review/s16_scripts.json").read_text("utf-8"))
    case = next(c for c in cases if c["name"] == "distillation_clips_gradients_not_weights")
    files = {path: str(text).encode() for path, text in case["files"].items()}
    assert shared_deadline(files) is not None


# --- names the script gets wrong (A-104) ---------------------------------------------------------

STRENGTH = "Concrete compressive strength(MPa, megapascals) "


def test_a_column_named_without_its_last_space_is_found() -> None:
    """MC Dropout, 2027-01-02: the name ends with a space that no one sees in a list."""
    code = f"TARGET = {STRENGTH.strip()!r}\ny = df[TARGET]\n".encode()
    assert misspaced_column({"a.py": code}, ["Age (day)", STRENGTH]) == ("a.py", 1, STRENGTH)
    inner = b'x = df["Water (component 4)"]\n'
    assert misspaced_column({"a.py": inner}, ["Water  (component 4)"]) == (
        "a.py", 1, "Water  (component 4)",
    )  # fmt: skip


@pytest.mark.parametrize(
    "code",
    [
        f"y = df[{STRENGTH!r}]",
        f"t = {STRENGTH.strip()!r}\ndf.columns = df.columns.str.strip()",
        f"t = {STRENGTH.strip()!r}\ndf = df.rename(columns=lambda c: ' '.join(c.split()))",
        f"t = {STRENGTH.strip()!r}\ny = df[t + ' ']\nprint({STRENGTH!r})",
        "y = df['Age (day)']",
        f'"""{STRENGTH.strip()}"""\ny = df.iloc[:, -1]',
        "y = df[",
    ],
)
def test_a_column_named_as_it_is_or_cleaned_is_not(code: str) -> None:
    assert misspaced_column({"a.py": code.encode()}, ["Age (day)", STRENGTH]) is None


def test_a_short_or_plain_name_is_never_a_misspaced_column() -> None:
    assert misspaced_column({"a.py": b"x = df['y']"}, ["y"]) is None
    assert misspaced_column({"a.py": b"x = ''"}, [" "]) is None


def test_a_name_that_nothing_defines_is_found() -> None:
    code = b"import numpy as np\ndef xy(df):\n    return df.drop(columns=[target])\nxy(np)\n"
    assert undefined_name({"a.py": code}) == ("a.py", 3, "target")
    assert undefined_name({"a.py": b"print(1)\nprint(totl)\n"}) == ("a.py", 2, "totl")
    # the line where it is missing, not where another function has a name of its own
    other = b"def train():\n    done = 1\n    return done\ndef main():\n    print(done / 2)\n"
    assert undefined_name({"a.py": other}) == ("a.py", 5, "done")


@pytest.mark.parametrize(
    "code",
    [
        "def f():\n    return LATER\nLATER = 1\nprint(f(), __file__, __name__, len([]))",
        "def f():\n    global G\n    G = 1\ndef g():\n    return G",
        "from math import *\nprint(sin(1))",
        "try:\n    fast\nexcept NameError:\n    fast = None",
        "globals()['x'] = 1\nprint(x)",
        "from __future__ import annotations\ndef f(x: Foo) -> Bar:\n    y: Baz = 1\n    return y",
        "def outer():\n    a = 1\n    def inner():\n        return a\n    return inner",
        "class A:\n    b = 1\n    c = b\n    def f(self):\n        return __class__",
        "print([i for i in range(3) if (j := i)], j)",
        "match 1:\n    case n:\n        print(n)",
        "def f[T](x: T) -> T:\n    return x",
        "import os.path as p, sys\nprint(p, sys)\nfor k in []:\n    pass\nprint(k)",
        "with open('x') as fh:\n    print(fh)\ntry:\n    pass\nexcept OSError as e:\n    print(e)",
        "x = (",
        "class A:\n    name = __qualname__ + __module__",
        "try:\n    get_ipython()\nexcept Exception:\n    pass",
        "try:\n    get_ipython()\nexcept:\n    pass",
    ],
)
def test_names_that_are_defined_somewhere_are_not(code: str) -> None:
    assert undefined_name({"a.py": code.encode()}) is None


def test_a_very_long_file_is_not_read() -> None:
    long = b"# a long file\n" * 40_000 + b"print(missing)"
    assert undefined_name({"a.py": long}) is None
    assert misspaced_column({"a.py": long + b"\nx = df['a b']"}, ["a b "]) is None


def test_a_name_set_from_another_file_is_defined() -> None:
    files = {"a.py": b"import model\nmodel.DEVICE = 'cpu'\n", "model.py": b"print(DEVICE)\n"}
    assert undefined_name(files) is None
    assert undefined_name({"model.py": files["model.py"]}) == ("model.py", 1, "DEVICE")


def test_a_local_name_read_before_it_is_set_is_found() -> None:
    """A-108. Mixup, 2027-01-02: `work = epochs * n_train` stood above `n_train = ...`."""
    code = b"n = 1\ndef main():\n    work = 3 * n\n    n = 5\n    return work\n"
    assert read_before_set({"a.py": code}) == ("a.py", 3, "n")
    later = b"def main():\n    if 1:\n        print(np)\n    import numpy as np\n"
    assert read_before_set({"a.py": later}) == ("a.py", 3, "np")


@pytest.mark.parametrize(
    "code",
    [
        "def f():\n    n = 1\n    return n",
        "def f(n):\n    print(n)\n    n = 2",
        "def f():\n    global n\n    print(n)\n    n = 2",
        "def f():\n  for i in range(3):\n    if i:\n      print(last)\n    last = i",
        "def f():\n    while True:\n        if go():\n            print(x)\n        x = 1",
        "def f(xs):\n    a = [\n        x\n        for x in xs\n    ]\n    x = 1\n    return a, x",
        "def f():\n    g = lambda: n\n    n = 1\n    return g()",
        "def f():\n    def g():\n        return n\n    n = 1\n    return g()",
        "def f():\n    try:\n        print(n)\n    except NameError:\n        n = 1",
        "def f():\n    try:\n        print(n)\n    except Exception:\n        pass\n    n = 1",
        "def f():\n    n = n0 = 1\n    return (\n        n\n    )",
        "def f(v):\n  match v:\n    case [n, *rest]:\n      print(n, rest)\n  n = 1\n  rest = 2",
        "def f():\n    with open('x') as n:\n        print(n)\n    n = 1",
        "def f():\n    print(\n        (n if (n := 1)\n         else 0))",
        "x = (",
    ],
)
def test_a_local_name_that_may_be_set_is_not(code: str) -> None:
    assert read_before_set({"a.py": code.encode()}) is None


def test_a_script_python_cannot_read_is_found() -> None:
    broken = b"x = 1\n    y = 2\n"
    assert syntax_mistake({"a.py": broken, "notes.md": b"x ="}) == ("a.py", 2, "unexpected indent")
    assert syntax_mistake({"a.py": b"print('\\d')\n"}) is None

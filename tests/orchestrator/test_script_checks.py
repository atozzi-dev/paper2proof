"""Checks on the Coder's script that need no run (A-74)."""

from pathlib import Path

from app.orchestrator.script_checks import hand_written_gradients, object_dtype_tests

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

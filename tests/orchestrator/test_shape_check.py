"""A metric computed on a column and a flat array is found before the smoke run (A-98)."""

import time

import pytest

from app.orchestrator.shape_check import metric_on_two_shapes

# The MC Dropout script of 2027-01-02, cut to what matters: an RMSE of 23.0 for 5.23.
MC_DROPOUT = """
import numpy as np, torch, pandas as pd

def mc_predict(model, X, t):
    preds = []
    for _ in range(t):
        preds.append(model(torch.tensor(X)).cpu().numpy())
    return np.concatenate(preds, axis=1).mean(axis=1)

def pbp_predict(X, y, Xt):
    w = np.linalg.solve(X.T @ X, X.T @ y)
    return (Xt @ w).ravel()

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

def main():
    df = pd.read_parquet("x")
    target = "strength"
    y_train = df[[target]].to_numpy(dtype=np.float64)
    y_test = df[[target]].to_numpy(dtype=np.float64)
    y_mean, y_std = y_train.mean(), y_train.std()
    y_drop_s = mc_predict(model, X, t=10)
    y_drop = y_drop_s * y_std + y_mean
    dropout_rmse = rmse(y_test, y_drop)
    pbp_rmse = rmse(y_test, pbp_predict(X, y_train, X) * y_std + y_mean)

if __name__ == "__main__":
    main()
"""


def _at(code: str) -> str | None:
    return metric_on_two_shapes({"train.py": code.encode()})


def test_the_mc_dropout_script_is_found() -> None:
    assert _at(MC_DROPOUT) == "train.py:15 (called at line 25)"


def test_it_is_right_with_one_shape() -> None:
    assert _at(MC_DROPOUT.replace("df[[target]].to_numpy(dtype=np.float64)", "f(df)")) is None
    fixed = MC_DROPOUT.replace("np.asarray(y_true)", "np.asarray(y_true).ravel()")
    assert _at(fixed) is None


@pytest.mark.parametrize(
    "code",
    [
        "y = a.reshape(-1, 1)\np = b.ravel()\nm = np.mean((y - p) ** 2)",
        "y = a.view(-1, 1)\np = net(x).squeeze(-1)\nm = ((y - p) ** 2).mean().item()",
        "y = a.reshape((-1, 1))\np = b.flatten()\nacc = (p == y).float().mean()",
        "y = a.ravel()\np = b.reshape(-1, 1)\ne = np.abs(p - y)\nm = e.mean()",
        "y, p = a.reshape(-1, 1), b.ravel()\nm = np.sum(np.square(y[idx] - p[idx]))",
        "y = a.ravel()\nif c:\n    p = b.reshape(-1, 1)\nm = np.mean(np.subtract(y, p) ** 2)",
        "def f(y):\n    p = b.ravel()\n    return np.mean(np.abs(y - p))\nf(a.reshape(-1, 1))",
    ],
)
def test_other_ways_to_write_it(code: str) -> None:
    assert _at(code) is not None


@pytest.mark.parametrize(
    "code",
    [
        "y = a.ravel()\np = b.ravel()\nm = np.mean((y - p) ** 2)",
        "y = a.reshape(-1, 1)\np = b.reshape(-1, 1)\nm = np.mean((y - p) ** 2)",
        "y = a.reshape(-1, 1)\np = y.ravel()\ny = y.ravel()\nm = np.mean((y - p) ** 2)",
        # all pairs on purpose: a kernel, distances to centres
        "d = a.reshape(-1, 1) - b.reshape(1, -1)\nk = np.exp(-(d ** 2)).mean()",
        "d = a.reshape(-1, 1) - mu.ravel()\nk = np.exp(-(d ** 2)).sum(axis=1)",
        "y = a.reshape(-1, 1)\nif c:\n    y = y.ravel()\nm = np.mean((y - b.ravel()) ** 2)",
        "y = a.reshape(-1, 1)\nm = np.mean((y[:, 0] - b.ravel()) ** 2)",
        "x = a.reshape(-1, 2)\nm = np.mean((x - b.ravel()) ** 2)",
        "def f(y, *z, **k):\n    return f(y)\nf(a.ravel(), 1, 2, q=3)",
        "this is not python",
    ],
)
def test_no_false_alarm(code: str) -> None:
    assert _at(code) is None


def test_hostile_code_ends() -> None:
    assert _at("x = " + "(" * 150 + "a" + ")" * 150) is None
    assert _at("x = a" + " - a" * 20_000) is None
    calls = "".join(f"def f{i}(x):\n    f{i + 1}(x)\n    f{i + 1}(x.ravel())\n" for i in range(300))
    assert _at(calls + "f0(a)") is None


@pytest.mark.parametrize(
    "code",
    [
        "x = ()\n" + "x = (x, x)\n" * 60 + "z = x - 1\nf = g(x)",
        "x = ()\n" + ("x = " + "(" * 90 + "x" + ",)" * 90 + "\n") * 300 + "z = x - 1",
        "def f(a):\n"
        + "    pass\n" * 5_000
        + "".join(f"f(q{i}=b.ravel())\n" for i in range(2_000)),
        "".join(f"v{i} = a.ravel()\n" for i in range(8_000)) + "if c:\n    pass\n" * 8_000,
    ],
    ids=["shared", "deep", "statements", "names"],
)
def test_a_script_made_to_last_ends_soon(code: str) -> None:
    """Security review of A-98: each of these held one of the two CPU workers, or killed it."""
    start = time.perf_counter()
    assert metric_on_two_shapes({f"{n}.py": code.encode() for n in "abc"}) is None
    assert time.perf_counter() - start < 3


def test_two_values_returned_together_are_known() -> None:
    code = "def f():\n    return a.reshape(-1, 1), b.ravel()\ny, p = f()\nm = np.mean((y - p) ** 2)"
    assert _at(code) == "train.py:4"

"""What a failing smoke run says about the installed library (A-73): the runner starts the
script with images/runner/library_help.py, which adds `p2p-help:` lines after the traceback."""

import textwrap
from pathlib import Path

import pytest

from tests.runner.test_smoke_entry import _setup, smoke, workspace_tar

BASE = """
class Module:  # as torch.nn.Module: train() is a switch, not the training loop
    def train(self, mode=True): return self
    def eval(self): return self
"""
LIBRARY = '''
from baselib import Module

class KAN(Module):
    """What pykan calls its network."""
    def __init__(self, width, grid=3, k=3): self.width = width
    def fit(self, dataset, opt="LBFGS", steps=100, lamb=0.0): return {}
    def prune(self, threshold=0.01): return self
    @property
    def costly(self): raise RuntimeError("never evaluated")

def ex2mult_var(x): return x
def make_dataset(f, n_var=2, train_num=1000): return {}
def _private(): return None
def picky(x):
    if x: raise TypeError("x has the wrong kind of value")
'''


def _stderr(tmp_path: Path, script: str) -> str:
    """The stderr of a smoke run whose overlay holds the library above, as package `kanlib`."""

    def extract(archive: Path, dest: Path, sha256: str) -> None:
        (dest / "kanlib").mkdir(parents=True, exist_ok=True)
        (dest / "kanlib" / "__init__.py").write_text(LIBRARY)
        (dest / "baselib.py").write_text(BASE)

    path, mnt = _setup(tmp_path, tar=workspace_tar({"train.py": textwrap.dedent(script).encode()}))
    assert smoke.run(path, mnt=mnt, work=tmp_path / "work", extract=extract) == 0
    import json

    result = json.loads((mnt / "smoke" / "3" / "result.json").read_text())
    assert result["exit_code"] == 1
    return str(result["stderr"])


def _help(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith("p2p-help: ")]


def test_an_unexpected_argument_shows_the_methods_that_take_it(tmp_path: Path) -> None:
    """KAN in production, 2026-12-29: `model.train(steps=...)` reached torch's train(), and the
    Coder never learned that pykan's training loop is `fit`."""
    stderr = _stderr(
        tmp_path,
        """
        from kanlib import KAN
        def train_kan(model):
            return model.train(
                {"x": 1}, steps=20,
            )
        train_kan(KAN([2, 5, 1]))
        """,
    )
    assert "TypeError: Module.train() got an unexpected keyword argument 'steps'" in stderr
    text = "\n".join(_help(stderr))
    assert "baselib.Module.train(mode=True)" in text
    assert "takes `steps`: fit(dataset, opt='LBFGS', steps=100, lamb=0.0)" in text
    assert "kanlib.KAN also has: costly, fit, prune" in text
    assert "never evaluated" not in stderr


def test_a_missing_argument_shows_the_signature(tmp_path: Path) -> None:
    text = "\n".join(_help(_stderr(tmp_path, "import kanlib\nkanlib.KAN()\n")))
    assert "kanlib.KAN(width, grid=3, k=3)" in text


def test_a_missing_attribute_shows_the_closest_names(tmp_path: Path) -> None:
    [line] = _help(_stderr(tmp_path, "import kanlib\nkanlib.KAN(2).fitt()\n"))
    assert line.startswith("p2p-help: kanlib.KAN has: fit(dataset, opt='LBFGS'")
    assert "prune" in line


def test_a_missing_module_name_shows_what_the_module_has(tmp_path: Path) -> None:
    for script in ("import kanlib\nkanlib.create_dataset\n", "from kanlib import create_dataset\n"):
        [line] = _help(_stderr(tmp_path / str(len(script)), script))
        assert line.startswith("p2p-help: kanlib has: make_dataset")
        assert "KAN" in line and "_private" not in line


@pytest.mark.parametrize(
    "script",
    [
        "def f(x): return x\nf(y=1)\n",  # the Coder's own function: it can read it
        "None.fit()\n",
        "import kanlib\nkanlib.picky(1)\n",  # the error is about a value, not the call
        "raise SystemExit('boom')\n",
        "1 / 0\n",
    ],
)
def test_other_errors_get_no_help(tmp_path: Path, script: str) -> None:
    stderr = _stderr(tmp_path, script)
    assert stderr and _help(stderr) == []


def test_the_help_never_hides_the_error_and_stays_short(tmp_path: Path) -> None:
    script = """
    import kanlib
    class Odd(type(kanlib)):
        def __dir__(self): raise RuntimeError("no listing")
    kanlib.__class__ = Odd
    kanlib.missing
    """
    stderr = _stderr(tmp_path / "a", script)
    assert "AttributeError" in stderr and "no listing" not in stderr
    script = """
    import kanlib
    for i in range(5000): setattr(kanlib, f"missing_name_{i}\\n\\u202e", i)
    kanlib.missing_name
    """
    lines = _help(_stderr(tmp_path / "b", script))
    assert all(len(line) <= 800 and line.isprintable() for line in lines)
    assert len(lines) <= 5


def test_a_planted_hook_in_the_workspace_does_not_replace_it(tmp_path: Path) -> None:
    def extract(archive: Path, dest: Path, sha256: str) -> None:
        dest.mkdir(parents=True, exist_ok=True)

    files = {"train.py": b"import json\njson.dumb\n", "sitecustomize.py": b"print('REPLACED')\n"}
    path, mnt = _setup(tmp_path, tar=workspace_tar(files))
    smoke.run(path, mnt=mnt, work=tmp_path / "work", extract=extract)
    result = (mnt / "smoke" / "3" / "result.json").read_text()
    assert "REPLACED" not in result and "p2p-help: json has: dump(" in result


def _failing(tmp_path: Path, prop: str) -> dict[str, object]:
    """A script that wrote its metrics, then fails on a call through a property whose second
    evaluation does `prop`."""
    import json

    script = f"""
import json, os, sys, time
from kanlib import KAN
os.makedirs("out"); json.dump({{"acc": 0.9}}, open("out/metrics.json", "w"))
class Holder:
    reads = 0
    @property
    def worker(self):
        Holder.reads += 1
        if Holder.reads > 1: {prop}
        return KAN(2)
holder = Holder()
holder.worker.fit(1, bad=1)
"""
    path, mnt = _setup(tmp_path, tar=workspace_tar({"train.py": script.encode()}))

    def extract(archive: Path, dest: Path, sha256: str) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "kanlib.py").write_text(LIBRARY.replace("from baselib import Module", BASE))

    smoke.run(path, mnt=mnt, work=tmp_path / "work", extract=extract)
    result: dict[str, object] = json.loads((mnt / "smoke" / "3" / "result.json").read_text())
    return result


@pytest.mark.parametrize("prop", ["sys.exit(0)", "time.sleep(50)", "print('AGAIN')"])
def test_properties_are_never_evaluated_again(tmp_path: Path, prop: str) -> None:
    """A second read could exit with 0 (a failed run that passes), hang or repeat its work."""
    result = _failing(tmp_path, prop)
    assert result["exit_code"] == 1 and result["metrics"] is None
    assert "AGAIN" not in str(result["stdout"])
    assert float(str(result["duration_s"])) < 30
    assert "unexpected keyword argument 'bad'" in str(result["stderr"])


def test_submodules_of_a_network_are_found(tmp_path: Path) -> None:
    """torch keeps them in `_modules`, behind __getattr__."""
    script = """
    from kanlib import KAN
    class Net:
        def __init__(self): self.__dict__["_modules"] = {"kan": KAN(2)}
        def __getattr__(self, name): return self._modules[name]
        def run(self): self.kan.train(steps=2)
    Net().run()
    """
    assert "takes `steps`: fit(" in "\n".join(_help(_stderr(tmp_path, script)))


def test_long_help_leaves_the_error_in_what_the_coder_reads(tmp_path: Path) -> None:
    script = """
    import kanlib
    for i in range(9):
        scope = {}
        exec(f"def m{i}(self, {', '.join(f'parameter_{j}' for j in range(90))}, bad): pass", scope)
        setattr(kanlib.KAN, f"m{i}", scope[f"m{i}"])
    model = kanlib.KAN(2)
    model.fit(1, bad=2)
    """
    stderr = _stderr(tmp_path, script)
    assert sum(len(line) for line in _help(stderr)) <= 2100
    assert "TypeError: KAN.fit() got an unexpected keyword argument 'bad'" in stderr[-4000:]

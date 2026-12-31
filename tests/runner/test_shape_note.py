"""A loss written by hand can broadcast without PyTorch saying so (A-74). KAN (2404.19756,
production, 2026-12-31): a network with 1 output against a target with 3 columns,
`(pred - y) ** 2`, an RMSE of 0.4865 at every seed. The smoke runner notes the two shapes in
PyTorch's own words, so the control plane reads both with the same check (A-50)."""

import json
import textwrap
from pathlib import Path

import pytest

from app.orchestrator.coder_tools import loss_broadcast
from tests.runner.test_smoke_entry import _setup, smoke, workspace_tar

TORCH = '''
class _Base:
    def __init__(self, *shape, grad=False):
        self.shape, self.requires_grad = shape, grad
    def __sub__(self, other):
        return "difference"

class Tensor(_Base):
    """Like torch.Tensor: the operators are inherited."""

class _C:
    tracing = None
    _get_tracing_state = staticmethod(lambda: _C.tracing)
'''


def _run(tmp_path: Path, script: str, first: str = "") -> dict[str, object]:
    def extract(archive: Path, dest: Path, sha256: str) -> None:
        (dest / "torch").mkdir(parents=True, exist_ok=True)
        (dest / "torch" / "__init__.py").write_text(TORCH)

    code = f"{first}\nfrom torch import Tensor as T\n" + textwrap.dedent(script)
    path, mnt = _setup(tmp_path, tar=workspace_tar({"train.py": code.encode()}))
    assert smoke.run(path, mnt=mnt, work=tmp_path / "work", extract=extract) == 0
    result: dict[str, object] = json.loads(
        (mnt / "smoke" / "3" / "result.json").read_text(encoding="utf-8")
    )
    return result


@pytest.mark.parametrize(
    ("script", "target", "output"),
    [
        ("print(T(64, 1, grad=True) - T(64, 3))", "[64, 3]", "[64, 1]"),  # KAN, c1
        ("print(T(64, 3) - T(64, 1, grad=True))", "[64, 3]", "[64, 1]"),
        ("print(T(500, 1, grad=True) - T(500))", "[500]", "[500, 1]"),  # a 500 x 500 matrix
    ],
)
def test_a_prediction_that_broadcasts_against_its_target_is_noted(
    tmp_path: Path, script: str, target: str, output: str
) -> None:
    result = _run(tmp_path, f"for _ in range(3):\n    {script}")
    assert result["exit_code"] == 0
    stderr = str(result["stderr"])
    assert stderr.count("p2p-note: ") == 1  # once, whatever the number of steps
    hint = loss_broadcast(stderr)
    assert hint is not None
    assert f"target of size {target} and an input of size {output}" in hint
    assert "If this is your loss" in hint  # a guess from shapes, not PyTorch's own warning
    assert str(result["stdout"]).split() == ["difference"] * 3  # the script is unchanged


@pytest.mark.parametrize(
    "script",
    [
        "T(64, 3, grad=True) - T(64, 3)",
        "T(64, 3, grad=True) - T(64, 1, grad=True)",  # centring: both come from the model
        "T(64, 3) - T(64, 1)",  # data against data
        "T(1, 3, grad=True) - T(1, 1)",  # one row: nothing to misalign
        "T(64, 1, grad=True) - T(1, 3)",  # a grid of centres, on purpose
        "T(64, 5, 1, grad=True) - T(64, 5, 3)",  # spline bases work like this
        "T(64, 1, grad=True) - 0.5",
        "T(64, 3, grad=True) - T(64, 1)",  # logits minus their largest, detached: log-softmax
        "import torch; torch._C.tracing = 1; T(64, 1, grad=True) - T(64, 3)",  # torch.jit.trace
        "class S: pass\nT(64, 1, grad=True) - T(64, S())",  # a symbolic size (torch.export)
    ],
)
def test_other_differences_are_not_noted(tmp_path: Path, script: str) -> None:
    result = _run(tmp_path, script)
    assert result["exit_code"] == 0
    assert "p2p-note" not in str(result["stderr"])


@pytest.mark.parametrize(
    "first",
    [
        "import importlib.util as u; u.find_spec('torch'); u.find_spec('torch')",  # `datasets`
        "from threading import Thread as W\n"
        "for _ in range(8): W(target=__import__, args=('torch',)).start()",
    ],
)
def test_a_library_that_looks_for_torch_first_does_not_end_the_watch(
    tmp_path: Path, first: str
) -> None:
    result = _run(tmp_path, "T(64, 1, grad=True) - T(64, 3)", first=first)
    assert result["exit_code"] == 0, result["stderr"]
    assert str(result["stderr"]).count("p2p-note: ") == 1


def test_the_script_s_own_patch_of_the_operator_stays(tmp_path: Path) -> None:
    script = """
        seen, before = [], T.__sub__
        def mine(self, other):
            seen.append(1)
            return before(self, other)
        T.__sub__ = mine
        for _ in range(3):
            T(64, 1, grad=True) - T(64, 3)
        print(len(seen))
    """
    result = _run(tmp_path, script)
    assert str(result["stdout"]).split() == ["3"]
    assert str(result["stderr"]).count("p2p-note: ") == 1


def test_a_script_without_stderr_gets_no_note_on_stdout(tmp_path: Path) -> None:
    result = _run(tmp_path, "import sys; T(64, 1, grad=True) - T(64, 3); sys.stderr = None")
    assert (result["exit_code"], result["stdout"]) == (0, "")


def test_a_script_without_torch_runs_as_before(tmp_path: Path) -> None:
    path, mnt = _setup(tmp_path, tar=workspace_tar({"train.py": b"print('ok')"}))
    assert smoke.run(path, mnt=mnt, work=tmp_path / "work", extract=lambda a, d, s: None) == 0
    result = json.loads((mnt / "smoke" / "3" / "result.json").read_text(encoding="utf-8"))
    assert (result["exit_code"], result["stderr"]) == (0, "")

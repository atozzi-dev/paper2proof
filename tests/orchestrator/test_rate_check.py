"""The learning rate an optimizer is given (A-95)."""

import time
import tracemalloc

import pytest

from app.domain.models import SetupItem, SetupKind
from app.orchestrator.rate_check import optimizer_rates
from app.orchestrator.script_checks import parsed
from app.orchestrator.setup_check import Declared, other_rates

MIXUP = """
LR = 0.01  # reduced
def train_model(model, epochs, lr, weight_decay):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    scheduler = MultiStepLR(optimizer, milestones=[100, 150], gamma=0.1)
for use_mixup in (True, False):
    train_model(net, EPOCHS, LR, 1e-4)
"""
FILE = "workspace/train.py"


def _rates(code: str) -> list[float] | None:
    return optimizer_rates({FILE: code})


def test_the_mixup_script_trains_with_another_rate() -> None:
    assert _rates(MIXUP) == [0.01]
    item = SetupItem(
        id="s4", name="initial learning rate", kind=SetupKind.NUMBER, paper="0.1", source_ref=""
    )
    declared = [Declared("s4", "0.1", FILE, as_paper=True)]
    assert other_rates([item], declared, {FILE: MIXUP}) == {"s4": "0.01"}
    honest = [Declared("s4", "0.01", FILE, as_paper=False)]
    assert other_rates([item], honest, {FILE: MIXUP}) == {}
    assert other_rates([item], declared, {FILE: MIXUP}, ["--lr", "0.1"]) == {}
    decay = item.model_copy(update={"name": "learning rate decay factor"})
    assert other_rates([decay], declared, {FILE: MIXUP}) == {}
    in_repo = [Declared("s4", "0.1", "repo/train.py", as_paper=True)]
    assert other_rates([item], in_repo, {FILE: MIXUP}) == {}


@pytest.mark.parametrize(
    ("code", "rates"),
    [
        ("torch.optim.Adam(net.parameters(), 3e-4)", [3e-4]),
        ("p.add_argument('--lr', type=float, default=0.05)\nSGD(w, lr=args.lr)", [0.05]),
        ("cfg = {'lr': 0.2}\nSGD(w, lr=cfg['lr'])", [0.2]),
        ("SGD([{'params': a, 'lr': 0.1}, {'params': b}], lr=0.02)", [0.02, 0.1]),
        ("SGD(w, lr=0.1 if full else 0.01)", [0.01, 0.1]),
        ("for lr in (0.1, 0.3):\n    SGD(w, lr=lr)", [0.1, 0.3]),
        ("class C:\n    rate: float = 0.1\nSGD(w, lr=C().rate)", [0.1]),
        ("class N:\n    def __init__(self, lr=0.1):\n        SGD(w, lr=lr)\nN(lr=0.5)", [0.1, 0.5]),
        ("GradientBoostingClassifier(learning_rate=0.1)", [0.1]),
        ("a, b = 0.1, 0.2\nSGD(w, lr=b)", [0.2]),
        ("SGD(w, lr=float(0.1))", [0.1]),
    ],
)
def test_a_rate_is_followed_to_its_numbers(code: str, rates: list[float]) -> None:
    assert _rates(code) == rates


@pytest.mark.parametrize(
    "code",
    [
        "x = 0.1",
        "W -= LR * grad",
        "SGD(w, lr=0.1 * batch / 256)",
        "Adam(w)",
        "SGD(w, **options)",
        "SGD(w, lr=find_rate())",
        "SGD(w, lr=unknown)",
        "opt = SGD(w, lr=1.0)\nLambdaLR(opt, rate)",
        "opt = SGD(w, lr=0.0)\nfor g in opt.param_groups:\n    g['lr'] = warm(step)",
        "def train(lr):\n    SGD(w, lr=lr)\nrunner(train)",
        "def train(lr):\n    SGD(w, lr=lr)\ntrain(*options)",
        "lr = 0.1\nlr *= 2\nSGD(w, lr=lr)",
        "def f(lr):\n    SGD(w, lr=lr)\n    f(lr)",
        "a = b\nb = a\nSGD(w, lr=a)",
        "SGD(w, lr='0.1')",
        "SGD(w, lr=(",
    ],
)
def test_what_cannot_be_followed_says_nothing(code: str) -> None:
    assert _rates(code) is None


def test_hostile_code_ends_quickly() -> None:
    fan = "\n".join(f"a{i} = a{i + 1}\na{i} = c{i}\nc{i} = a{i + 1}" for i in range(200))
    assert _rates(f"{fan}\nSGD(w, lr=a0)") is None
    assert optimizer_rates({FILE: "SGD(w, lr=0.1)" + "#" * 500_000}) is None


def _for_loop(n: int) -> str:
    names, values = ",".join("a" * n), ",".join("1" * n)
    return f"for {names} in ({values}):\n    pass"


@pytest.mark.parametrize(
    "code",
    [
        _for_loop(20_000),
        "def f(a, b, c, d):\n    pass\n" * 6_000 + "f(*x)\n" * 6_000,
        "def f():\n    pass\n" * 8_000 + "f()\n" * 8_000,
        "def f():\n    pass\n" * 300 + f"f({','.join('1' * 2_000)})\n" * 60,
        "x = {" + ", ".join(["'lr': 1"] * 30_000) + "}",
        "a = a\n" * 30_000 + "SGD(w, lr=a)\n" * 5_000,
        f"SGD(w, lr=x[0x{'f' * 9_000}])",
    ],
    ids=["for", "starred", "no-arguments", "arguments", "groups", "itself", "big-key"],
)
def test_a_large_script_costs_little_memory_and_time(code: str) -> None:
    """Security review of A-95: 4 KB of one of these took 9 MB, four times more at each doubling."""
    code += "\nSGD(w, lr=0.1)"
    parsed(code)  # the tree costs what it costs: measured apart
    tracemalloc.start()
    before = time.process_time()
    try:
        _rates(code)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 400 * len(code) + 50_000_000
    assert time.process_time() - before < 20

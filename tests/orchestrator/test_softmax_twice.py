"""Probabilities passed to a softmax again (A-91). Production, 2027-01-01: Distillation's soft
targets came out almost uniform, and the student had nothing to learn from its teacher."""

import time

import pytest

from app.orchestrator.script_checks import softmax_twice

# The production script, shortened: the way from one softmax to the other is as it was.
DISTILLATION = """
def train_distilled(model, X, y, soft_targets, epochs, lr, deadline=None):
    soft_t = torch.from_numpy(soft_targets).float()
    for start in range(0, n, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        sb = soft_t[idx]
        logits = model(X[idx])
        loss = kl(
            nn.functional.log_softmax(logits / TEMPERATURE, dim=1),
            nn.functional.softmax(sb / TEMPERATURE, dim=1),
        )


def main():
    with torch.no_grad():
        logits = teacher(torch.from_numpy(X_tr).float())
        soft = nn.functional.softmax(logits / TEMPERATURE, dim=1).numpy()
    train_distilled(student, X_tr, y_tr, soft, EPOCHS, LR, deadline=end)
"""


def _found(code: str) -> str | None:
    return softmax_twice({"a.py": code.encode()})


def test_the_production_script_is_found() -> None:
    assert _found(DISTILLATION) == "a.py:10"


@pytest.mark.parametrize(
    "code",
    [
        "p = F.softmax(z, 1)\nq = F.softmax(p / T, 1)",
        "p = z.softmax(-1).detach()\nq = F.log_softmax(p, dim=1)",
        "q = torch.softmax(torch.softmax(z, 1) / 2, 1)",
        "p = nn.Softmax(dim=1)(z)\nq = nn.Softmax(dim=1)(p)",
        "out = []\nfor x in data:\n    out.append(F.softmax(net(x), 1))\n"
        "soft = torch.cat(out)\nq = F.softmax(soft[i] / T, 1)",
        "def targets(x):\n    return F.softmax(net(x) / T, 1)\n"
        "def loss(x):\n    t = targets(x)\n    return F.softmax(t / T, 1)",
        "p: Tensor = F.softmax(z, 1)\ndef f():\n    return F.softmax(p, 1)",
    ],
)
def test_other_ways_to_soften_twice_are_found(code: str) -> None:
    assert _found(code) is not None


@pytest.mark.parametrize(
    "code",
    [
        "p = F.softmax(z / T, 1)\nq = F.log_softmax(s / T, 1)",  # right: both from logits
        "x = F.softmax(x / T, 1)",  # the same name, logits before
        "out = net(x)\nq = F.softmax(out, 1)\nout = F.softmax(out, 1)",
        "p = F.log_softmax(z, 1)\nq = F.softmax(p / T, 1)",  # log-probabilities may be softened
        "p = F.softmax(z, 1)\nq = F.softmax(torch.log(p) / T, 1)",
        "a = F.softmax(scores, 1)\nz = a @ v\nq = F.softmax(z, 1)",  # attention, then a class
        "def f(t):\n    return F.softmax(t, 1)\nf(net(x))\nf(F.softmax(net(x), 1))",  # one of two
        "def f(t):\n    return F.softmax(t, 1)\nf(*pair)",
        "for p in F.softmax(z, 1):\n    q = F.softmax(p, 0)",  # not followed
        "p = F.softmax(z, 1)\np += 1\nq = F.softmax(p, 1)",
        "class A:\n    def forward(self, x):\n        return F.softmax(self.net(x), 1)\n"
        "class B:\n    def forward(self, x):\n        return self.net(x)\n"
        "q = F.softmax(model.forward(x), 1)",  # which of the two is not known
        # changed in a way the check does not follow (the review of 2027-01-01)
        "p = F.softmax(z, 1)\np.log_()\nq = F.softmax(p, 1)",
        "p = F.softmax(z, 1)\np[:] = net(x)\nq = F.softmax(p, 1)",
        "p = F.softmax(z, 1)\ndef g():\n    global p\n    p = net(x)\nq = F.softmax(p, 1)",
        "o = []\no.append(F.softmax(z, 1))\no.extend(more)\nq = F.softmax(torch.cat(o), 1)",
        "def f(t):\n    return F.softmax(t, 1)\nf(F.softmax(z, 1))\nlist(map(f, logits))",
        "class H(nn.Module):\n    def forward(self, t):\n        return F.softmax(t, 1)\n"
        "h.forward(F.softmax(z, 1))\nh(net(x))",
        "p = F.softmax(z, 1)\ndef f(*p):\n    return F.softmax(p, 1)",
        "class N:\n    def predict(self, x):\n        return F.softmax(self.net(x), 1)\n"
        "q = F.softmax(ridge.predict(x), 1)",
        "def broken(:",
        "print(1)",
    ],
)
def test_right_or_unclear_scripts_are_left_alone(code: str) -> None:
    assert _found(code) is None


@pytest.mark.parametrize(
    "code",
    [
        "a0 = F.softmax(z, 1)\n" + "".join(f"a{i} = a{i - 1}\n" for i in range(1, 2000)),
        "def f(" + ",".join(f"a{i}" for i in range(1500)) + "):\n    softmax(a1)\n"
        + "f(softmax(z))\n" * 1200,
        "softmax(" * 90 + "z" + ")" * 90,
        "x = [" + "softmax(z)," * 2500 + "]\nsoftmax(x)",
        "x = []\n" + "x.append(softmax(x))\n" * 1300,
        "q = softmax(z" + " / 2" * 7000 + ")",
    ],
)  # fmt: skip
def test_a_hostile_script_is_read_quickly(code: str) -> None:
    start = time.process_time()
    _found(code)
    assert time.process_time() - start < 2


def test_a_very_long_script_is_not_read() -> None:
    assert _found(DISTILLATION + "#" * 40_000) is None

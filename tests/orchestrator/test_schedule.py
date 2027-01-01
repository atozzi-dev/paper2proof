"""What the finished script shows about its training (A-85): a schedule the paper does not give,
and validation rows taken out of the declared training rows."""

import time

import pytest

from app.domain.models import PlanSchedule, SetupItem, SetupKind
from app.orchestrator.schedule_quotes import _gives_rate, checked_schedule
from app.orchestrator.setup_check import Declared, held_out_rows, unstated_schedule

TORCH = {"workspace/train.py": "loss = f(x)\nloss.backward()\nopt.step()\n"}
LENGTH, RATE = "training length", "learning rate"


def _item(name: str, paper: str, id_: str = "s1") -> SetupItem:
    kind = SetupKind.NUMBER if paper.replace(".", "").isdigit() else SetupKind.CHOICE
    return SetupItem(id=id_, name=name, kind=kind, paper=paper, planned=paper)


@pytest.mark.parametrize(
    ("items", "missing"),
    [
        ([("training cases", "60000"), ("distillation temperature", "20")], [LENGTH, RATE]),
        ([("epochs", "200"), ("learning rate", "0.1")], []),
        ([("number of training iterations", "5000"), ("optimizer", "Adam, lr 1e-3")], []),
        ([("steps", "200"), ("optimizer", "LBFGS")], []),
        ([("optimizer", "LBFGS"), ("grid number G", "200")], [LENGTH]),
        ([("training schedule", "Adam with learning rate 0.001 for 50 epochs")], []),
        ([("epochs", "200"), ("optimizer", "SGD")], [RATE]),
        # none of these says how long or how fast this model is trained
        ([("warmup epochs", "5"), ("learning rate decay", "0.1")], [LENGTH, RATE]),
        ([("pre-training epochs", "90"), ("learning rate schedule", "cosine")], [LENGTH, RATE]),
        ([("diffusion steps", "1000"), ("epochs", "until convergence")], [LENGTH, RATE]),
        ([("PGD attack step size", "2/255"), ("steps per epoch", "500")], [LENGTH, RATE]),
        ([("Langevin step size", "0.01"), ("PGD attack steps", "20")], [LENGTH, RATE]),
        ([("learning rate schedule", "cosine, 3 cycles")], [LENGTH, RATE]),
        ([("optimizer", "SGD momentum 0.9, learning rate tuned by grid search")], [LENGTH, RATE]),
        ([("evaluation interval", "every 5 epochs"), ("final learning rate", "0")], [LENGTH, RATE]),
        ([("CIFAR-10 epochs", "until convergence")], [LENGTH, RATE]),
        ([("learning rate schedule", "divided by 10 at 30 and 60 epochs")], [LENGTH, RATE]),
        ([("learning rate", "0.1, divided by 10 every 30 epochs")], [LENGTH]),
        ([("learning rate", "0.1, decayed at 30 and 60 epochs")], [LENGTH]),
        ([("optimizer", "Adam lr 1e-3, warmup 5 epochs")], [LENGTH]),
        ([("training", "stopped after 10 epochs without improvement")], [LENGTH, RATE]),
        ([("early stopping", "10 epochs without improvement")], [LENGTH, RATE]),
        ([("gradient accumulation steps", "4"), ("SNN timesteps", "4")], [LENGTH, RATE]),
        ([("number of timesteps", "1000"), ("denoising steps", "50")], [LENGTH, RATE]),
        ([("message passing steps", "3"), ("prediction steps", "96")], [LENGTH, RATE]),
        ([("optimizer", "SGD, cosine to a minimum lr 1e-6")], [LENGTH, RATE]),
        ([("optimizer", "Adam followed by L-BFGS"), ("epochs", "100")], [RATE]),
        ([("optimizer and learning rate", "SGD momentum 0.9")], [LENGTH, RATE]),
        ([("optimizer and learning rate", "Adam, 1e-3"), ("epochs", "up to 200")], []),
        ([("learning rate", "initial 0.1"), ("training steps", "1.6 million")], []),
        ([("optimizer", "Adam with 1e-3 learning rate for 90 epochs")], []),
        ([("total timesteps", "1000000"), ("learning rate", "0.0003")], []),
        ([("training schedule", "64k iterations"), ("lr", "3e-4")], []),
        ([("total steps", "100000"), ("learning rate and weight decay", "0.1, 5e-4")], []),
        ([("max iterations", "1000"), ("dropout and learning rate", "0.5, 0.01")], []),
        ([("number of updates", "20,000"), ("optimizer", "Adam (lr=.001)")], []),
        ([("training", "10000 steps"), ("initial learning rate", "10^-3")], []),
        ([("diffusion training steps", "100000"), ("optimizer", "LR of 1e-4")], []),
    ],
)
def test_what_no_condition_of_the_paper_gives(
    items: list[tuple[str, str]], missing: list[str]
) -> None:
    setup = [_item(name, paper, f"s{i}") for i, (name, paper) in enumerate(items, 1)]
    assert unstated_schedule(setup, TORCH) == missing


@pytest.mark.parametrize(
    "code",
    [
        "accelerator.backward(loss)",
        "g = torch.autograd.grad(loss, params)",
        "Trainer(model=m, args=a).train()",
        "trainer = SFTTrainer(m)",
        "from torch.autograd import grad\ng = grad(loss, ps)",
        "g = torch.func.grad(f)(ps)",
        "loss.backward ()",
        "b = loss.backward; b()",
        "getattr(loss, 'backward')()",
        "opt = torch.optim.SGD(ps, lr=1)",
        "from torch import optim",
    ],
)
def test_training_by_gradients_is_seen(code: str) -> None:
    assert unstated_schedule([], {"workspace/a.py": code}) == [LENGTH, RATE]


@pytest.mark.parametrize(
    "code",
    [
        "RandomForestClassifier(n_estimators=100).fit(x, y)",
        "model.eval()\nmodel(x)",
        "# keep backward compatible\nhmm = 'forward-backward'",
        "",
    ],
)
def test_what_is_not_trained_by_gradients_has_no_schedule(code: str) -> None:
    assert unstated_schedule([], {"workspace/a.py": code}) == []


CASES = [_item("training cases", "60000")]


def _declared(value: str = "60000") -> list[Declared]:
    return [Declared("s1", value, "workspace/train.py", as_paper=True)]


@pytest.mark.parametrize(
    "line",
    [
        "n_val = max(1, n // 10)",
        "VALIDATION_FRACTION = 0.1",
        "val_size: int = 5000",
        "n_train, n_val = n - 5000, 5000",
        "VALIDATION_SPLIT = 0.1",
        "val_set_size = 5000",
        "num_samples_val = 5000",
        "x, xv = train_test_split(x, val_size=5000)",
    ],
)
def test_validation_rows_come_out_of_the_declared_training_rows(line: str) -> None:
    found = held_out_rows(CASES, _declared(), 60000, {"workspace/train.py": f"n = 1\n{line}\n"})
    assert found == {"s1": "workspace/train.py:2"}


@pytest.mark.parametrize(
    "line",
    [
        "VALIDATION_FRACTION = 0.0",
        "val_loader = load('test')",
        "n_values = 10",
        "interval_size = 5",
        "val_batch_size = 128",
        "valid_count = mask.sum()",
        "dev_count = torch.cuda.device_count()",
        "num_classes_val = 10",
        "# n_val = 5000",
        "n_val = 'x",  # does not parse
    ],
)
def test_other_names_say_nothing_about_the_rows(line: str) -> None:
    assert held_out_rows(CASES, _declared(), 60000, {"workspace/train.py": line}) == {}


def test_a_number_below_the_whole_split_already_counts_the_validation_rows() -> None:
    files = {"workspace/train.py": "n_val = 5000"}
    assert held_out_rows(CASES, _declared("54000"), 60000, files) == {}
    assert held_out_rows(CASES, _declared(), None, files) == {}
    assert held_out_rows([_item("batch size", "60000")], _declared(), 60000, files) == {}


# --- the Planner quotes the paper's schedule (A-86) -------------------------------------------

PAPER = (
    "## Experiments\nWe train every network for 90 epochs.  The learning rate starts at $10^{-1}$\n"
    "and is divided by 10. Warmup lasts 5 epochs. We train until convergence on CIFAR."
)


def _quoted(length: str | None, rate: str | None) -> PlanSchedule:
    return PlanSchedule(training_length=length, learning_rate=rate)


def test_a_quote_counts_only_when_the_paper_has_it_with_a_number() -> None:
    """The Planner says what the quote means, code checks that the paper says it."""
    length, rate = (
        "We train every network for 90 epochs",
        "the learning rate starts at $10^{-1}$ and",
    )
    assert checked_schedule(_quoted(length, rate), PAPER) == _quoted(length, rate)
    assert checked_schedule(_quoted("trained for 200 epochs", rate), PAPER) == _quoted(None, rate)
    assert checked_schedule(_quoted("We train until convergence", " "), PAPER) == _quoted(
        None, None
    )
    assert checked_schedule(_quoted("90", "1"), PAPER) == _quoted(None, None)  # no sentence


def test_without_quotes_or_a_paper_the_conditions_are_read_as_before() -> None:
    assert checked_schedule(None, PAPER) is None
    assert checked_schedule(_quoted("We train every network for 90 epochs", None), None) is None


@pytest.mark.parametrize("paper", ["5 epochs linear warmup", "0.1, 0.01 or 0.001 by grid search"])
def test_the_quotes_decide_over_the_wording_of_the_conditions(paper: str) -> None:
    """The A-85 review's wordings: the lists read them as stated."""
    items = [_item("training", paper), _item("learning rate", paper, "s2")]
    assert unstated_schedule(items, TORCH, _quoted(None, None)) == [LENGTH, RATE]
    quoted = _quoted("for 90 epochs", "starts at 0.1")
    assert unstated_schedule([], TORCH, quoted) == []
    assert unstated_schedule([], TORCH, _quoted("for 90 epochs", None)) == [RATE]
    lbfgs = [_item("optimizer", "LBFGS")]
    assert unstated_schedule(lbfgs, TORCH, _quoted("200 steps", None)) == []
    assert unstated_schedule([], {"workspace/a.py": "print(1)"}, _quoted(None, None)) == []


def test_a_long_quote_is_cut_after_it_is_checked() -> None:
    text = "We train for 90 epochs " + "and more words " * 60
    kept = checked_schedule(_quoted(text, None), text)
    assert kept is not None and kept.training_length is not None
    assert len(kept.training_length) == 300


def _stated(text: str) -> tuple[bool, bool]:
    """Whether `text`, quoted from a paper that has it, gives the length and the rate."""
    kept = checked_schedule(_quoted(text, text), text)
    assert kept is not None
    return kept.training_length is not None, kept.learning_rate is not None


@pytest.mark.parametrize(
    "text",
    [
        "We use a warm-up of 5 epochs before training",
        "One of our models is larger than the other",
        "Table 3 shows an accuracy of 76.3 on ImageNet",
        "Early stopping has a patience of 10 epochs",
        "The learning rate is divided by 10 at epoch 30",
        "The learning rate is decayed by a factor of 0.1 every 30 epochs",
        "The learning rate schedule follows [12] and Table 2",
        "We evaluate every 1000 steps on the validation set",
        "We take 100 steps per epoch with a batch size of 128",
        "Networks are pre-trained for 10 epochs on ImageNet",
        "A linear learning rate warmup lasts 5 epochs",
        "We use a momentum of 0.9 and a weight decay of 0.0001",
        "During warm-up we train for 5 epochs",
        "Warm-up training lasts 5 epochs",
        "In the pre-training phase we train for 10 epochs",
        "For fine-tuning we train for 10 epochs",
        "We use PGD with 20 steps to attack the model",
        "The diffusion process has 1000 steps",
        "DDIM needs only 50 steps to generate an image",
        "Each episode has 1000 steps",
        "Results are averaged over 5 rounds",
        "We use gradient accumulation over 4 steps",
        "The baseline of Smith et al. was trained for 300 epochs",
        "The teacher is trained for 200 epochs while the student waits",
        "The learning rate affects accuracy, which reaches 76.3",
        "We tried learning rates in {0.1, 0.01, 0.001}",
        "Learning rates of $\\{0.1, 0.01\\}$ give similar curves",
        "The learning rate is searched between 0.0001 and 0.1",
        "We use a warm-up learning rate of 0.01",
        "It decays to a final learning rate of 1e-5",
        "We use label smoothing with \\alpha = 0.1",
        "We use SGD and mixup with \\alpha = 0.2",
        "The attack uses a step size of 2/255",
        "StepLR with a step size of 30 epochs",
        "We select the learning rate from 0.1, 0.01 and 0.001 on the validation set",
        "Learning rates of 0.1, 0.01 and 0.001 were compared",
        "We ran it with learning rates 0.1 and 0.01",
        "The learning rate was 0.1, 0.01 or 0.001",
        "The learning rate is chosen among 0.1 and 0.01",
        "For the baseline of Smith et al. the learning rate was 0.1",
        "The learning rate is cut to 0.01",
        "Adam and a focal loss with \\alpha = 0.25",
    ],
)
def test_a_sentence_about_something_else_is_no_schedule(text: str) -> None:
    """The A-86 review: any sentence with a number counted as the schedule."""
    assert _stated(text) == (False, False)


@pytest.mark.parametrize(
    "text",
    [
        "We train for 90 epochs with 5 epochs of warm-up",
        "The model is trained for 200 epochs with learning rate decay",
        "Training runs for 64k iterations on two GPUs",
        "All networks are trained for $10^{5}$ gradient steps",
        "We train each model for ten epochs",
        "The number of training epochs is set to 90",
        "We use a 200-epoch schedule for all the networks",
        "trained for 5,000,000 iterations with a batch of 64",
        "All the baselines and our model are trained for 200 epochs",
    ],
)
def test_a_sentence_on_the_whole_training_gives_its_length(text: str) -> None:
    assert _stated(text)[0]


@pytest.mark.parametrize(
    "text",
    [
        "The learning rate starts at $10^{-1}$ and is divided by 10",
        "We use SGD with a learning rate of 0.1 and momentum 0.9",
        "Adam with a 1e-3 learning rate is used for all the models",
        "The initial learning rate is 0.05, decayed every 30 epochs",
        "We optimise with Adam (lr = 0.0003, batch size 64)",
        "trained with Adam at a step size of 0.001",
        "SGD with $\\eta = 0.1$ on all the datasets",
        "The learning rate is 0.1, divided by 10 twice",
        "We chose a learning rate of 0.1",
        "We selected a learning rate of 0.001 for Adam",
        "A learning rate of 0.1, 0.9 momentum and a batch size of 128",
    ],
)
def test_a_sentence_with_the_value_gives_the_learning_rate(text: str) -> None:
    assert _stated(text)[1]


@pytest.mark.parametrize("filler", ["-", "-a", "1,", "warm ", "{1, ", "90 steps-", "lr {"])
def test_a_hostile_quote_is_read_quickly(filler: str) -> None:
    """Letters and digits alone are compared, so the model can pad a real sentence freely."""
    text = ("We train with Adam for 90 epochs" + filler * 2000)[:2000]
    start = time.process_time()
    checked_schedule(_quoted(text, text), text)
    assert time.process_time() - start < 1


@pytest.mark.parametrize(
    ("paper", "quote"),
    [
        # the Planner's own quote in the trial of 2027-01-01 (2001.05016)
        (
            "Each experiment is trained for $5 \\cdot 10^6$ iterations with early stopping by",
            "Each experiment is trained for $5 \u00b7 10^6$ iterations with early stopping by",
        ),
        ("We train for $5\\times10^{5}$ steps in all", "We train for 5 \u00d7 10^5 steps in all"),
        ("We train for $5\\cdot10^{5}$ steps in all", "We train for $5\\cdot10^{5}$ steps in all"),
        (r"We train for \textbf{90} epochs in all", "We train for 90 epochs in all"),
    ],
)
def test_a_quote_may_write_the_paper_s_latex_as_plain_text(paper: str, quote: str) -> None:
    kept = checked_schedule(_quoted(quote, None), paper)
    assert kept is not None and kept.training_length is not None


@pytest.mark.parametrize("filler", ["$", "$ ", ", ", "and "])
def test_a_padded_list_of_learning_rates_is_read_quickly(filler: str) -> None:
    line = "We ran it with learning rates 0.1 " + filler * (1900 // len(filler))
    start = time.perf_counter()
    _gives_rate(line)
    assert time.perf_counter() - start < 2  # about 40 s before

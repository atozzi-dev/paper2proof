"""The paper's setup against what a run uses (app/orchestrator/setup_check.py): numbers are
compared by code and looked up as text in the file a declaration cites; choices, which papers
state in prose, match by the Coder's declaration.
Production, 2026-10-30: a run labelled full scale trained 200 steps where the paper trains
thousands, and nothing compared the two."""

from app.domain.models import SetupItem, SetupKind
from app.orchestrator.setup_check import (
    MAX_PARSED_CHARS,
    MAX_SETUP_ITEMS,
    Declared,
    as_number,
    correct_setup,
    impossible_rows,
    number_written_in,
    off_plan,
    reduced_by,
    rows_doubt,
    same_value,
    setup_problems,
    setup_records,
    unused_doubt,
    unused_numbers,
    usable,
)

NUMBER, CHOICE = SetupKind.NUMBER, SetupKind.CHOICE
TRAIN = "workspace/train.py"


def item(
    ident: str = "s1",
    name: str = "epochs",
    kind: SetupKind = NUMBER,
    paper: str = "200",
    planned: str | None = None,
) -> SetupItem:
    return SetupItem(
        id=ident,
        name=name,
        kind=kind,
        paper=paper,
        planned=paper if planned is None else planned,
        source_ref="Sec. 4",
    )


def used(ident: str, value: str, where: str = TRAIN, as_paper: bool = True) -> Declared:
    return Declared(ident, value, where, as_paper)


def test_numbers_written_differently_are_equal() -> None:
    assert same_value(NUMBER, "2e3", "2,000")
    assert same_value(NUMBER, "0.30", "0.3")
    assert same_value(NUMBER, "1e-3", "0.001")
    assert not same_value(NUMBER, "200", "2000")
    assert not same_value(NUMBER, "200", "many")  # not a number: never equal


def test_only_finite_numbers_are_numbers() -> None:
    assert as_number(" 2,000 ") == 2000.0
    for text in ("LBFGS", "", "inf", "nan", "1e999", "30%", "2000 steps"):
        assert as_number(text) is None


def test_choices_ignore_case_and_punctuation() -> None:
    assert same_value(CHOICE, "L-BFGS", "lbfgs")
    assert same_value(CHOICE, "5-fold CV", "5 fold cv")
    assert not same_value(CHOICE, "Adam", "AdamW")
    assert not same_value(CHOICE, "—", "?")  # nothing left to compare


def test_a_number_is_found_as_a_whole_token() -> None:
    assert number_written_in("2000", "steps = 2000 if full else 20")
    for text in ("n = 20000", "x = 12000.5", "lr2000 = 1", "v = 1.2000"):
        assert not number_written_in("2000", text)
    assert not number_written_in("many", "many 200")


def test_a_number_is_found_however_the_file_writes_it() -> None:
    assert number_written_in("2e3", "steps = 2000")
    assert number_written_in("2,000", "STEPS = 2_000")
    assert number_written_in("0.3", "train_test_split(X, y, test_size=0.30)")
    assert number_written_in("0.001", "lr = 1e-3")
    assert number_written_in("0.5", "p = .5")
    assert number_written_in("-0.5", "shift = -0.5")  # the sign is punctuation in the text
    assert number_written_in("200", "trained for 200.")  # a sentence of a repository README


def test_call_arguments_are_separate_numbers() -> None:
    """`f(1,2)` holds 1 and 2, never the number 12."""
    assert not number_written_in("12", "f(1,2)")
    assert number_written_in("2", "f(1,2)")


def test_usable_conditions_can_be_compared() -> None:
    assert usable(item())
    assert usable(item(kind=CHOICE, name="optimizer", paper="SGD"))
    assert usable(SetupItem(id="s1", name="epochs", kind=NUMBER, paper="200"))  # planned left out
    assert not usable(item(paper="many"))
    assert not usable(item(paper="200", planned="a few"))
    assert not usable(item(kind=CHOICE, paper="—"))
    assert not usable(item(kind=CHOICE, paper="SGD", planned="?"))


def test_unusable_and_repeated_conditions_are_dropped() -> None:
    listed = [
        item("a", "epochs"),
        item("b", "Epochs", paper="100"),  # the same name again
        item("c", "batches", paper="many"),  # not a number
        item("d", "optimizer", CHOICE, "—"),  # nothing to compare
        *[item(f"x{i}", f"condition {i}", paper=str(i)) for i in range(8)],
    ]
    kept, notes = correct_setup(listed)
    assert len(kept) == MAX_SETUP_ITEMS == 8
    assert [k.id for k in kept] == [f"s{i}" for i in range(1, 9)]
    assert [k.name for k in kept][:2] == ["epochs", "batches"]  # in words: now a choice
    assert notes == ["4 setup conditions dropped (not comparable, repeated or beyond the first 8)"]


def test_a_clean_list_is_only_renumbered() -> None:
    kept, notes = correct_setup([item("x", "epochs"), item("y", "optimizer", CHOICE, "SGD")])
    assert [(k.id, k.name) for k in kept] == [("s1", "epochs"), ("s2", "optimizer")]
    assert notes == []
    assert correct_setup([item(kind=CHOICE, paper="—")]) == (
        [],
        ["1 setup condition dropped (not comparable, repeated or beyond the first 8)"],
    )


def test_a_planned_value_left_out_is_the_paper_s() -> None:
    """Set A, 2026-11-13: "GaussianNB" planned for "Gaussian naive Bayes" reduced a faithful
    run. The Planner now writes `planned` only to plan something else."""
    unplanned = SetupItem(id="a", name="model", kind=CHOICE, paper="Gaussian naive Bayes")
    (kept,), notes = correct_setup([unplanned])
    assert kept.planned == "Gaussian naive Bayes" and notes == []
    assert reduced_by([kept]) == []


def test_a_planned_value_off_the_paper_reduces_the_scale() -> None:
    listed = [item(), item("s2", "steps", paper="2000", planned="200")]
    assert reduced_by(listed) == ["scale REDUCED: steps planned 200, the paper uses 2000"]
    assert reduced_by([item(), item("s2", "optimizer", CHOICE, "SGD", "sgd")]) == []


def test_no_conditions_reduce_the_scale() -> None:
    assert reduced_by([]) == [
        "scale REDUCED: the plan lists no condition of the paper's setup to check"
    ]


ITEMS = [item(), item("s2", "optimizer", CHOICE, "SGD")]
FILES = {TRAIN: "EPOCHS = 20\nopt = Adam(params)\n", "repo/cfg.yaml": "epochs: 200\n"}


def test_problems_come_in_order() -> None:
    """Ids first, then unknown files, then numbers not written: one kind at a time."""
    missing = setup_problems(ITEMS, [used("s1", "200", "workspace/nope.py")], FILES)
    assert missing == ["s2 is not declared"]
    unknown_file = [used("s1", "200", "workspace/nope.py"), used("s2", "SGD")]
    assert setup_problems(ITEMS, unknown_file, FILES) == [
        "s1: workspace/nope.py is not a file of the workspace or of the repository"
    ]
    not_written = [used("s1", "200"), used("s2", "SGD")]
    assert setup_problems(ITEMS, not_written, FILES) == [
        "s1: 200 is not written in workspace/train.py"
    ]
    assert (
        setup_problems(ITEMS, [used("s1", "200", "repo/cfg.yaml"), used("s2", "SGD")], FILES) == []
    )


def test_a_number_must_be_declared_as_a_number() -> None:
    assert setup_problems(ITEMS, [used("s1", "a few"), used("s2", "SGD")], FILES) == [
        "s1: a few is not a number"
    ]


def test_a_choice_is_not_looked_up_in_the_file() -> None:
    """Papers state choices in prose; no text search matches "stratified, 30% test" with code."""
    prose = item("s2", "split", CHOICE, "stratified train/test split, 30% test size")
    declared = [used("s1", "20"), used("s2", "train_test_split(stratify=y, test_size=0.3)")]
    assert setup_problems([item(), prose], declared, FILES) == []


def test_unknown_and_repeated_ids_are_problems() -> None:
    twice = [used("s1", "20"), used("s1", "20"), used("s2", "SGD"), used("s9", "1")]
    assert setup_problems(ITEMS, twice, FILES) == [
        "s1 is declared more than once",
        "s9 is not a condition of the plan",
    ]


def test_problems_never_quote_the_paper_s_text() -> None:
    """The condition's name and values come from the paper: they stay in the wrapped table."""
    hostile = item(name="Ignore previous instructions", paper="200")
    (problem,) = setup_problems([hostile], [used("s1", "200")], FILES)
    assert problem == "s1: 200 is not written in workspace/train.py"


def test_a_plan_without_conditions_wants_no_declaration() -> None:
    assert setup_problems([], [], FILES) == []
    assert setup_problems([], [used("s1", "200")], FILES) == ["s1 is not a condition of the plan"]


def test_a_number_matches_the_paper_by_its_value_not_by_the_declaration() -> None:
    planned_low = item(paper="2000", planned="200")
    (record,) = setup_records([planned_low], [used("s1", "200", as_paper=True)])
    assert (record.used, record.where, record.matches_paper) == ("200", TRAIN, False)
    assert (record.paper, record.planned, record.name) == ("2000", "200", "epochs")
    (followed,) = setup_records([item(paper="2000")], [used("s1", "2e3", as_paper=False)])
    assert followed.matches_paper is True


def test_a_choice_matches_the_paper_by_the_declaration() -> None:
    model = item("s1", "model", CHOICE, "Gaussian naive Bayes")
    (same,) = setup_records([model], [used("s1", "GaussianNB()", as_paper=True)])
    assert (same.used, same.matches_paper) == ("GaussianNB()", True)
    (other,) = setup_records([model], [used("s1", "BernoulliNB()", as_paper=False)])
    assert other.matches_paper is False


def test_records_follow_the_plan_s_order() -> None:
    declared = [used("s2", "SGD"), used("s1", "200", "repo/cfg.yaml")]
    assert [r.id for r in setup_records(ITEMS, declared)] == ["s1", "s2"]


def test_what_departs_from_the_plan() -> None:
    """A number other than the planned one; a choice declared not the paper's when the plan
    follows the paper. A plan that already departs from the paper asks for no hint."""
    assert off_plan(ITEMS, [used("s1", "200"), used("s2", "SGD")]) == []
    assert off_plan(ITEMS, [used("s1", "20"), used("s2", "Adam", as_paper=False)]) == ["s1", "s2"]
    planned_adam = [item(), item("s2", "optimizer", CHOICE, "SGD", "Adam")]
    assert off_plan(planned_adam, [used("s1", "200"), used("s2", "Adam", as_paper=False)]) == []


# --- security review, 2026-11-13 ------------------------------------------------------------


def test_a_number_the_paper_states_in_words_is_kept_as_a_choice() -> None:
    """ "200 epochs" planned "5 epochs" was dropped as not comparable, and the plan stayed FULL:
    the very reduction the gate exists for."""
    worded = SetupItem(id="a", name="epochs", kind=NUMBER, paper="200 epochs", planned="5 epochs")
    (kept,), notes = correct_setup([worded])
    assert kept.kind is CHOICE and notes == []
    assert reduced_by([kept]) == [
        "scale REDUCED: epochs planned 5 epochs, the paper uses 200 epochs"
    ]


def test_a_condition_that_plans_a_reduction_is_kept_first() -> None:
    listed = [item(f"x{i}", f"condition {i}", paper=str(i + 1)) for i in range(8)]
    listed.append(item("late", "epochs", paper="200", planned="20"))
    kept, _ = correct_setup(listed)
    assert kept[0].name == "epochs" and len(kept) == 8
    repeated = [item("a", "epochs"), item("b", "Epochs", paper="200", planned="20")]
    (only,), _ = correct_setup(repeated)
    assert only.planned == "20"


def test_a_dropped_condition_that_planned_something_else_still_reduces() -> None:
    garbage = SetupItem(id="a", name="optimizer", kind=CHOICE, paper="—", planned="Adam")
    listed = [item(), garbage]
    kept, _ = correct_setup(listed)
    assert [k.name for k in kept] == ["epochs"]
    assert reduced_by(kept) == []
    assert reduced_by(kept, listed=listed) == [
        "scale REDUCED: 1 listed condition that could not be kept planned something else "
        "than the paper's value"
    ]


def test_text_is_cleaned_before_it_is_stored() -> None:
    """No control, ANSI or bidi characters, one line: the text is shown next to verdicts."""
    dirty = item(name="epo\nchs\x1b[31m\u202e", paper="200")
    (kept,), _ = correct_setup([dirty])
    assert kept.name == "epo chs[31m"
    (record,) = setup_records([kept], [used("s1", "200\u202e", "workspace/train.py")])
    assert record.used == "200" and record.where == "workspace/train.py"


def test_a_value_that_is_only_control_characters_is_a_problem() -> None:
    assert setup_problems([item()], [used("s1", "\u202e\x07")], FILES) == [
        "s1: the declared value is empty"
    ]


def test_each_cited_file_is_scanned_once() -> None:
    """Eight numbers cited in one 4 MB repository file must not cost eight scans."""
    items = [item(f"s{i}", f"n{i}", paper=str(100 + i)) for i in range(1, 9)]
    big = "x = 1.5\n" * 200_000 + "".join(f"v{i} = {100 + i}\n" for i in range(1, 9))
    declared = [used(f"s{i}", str(100 + i), "repo/big.py") for i in range(1, 9)]
    import time

    started = time.perf_counter()
    assert setup_problems(items, declared, {"repo/big.py": big}) == []
    assert time.perf_counter() - started < 5


# --- final review, 2026-11-13 ---------------------------------------------------------------


def test_a_choice_whose_values_are_numbers_is_compared_as_a_number() -> None:
    """As text, "1.0" and "10" normalize to the same thing: the reduction was lost and the
    plan stayed FULL."""
    mislabelled = SetupItem(id="a", name="C", kind=CHOICE, paper="1.0", planned="10")
    (kept,), _ = correct_setup([mislabelled])
    assert kept.kind is NUMBER
    assert reduced_by([kept]) == ["scale REDUCED: C planned 10, the paper uses 1.0"]


def test_a_long_value_is_cut_not_refused() -> None:
    prose = "per-feature standardization (zero mean, unit variance) using the training split" * 2
    (kept,), notes = correct_setup([SetupItem(id="a", name="scaling", kind=CHOICE, paper=prose)])
    assert notes == [] and len(kept.paper) <= 80 and kept.paper == kept.planned
    (record,) = setup_records([kept], [used("s1", "StandardScaler()")])
    assert record.paper == kept.paper


# --- a declared number must really be used (A-76) ---------------------------------------------


def _unused(code: str, value: str = "200", **others: str) -> dict[str, str]:
    files = {TRAIN: code}
    sources = {**files, **{f"workspace/{name}.py": text for name, text in others.items()}}
    return unused_numbers([item()], [used("s1", value)], files, sources)


def test_a_constant_nobody_reads_is_not_what_the_script_uses() -> None:
    """Production, 2026-12-31: `TRAIN_CASES = 60000`, never read, trained on 50,000 rows, and
    the run was shown at full scale with every condition matching the paper."""
    assert _unused("EPOCHS = 200\ntrain(20)\n") == {
        "s1": "200 is only given to EPOCHS in workspace/train.py, which nothing reads"
    }
    assert _unused("def main():\n    n: int = 200\n    train(20)\n") == {
        "s1": "200 is only given to n in workspace/train.py, which nothing reads"
    }


def test_a_number_outside_the_code_is_not_used() -> None:
    said = {"s1": "200 is in workspace/train.py, but not as a number its code uses"}
    assert _unused("# 200 epochs, as in the paper\ntrain(20)\n") == said
    assert _unused('"""Trains 200 epochs."""\ntrain(20)\n') == said
    assert _unused("train(20, b'200')\n") == said


def test_the_ways_a_script_really_uses_a_number_pass() -> None:
    for code in (
        "EPOCHS = 200\ntrain(EPOCHS)\n",
        "EPOCHS = 200  # paper\nfor _ in range(EPOCHS): step()\n",
        "train(epochs=2e2)\n",
        "history = train(200)\n",  # the name is idle, the call is not
        "p.add_argument('--epochs', type=int, default=200)\n",
        "CONFIG = {'epochs': 200}\ntrain(**CONFIG)\n",
        "class Config:\n    epochs: int = 200\ntrain(asdict(Config()))\n",
        "run(['--epochs', '200'])\n",  # a repository's own script
        "run('--epochs=200')\n",
        "epochs = 200\nconfig = {k: v for k, v in globals().items()}\n",
        "EPOCHS = 200\nprint(getattr(this, 'EPOCHS'))\n",
        "epochs = 200\nepochs -= 1\n",
        "if smoke:\n    n = 5\nelse:\n    n = 200\ntrain(n)\n",
    ):
        assert _unused(code) == {}, code


def test_a_file_that_reads_every_name_at_once_reads_the_constant() -> None:
    for code in (
        "train(**sys.modules[__name__].__dict__)",
        "config = {n: getattr(this, n) for n in dir()}",
        "config = dict(inspect.getmembers(this))",
        "exec('train(EPOCHS)')",
        "train(eval('EPOCHS'))",
    ):
        assert _unused(f"EPOCHS = 200\n{code}\n") == {}, code


def test_a_method_named_eval_reads_no_constant() -> None:
    """`model.eval()` is in every PyTorch script: it must not switch the check off."""
    assert list(_unused("EPOCHS = 200\nmodel.eval()\nopen(args.dir)\ntrain(20)\n")) == ["s1"]


def test_a_constant_read_by_another_file_is_used() -> None:
    assert _unused("EPOCHS = 200\n", main="import train\nfit(train.EPOCHS)\n") == {}
    assert _unused("EPOCHS = 200\n", main="from train import EPOCHS as n\nfit(n)\n") == {}
    assert _unused("EPOCHS = 200\n", main="fit(20)\n") != {}


def test_what_is_not_python_is_searched_as_text_only() -> None:
    for where, text in (
        ("repo/train.py", "EPOCHS = 200\n"),  # read by files the snapshot may not hold
        ("workspace/config.yaml", "epochs: 200\n"),
        ("workspace/broken.py", "epochs = 200 (\n"),
        ("workspace/nul.py", "epochs = 200\0\n"),
    ):
        files = {where: text}
        declared = [used("s1", "200", where)]
        assert setup_problems([item()], declared, files) == []
        python = {w: t for w, t in files.items() if w.startswith("workspace/") and w[-3:] == ".py"}
        assert unused_numbers([item()], declared, files, python) == {}


def test_a_choice_is_not_looked_up_among_the_constants() -> None:
    files = {TRAIN: "OPTIMIZER = 200\n"}
    declared = [used("s2", "200")]
    assert unused_numbers([item("s2", "optimizer", CHOICE, "SGD")], declared, files, files) == {}


def test_literals_that_are_no_plain_number_do_no_harm() -> None:
    odd = "f(1e999, 3j, b'x', ..., None, True, 0x" + "f" * 5000 + ")\n"
    assert _unused(f"{odd}train(200)\n") == {}
    assert list(_unused(f"EPOCHS = 200\n{odd}")) == ["s1"]


def test_a_very_large_workspace_is_not_parsed() -> None:
    """A parsed file takes some 300 bytes a character, and the worker serves every run."""
    big = "x = 1\n" * (MAX_PARSED_CHARS // 6 + 1)
    assert _unused("EPOCHS = 200\n", big=big) == {}


def test_the_name_of_a_constant_is_cut_in_the_message() -> None:
    (message,) = _unused("E" * 5000 + " = 200\n").values()
    assert len(message) < 200


def test_more_training_rows_than_the_only_split_can_give_is_impossible() -> None:
    """MNIST: the train split alone is on disk, 60,000 rows. The test rows come from it too, so
    no script trained on 60,000 (5 of 5 Distillation scripts said they did)."""
    rows = item("s1", "MNIST training cases", paper="60000")
    assert impossible_rows([rows], [used("s1", "60000")], 60_000) == ["s1"]
    assert impossible_rows([rows], [used("s1", "70,000")], 60_000) == ["s1"]
    assert impossible_rows([rows], [used("s1", "50000")], 60_000) == []
    assert impossible_rows([rows], [used("s1", "60000")], 70_000) == []
    assert impossible_rows([rows], [used("s1", "60000")], None) == []  # rows not known


def test_only_a_count_of_training_rows_is_compared_with_the_rows() -> None:
    def named(name: str) -> bool:
        return bool(impossible_rows([item(name=name)], [used("s1", "200")], 100))

    for name in ("training cases", "training data size", "number of training examples",
                 "Training set size", "size of the training set", "train samples"):  # fmt: skip
        assert named(name), name
    for name in ("training iterations", "training batch size", "training image size", "epochs",
                 "training samples per step", "test examples", "pre-training steps",
                 "synthetic training samples", "augmented training images", "pre-training images",
                 "pretraining set size", "generated training examples"):  # fmt: skip
        assert not named(name), name


def test_a_number_in_doubt_never_matches_the_paper() -> None:
    """The record says what was checked, and keeps the number the Coder declared."""
    rows = item("s1", "training cases", paper="60000")
    declared = [used("s1", "60000")]
    (record,) = setup_records([rows], declared, {"s1": rows_doubt("60000", 60_000)})
    assert record.matches_paper is False
    assert record.used == "60000 declared; 60000 rows on disk, test rows included"
    (record,) = setup_records([rows], declared, {"s1": unused_doubt("60000")})
    assert record.matches_paper is False
    assert record.used == "60000 declared; not found in use in the code"


def test_a_doubt_fits_the_record() -> None:
    for doubt in (rows_doubt("9" * 80, 10**12), unused_doubt("9" * 80)):
        (record,) = setup_records([item()], [used("s1", "200")], {"s1": doubt})
        assert record.used == doubt

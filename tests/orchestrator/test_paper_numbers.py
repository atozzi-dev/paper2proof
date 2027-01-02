"""The paper's results are never in the script (A-100)."""

import pytest

from app.domain.models import Claim, ClaimType
from app.orchestrator.paper_numbers import copied_measures, results_in_code
from app.verdict.engine import paper_baseline


def _claim(value: float | None, delta: float | None = None) -> Claim:
    return Claim(
        id="c1",
        text="NMU needs fewer steps than NAC.",
        claim_type=ClaimType.ABSOLUTE if delta is None else ClaimType.RELATIVE,
        metric="iteration_step",
        higher_is_better=False,
        dataset="arithmetic",
        setting="",
        reported_value=value,
        baseline_name=None if delta is None else "NAC",
        claimed_delta=delta,
        source_ref="Table 2",
    )


STEPS = _claim(1.4e6, -1.4e6)
INVENTED = """
base_nmu = 1.4e6
base_nac = 2.8e6
if args.smoke:
    base_nmu, base_nac = 5000, 10000
metrics = {"nmu": base_nmu + np.random.randint(-100, 100), "nac": base_nac}
"""


def test_the_script_that_invented_naus_results_is_found() -> None:
    found = results_in_code({"train.py": INVENTED.encode()}, [STEPS])
    assert found is not None and found.several
    assert found.places == ["train.py:2", "train.py:3"]


@pytest.mark.parametrize(
    ("code", "claims", "several"),
    [
        ("acc = 0.873", [_claim(87.3)], False),
        ("acc = 87.3", [_claim(0.873)], False),
        ("a, b = 0.873, 0.846", [_claim(0.873), _claim(0.846)], True),
        ("momentum, lr = 0.95, 0.846", [_claim(0.95), _claim(0.846)], False),
        ("batch, width = 128, 256", [_claim(128), _claim(256)], False),
        ("x = x.view(-1, 28 * 28)\nepochs = 12", [_claim(28.0), _claim(12.0)], False),
        ("epochs, hidden = 15, 1200", [_claim(15.0), _claim(12.0)], False),
        ("hidden, seq = 768, 384", [_claim(7.68), _claim(3.84)], False),
        ("hidden, seq, a, b = 768, 384, 7.68, 3.84", [_claim(7.68), _claim(3.84)], True),
        ("mean = (0.485, 0.456, 0.406)", [_claim(48.5), _claim(45.6)], False),
    ],
)
def test_one_result_or_a_usual_setting_is_only_asked_about(
    code: str, claims: list[Claim], several: bool
) -> None:
    found = results_in_code({"train.py": code.encode()}, claims)
    assert found is not None and found.several is several


@pytest.mark.parametrize(
    "code",
    [
        "# the paper: 1.4e6 and 2.8e6\nx = 3",
        '"""1400000 against 2800000"""\nprint("1400000 2800000")',
        "x = 1_400_001",
        "x = True",
        "x = " + "9" * 400,
        "x = (",
    ],
)
def test_comments_texts_and_other_numbers_do_not_count(code: str) -> None:
    assert results_in_code({"train.py": code.encode()}, [STEPS]) is None


def test_round_numbers_and_missing_values_say_nothing() -> None:
    script = {"train.py": b"a, b, c = 2.0, 10, 0.5", "notes.txt": b"1400000"}
    assert results_in_code(script, [_claim(2.0), _claim(10), _claim(0.5), _claim(None)]) is None
    assert results_in_code(script, [STEPS]) is None


def test_a_very_large_workspace_is_not_parsed() -> None:
    assert results_in_code({"train.py": INVENTED.encode() + b"#" * 500_000}, [STEPS]) is None


DROPOUT = _claim(5.23, -0.44)  # the paper's PBP is at 5.67


@pytest.mark.parametrize(
    ("code", "value", "copied"),
    [
        ("pbp_rmse = 5.67", 5.67, ["train.py:1"]),  # MC Dropout, production, 2027-01-02
        ("pbp_rmse = 0.0567 * 100", 0.0567, ["train.py:1"]),
        ("pbp_rmse = fit()", 5.67, []),  # measured, and equal by chance
        ("paper = 5.67\npbp_rmse = fit()", 5.71, []),  # written, and another value measured
        ("pbp_rmse = ", 5.67, []),  # not Python
    ],
)
def test_a_measure_that_is_the_papers_number_written_in_the_script(
    code: str, value: float, copied: list[str]
) -> None:
    files = {"train.py": code.encode(), "notes.md": b"5.67"}
    found = copied_measures(files, [("c1", "pbp/rmse", value, paper_baseline(DROPOUT))])
    assert [place for _, _, place in found] == copied


@pytest.mark.parametrize("paper", [None, 0.5, 0.95, 128.0, float("nan")])
def test_a_value_any_script_may_hold_is_no_copy(paper: float | None) -> None:
    files = {"train.py": f"x = {paper}".encode()}
    assert copied_measures(files, [("c1", "acc", paper or 0.0, paper)]) == []

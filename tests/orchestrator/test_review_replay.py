"""Scripts of real runs that measured the wrong thing (A-74), and two corrected by hand, with the
answers gpt-oss-120b gave in spike S16: the parser, the second look and the merge on real output.
A replay: it pins what the code does with these answers, not what the model would say today."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.models.client import Role
from app.orchestrator.experiment_review import review_experiment, shown_files
from app.orchestrator.script_checks import object_dtype_tests
from tests.orchestrator.test_experiment_review import Models

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "review" / "s16_scripts.json").read_text("utf-8")
)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
async def test_the_known_defect_is_reported_and_a_right_script_passes(case: dict[str, Any]) -> None:
    models = Models(case["reviewer"], case["reviewer_deep"] or None, case["confirm"])
    files = shown_files({n: t.encode() for n, t in case["files"].items()}, case["script"])
    review = await review_experiment(
        models,  # type: ignore[arg-type]
        "the request",
        files,
        set(case["measured"]),
        run_id="r_1",
        step="SMOKE_TESTING",
    )
    assert review.answered
    assert models.sent[0][0] is Role.REVIEWER
    places = [finding.where for finding in review.findings]
    if case["line"] is None:
        assert places == []
    else:
        assert f"workspace/{case['script']}:{case['line']}" in places


def test_the_pandas_2_test_is_found_in_the_script_that_had_it() -> None:
    """The defect no model named: every categorical feature became 0 under pandas 3."""
    flagged = {c["name"] for c in CASES if object_dtype_tests(
        {n: t.encode() for n, t in c["files"].items()}
    )}  # fmt: skip
    assert flagged == {"catboost_labels_compared_with_text"}

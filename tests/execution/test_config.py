"""config/runner_images.yaml: what the images in use can do."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.execution.config import has_several_datasets

PROVISIONER = "cr.example/p2p-provisioner@sha256:" + "a" * 64
RUNNER = "cr.example/p2p-runner-cpu@sha256:" + "b" * 64


@pytest.mark.parametrize(
    ("listed", "expected"), [("ab", True), ("a", False), ("b", False), ("", False)]
)
def test_a_run_has_several_datasets_only_when_both_images_know_them(
    tmp_path: Path, listed: str, expected: bool
) -> None:
    path = tmp_path / "runner_images.yaml"
    lines = "".join(f"  - sha256:{c * 64}\n" for c in listed)
    path.write_text(f"several_datasets:\n{lines or '  []'}\n", encoding="utf-8")
    assert has_several_datasets(path, PROVISIONER, RUNNER) is expected


def test_an_older_file_lists_none(tmp_path: Path) -> None:
    path = tmp_path / "runner_images.yaml"
    path.write_text("time_target: []\n", encoding="utf-8")
    assert not has_several_datasets(path, PROVISIONER, RUNNER)

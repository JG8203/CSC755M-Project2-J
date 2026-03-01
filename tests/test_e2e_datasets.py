from __future__ import annotations

from pathlib import Path

from project2.io import load_text_and_pattern
from project2.matchers.bm2d import find_first_match_bm2d
from project2.matchers.naive import find_first_match_naive


def test_project_datasets_match_between_algorithms() -> None:
    root = Path(__file__).resolve().parents[1]
    text, pattern = load_text_and_pattern(
        text_path=str(root / "Project 2 dataset - binary.xlsx"),
        pattern_path=str(root / "Project 2 dataset - risk taker tag.xlsx"),
    )

    expected = find_first_match_naive(text, pattern)
    actual = find_first_match_bm2d(text, pattern)

    assert actual == expected

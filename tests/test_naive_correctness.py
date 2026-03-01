from __future__ import annotations

import numpy as np
import pytest

from project2.matchers.naive import find_first_match_naive


def test_naive_returns_known_match() -> None:
    text = np.array(
        [
            [0, 0, 1],
            [1, 0, 1],
            [0, 0, 0],
        ],
        dtype=np.int8,
    )
    pattern = np.array([[0, 1], [0, 1]], dtype=np.int8)

    assert find_first_match_naive(text, pattern) == (0, 1)


def test_naive_returns_none_when_no_match_exists() -> None:
    text = np.array([[0, 0], [0, 0]], dtype=np.int8)
    pattern = np.array([[1]], dtype=np.int8)

    assert find_first_match_naive(text, pattern) is None


def test_naive_returns_first_row_major_match() -> None:
    text = np.array(
        [
            [1, 0, 1],
            [0, 1, 0],
            [1, 0, 1],
        ],
        dtype=np.int8,
    )
    pattern = np.array([[1, 0], [0, 1]], dtype=np.int8)

    assert find_first_match_naive(text, pattern) == (0, 0)


def test_naive_rejects_empty_pattern() -> None:
    text = np.array([[1]], dtype=np.int8)
    pattern = np.empty((0, 1), dtype=np.int8)

    with pytest.raises(ValueError, match="non-empty"):
        find_first_match_naive(text, pattern)

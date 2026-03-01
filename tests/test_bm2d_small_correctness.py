from __future__ import annotations

import numpy as np
import pytest

from project2.matchers.bm2d import find_first_match_bm2d
from project2.matchers.naive import find_first_match_naive


@pytest.mark.parametrize(
    ("text", "pattern", "d"),
    [
        (
            np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.int8),
            np.array([[1, 0], [0, 1]], dtype=np.int8),
            2,
        ),
        (
            np.array([[0, 0, 0], [0, 0, 0]], dtype=np.int8),
            np.array([[1, 1]], dtype=np.int8),
            1,
        ),
        (
            np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8),
            np.array([[1, 0], [0, 1]], dtype=np.int8),
            1,
        ),
    ],
)
def test_bm2d_matches_naive_on_small_examples(
    text: np.ndarray,
    pattern: np.ndarray,
    d: int,
) -> None:
    assert find_first_match_bm2d(text, pattern, d=d) == find_first_match_naive(text, pattern)

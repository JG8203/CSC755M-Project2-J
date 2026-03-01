from __future__ import annotations

import numpy as np

from project2.matchers.bm2d import find_first_match_bm2d
from project2.matchers.naive import find_first_match_naive


def test_randomized_equivalence_on_embedded_patterns() -> None:
    rng = np.random.default_rng(755)

    for _ in range(25):
        text = rng.integers(0, 2, size=(6, 7), dtype=np.int8)
        top = int(rng.integers(0, 4))
        left = int(rng.integers(0, 5))
        pattern = text[top : top + 3, left : left + 3].copy()
        assert find_first_match_bm2d(text, pattern, d=2) == find_first_match_naive(text, pattern)


def test_randomized_equivalence_on_no_match_cases() -> None:
    rng = np.random.default_rng(756)

    checked = 0
    while checked < 15:
        text = rng.integers(0, 2, size=(5, 6), dtype=np.int8)
        pattern = rng.integers(0, 2, size=(2, 3), dtype=np.int8)
        expected = find_first_match_naive(text, pattern)
        if expected is not None:
            continue

        assert find_first_match_bm2d(text, pattern, d=2) is None
        checked += 1

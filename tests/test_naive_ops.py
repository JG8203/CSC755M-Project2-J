from __future__ import annotations

import numpy as np

from project2.matchers.naive import find_first_match_naive
from project2.ops import OpCounter


def test_naive_counts_window_attempts_reads_and_comparisons_with_early_exit() -> None:
    text = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
        ],
        dtype=np.int8,
    )
    pattern = np.array([[1, 0]], dtype=np.int8)
    ops = OpCounter()

    match = find_first_match_naive(text, pattern, ops=ops)

    assert match == (1, 1)
    assert ops.window_attempts == 4
    assert ops.candidate_verifications == 4
    assert ops.cell_reads == 10
    assert ops.cell_comparisons == 5

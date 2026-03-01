from __future__ import annotations

import numpy as np

from project2.matchers.bm2d import find_first_match_bm2d
from project2.ops import OpCounter


def test_bm2d_counts_are_deterministic_on_a_tiny_case() -> None:
    text = np.array(
        [
            [1, 1],
            [1, 0],
            [0, 1],
        ],
        dtype=np.int8,
    )
    pattern = np.array([[1, 0], [0, 1]], dtype=np.int8)
    ops = OpCounter()

    match = find_first_match_bm2d(text, pattern, d=2, ops=ops)

    assert match == (1, 0)
    assert ops.cell_reads == 16
    assert ops.cell_comparisons == 4
    assert ops.window_attempts == 0
    assert ops.candidate_verifications == 1
    assert ops.dgram_build_ops == 8
    assert ops.dgram_probes == 2
    assert ops.table_lookups == 10
    assert ops.shifts == 2

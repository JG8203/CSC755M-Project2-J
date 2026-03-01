from __future__ import annotations

import numpy as np

from project2.ops import OpCounter, compare_values, read_cell


def validate_pattern(pattern: np.ndarray) -> None:
    if pattern.ndim != 2:
        raise ValueError("pattern must be a 2D array")
    if pattern.shape[0] == 0 or pattern.shape[1] == 0:
        raise ValueError("pattern must be non-empty")


def check_full_match(
    text: np.ndarray,
    pattern: np.ndarray,
    a: int,
    b: int,
    *,
    ops: OpCounter | None = None,
) -> bool:
    """Check a candidate match with explicit counted reads and comparisons."""

    if ops is not None:
        ops.candidate_verifications += 1

    h, w = pattern.shape
    if a < 0 or b < 0 or a + h > text.shape[0] or b + w > text.shape[1]:
        return False

    for row_offset in range(h):
        for col_offset in range(w):
            text_value = read_cell(text, a + row_offset, b + col_offset, ops=ops)
            pattern_value = read_cell(pattern, row_offset, col_offset, ops=ops)
            if not compare_values(text_value, pattern_value, ops=ops):
                return False

    return True

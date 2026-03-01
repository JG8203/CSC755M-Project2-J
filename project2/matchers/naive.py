from __future__ import annotations

import numpy as np

from project2.matchers.common import check_full_match, validate_pattern
from project2.ops import OpCounter


def find_first_match_naive(
    text: np.ndarray,
    pattern: np.ndarray,
    *,
    ops: OpCounter | None = None,
) -> tuple[int, int] | None:
    """Return the first exact match in row-major order, else ``None``."""

    validate_pattern(pattern)

    h, w = pattern.shape
    text_h, text_w = text.shape
    if h > text_h or w > text_w:
        return None

    for row in range(text_h - h + 1):
        for col in range(text_w - w + 1):
            if ops is not None:
                ops.window_attempts += 1
            if check_full_match(text, pattern, row, col, ops=ops):
                return (row, col)

    return None

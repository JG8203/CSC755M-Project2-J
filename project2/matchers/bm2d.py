from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from project2.matchers.common import check_full_match, validate_pattern
from project2.ops import (
    OpCounter,
    build_binary_dgram,
    roll_binary_dgram,
    table_get,
    table_set,
)


@dataclass(slots=True)
class _BM2DTables:
    d: int
    r: int
    D: list[int]
    M: list[int]
    N: list[int]


def find_first_match_bm2d(
    text: np.ndarray,
    pattern: np.ndarray,
    *,
    d: int | None = None,
    ops: OpCounter | None = None,
) -> tuple[int, int] | None:
    """Return the first exact match using a Tarhio-style d-gram filter."""

    validate_pattern(pattern)

    h, w = pattern.shape
    text_h, text_w = text.shape
    if h > text_h or w > text_w:
        return None

    if d is None:
        d = min(12, w)
    if d <= 0 or d > w:
        raise ValueError("d must satisfy 1 <= d <= pattern width")

    tables = _preprocess_pattern(pattern, d=d, ops=ops)
    max_top = text_h - h
    max_left = text_w - w
    best_match: tuple[int, int] | None = None

    for strip_left in range(0, max_left + 1, tables.r):
        probe_col = strip_left + tables.r - 1
        top = 0
        while top <= max_top:
            probe_row = top + h - 1
            probe = build_binary_dgram(text, probe_row, probe_col, tables.d, ops=ops)
            if ops is not None:
                ops.dgram_probes += 1

            occurrence = table_get(tables.M, probe, ops=ops)
            while occurrence != -1:
                candidate = (top, probe_col - occurrence)
                if 0 <= candidate[1] <= max_left and check_full_match(
                    text,
                    pattern,
                    candidate[0],
                    candidate[1],
                    ops=ops,
                ):
                    if best_match is None or candidate < best_match:
                        best_match = candidate
                occurrence = table_get(tables.N, occurrence, ops=ops)

            shift = table_get(tables.D, probe, ops=ops)
            if shift <= 0:
                shift = 1

            top += shift
            if ops is not None:
                ops.shifts += 1

    return best_match


def _preprocess_pattern(
    pattern: np.ndarray,
    *,
    d: int,
    ops: OpCounter | None = None,
) -> _BM2DTables:
    h, w = pattern.shape
    r = w - d + 1
    alphabet_size = 1 << d
    D = [h] * alphabet_size
    M = [-1] * alphabet_size
    N = [-1] * r

    for row in range(h):
        dgrams = [build_binary_dgram(pattern, row, 0, d, ops=ops)]
        for start in range(1, r):
            dgrams.append(roll_binary_dgram(pattern, row, start - 1, dgrams[-1], d, ops=ops))

        if row == h - 1:
            starts = range(r - 1, -1, -1)
        else:
            starts = range(r)

        for start in starts:
            dgram = dgrams[start]
            if row == h - 1:
                previous_head = table_get(M, dgram, ops=ops)
                table_set(N, start, previous_head, ops=ops)
                table_set(M, dgram, start, ops=ops)
            else:
                shift = h - 1 - row
                current = table_get(D, dgram, ops=ops)
                if shift < current:
                    table_set(D, dgram, shift, ops=ops)

    return _BM2DTables(d=d, r=r, D=D, M=M, N=N)

from __future__ import annotations

"""Operation-count helpers for the Project 2 matchers.

Counting model:
- Every matrix cell read increments ``cell_reads``.
- Every equality comparison increments ``cell_comparisons``.
- Preprocessing table accesses are included in ``table_lookups``.
- Initial d-gram construction charges one ``dgram_build_ops`` per appended bit.
- Rolling a binary d-gram from column ``j`` to ``j + 1`` charges:
  two cell reads (leaving and entering bits) and three build ops
  (remove high bit, shift left, append entering bit).
"""

from dataclasses import asdict, dataclass
from typing import MutableSequence

import numpy as np


@dataclass(slots=True)
class OpCounter:
    # data-level work
    cell_reads: int = 0
    cell_comparisons: int = 0

    # window/candidate-level work
    window_attempts: int = 0
    candidate_verifications: int = 0

    # bm2d-specific work
    dgram_build_ops: int = 0
    dgram_probes: int = 0
    table_lookups: int = 0
    shifts: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def read_cell(matrix: np.ndarray, row: int, col: int, ops: OpCounter | None = None) -> int:
    if ops is not None:
        ops.cell_reads += 1
    return int(matrix[row, col])


def compare_values(left: int, right: int, ops: OpCounter | None = None) -> bool:
    if ops is not None:
        ops.cell_comparisons += 1
    return left == right


def build_binary_dgram(
    matrix: np.ndarray,
    row: int,
    start_col: int,
    d: int,
    *,
    ops: OpCounter | None = None,
) -> int:
    value = 0
    for offset in range(d):
        bit = read_cell(matrix, row, start_col + offset, ops=ops)
        value = (value << 1) | bit
        if ops is not None:
            ops.dgram_build_ops += 1
    return value


def roll_binary_dgram(
    matrix: np.ndarray,
    row: int,
    previous_start_col: int,
    previous_value: int,
    d: int,
    *,
    ops: OpCounter | None = None,
) -> int:
    leaving_bit = read_cell(matrix, row, previous_start_col, ops=ops)
    entering_bit = read_cell(matrix, row, previous_start_col + d, ops=ops)
    if ops is not None:
        ops.dgram_build_ops += 3
    return ((previous_value - (leaving_bit << (d - 1))) << 1) | entering_bit


def table_get(table: MutableSequence[int], index: int, ops: OpCounter | None = None) -> int:
    if ops is not None:
        ops.table_lookups += 1
    return int(table[index])


def table_set(
    table: MutableSequence[int],
    index: int,
    value: int,
    ops: OpCounter | None = None,
) -> None:
    if ops is not None:
        ops.table_lookups += 1
    table[index] = int(value)

from __future__ import annotations

import numpy as np

from project2.ops import (
    OpCounter,
    build_binary_dgram,
    compare_values,
    read_cell,
    roll_binary_dgram,
    table_get,
    table_set,
)


def test_cell_read_and_comparison_are_counted() -> None:
    matrix = np.array([[1, 0], [0, 1]], dtype=np.int8)
    ops = OpCounter()

    left = read_cell(matrix, 0, 0, ops=ops)
    right = read_cell(matrix, 1, 1, ops=ops)
    assert compare_values(left, right, ops=ops) is True

    assert ops.cell_reads == 2
    assert ops.cell_comparisons == 1


def test_binary_dgram_build_and_roll_use_the_documented_cost_model() -> None:
    matrix = np.array([[1, 0, 1, 1]], dtype=np.int8)
    ops = OpCounter()

    initial = build_binary_dgram(matrix, 0, 0, 3, ops=ops)
    rolled = roll_binary_dgram(matrix, 0, 0, initial, 3, ops=ops)

    assert initial == 0b101
    assert rolled == 0b011
    assert ops.cell_reads == 5
    assert ops.dgram_build_ops == 6


def test_table_access_helpers_increment_lookups() -> None:
    ops = OpCounter()
    table = [-1, -1]

    table_set(table, 1, 7, ops=ops)
    assert table_get(table, 1, ops=ops) == 7
    assert ops.table_lookups == 2

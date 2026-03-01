from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project2.io import load_text_and_pattern


def _write_workbook(path: Path, frame: pd.DataFrame) -> None:
    frame.to_excel(path, index=False)


def test_load_text_and_pattern_drops_label_and_aligns_columns(tmp_path: Path) -> None:
    text_path = tmp_path / "text.xlsx"
    pattern_path = tmp_path / "pattern.xlsx"

    _write_workbook(text_path, pd.DataFrame({"b": [1, 0], "a": [0, 1]}))
    _write_workbook(pattern_path, pd.DataFrame({"a": [0], "b": [1], "RiskTaker ?": [1]}))

    text, pattern = load_text_and_pattern(str(text_path), str(pattern_path))

    assert text.dtype == np.int8
    assert pattern.dtype == np.int8
    assert text.tolist() == [[1, 0], [0, 1]]
    assert pattern.tolist() == [[1, 0]]


def test_load_text_and_pattern_rejects_column_mismatch(tmp_path: Path) -> None:
    text_path = tmp_path / "text.xlsx"
    pattern_path = tmp_path / "pattern.xlsx"

    _write_workbook(text_path, pd.DataFrame({"a": [1], "b": [0]}))
    _write_workbook(pattern_path, pd.DataFrame({"a": [1], "c": [0], "RiskTaker ?": [0]}))

    with pytest.raises(ValueError, match="Column mismatch"):
        load_text_and_pattern(str(text_path), str(pattern_path))


def test_load_text_and_pattern_rejects_non_binary_values(tmp_path: Path) -> None:
    text_path = tmp_path / "text.xlsx"
    pattern_path = tmp_path / "pattern.xlsx"

    _write_workbook(text_path, pd.DataFrame({"a": [1, 2], "b": [0, 1]}))
    _write_workbook(pattern_path, pd.DataFrame({"a": [1], "b": [0], "RiskTaker ?": [0]}))

    with pytest.raises(ValueError, match="binary 0/1"):
        load_text_and_pattern(str(text_path), str(pattern_path))

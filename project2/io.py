from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_text_and_pattern(
    text_path: str = "Project 2 dataset - binary.xlsx",
    pattern_path: str = "Project 2 dataset - risk taker tag.xlsx",
    label_col: str = "RiskTaker ?",
) -> tuple[np.ndarray, np.ndarray]:
    """Load the binary text and pattern matrices from the first workbook sheet."""

    text_df = _read_excel_frame(text_path)
    pattern_df = _read_excel_frame(pattern_path)

    if label_col in pattern_df.columns:
        pattern_df = pattern_df.drop(columns=[label_col])

    missing = [column for column in text_df.columns if column not in pattern_df.columns]
    extra = [column for column in pattern_df.columns if column not in text_df.columns]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing pattern columns: {missing}")
        if extra:
            details.append(f"unexpected pattern columns: {extra}")
        raise ValueError("Column mismatch between text and pattern: " + "; ".join(details))

    pattern_df = pattern_df.loc[:, list(text_df.columns)]

    text = _coerce_binary_frame(text_df, name="text")
    pattern = _coerce_binary_frame(pattern_df, name="pattern")
    return text, pattern


def _read_excel_frame(path: str) -> pd.DataFrame:
    resolved = _resolve_input_path(path)
    frame = pd.read_excel(resolved, sheet_name=0)
    frame = frame.rename(columns=lambda column: column.strip() if isinstance(column, str) else column)
    return _drop_empty_unnamed_columns(frame)


def _resolve_input_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate

    repo_candidate = Path(__file__).resolve().parents[1] / path
    if repo_candidate.exists():
        return repo_candidate

    return candidate


def _drop_empty_unnamed_columns(frame: pd.DataFrame) -> pd.DataFrame:
    keep_columns: list[object] = []
    for column in frame.columns:
        label = "" if column is None else str(column).strip()
        is_unnamed = label == "" or label.lower().startswith("unnamed:")
        if is_unnamed and frame[column].isna().all():
            continue
        keep_columns.append(column)
    return frame.loc[:, keep_columns].copy()


def _coerce_binary_frame(frame: pd.DataFrame, *, name: str) -> np.ndarray:
    try:
        numeric = frame.apply(pd.to_numeric, errors="raise")
    except Exception as exc:  # pragma: no cover - pandas raises several exception types here
        raise ValueError(f"{name} workbook contains non-numeric values") from exc

    if numeric.isna().any().any():
        raise ValueError(f"{name} workbook contains missing values")

    values = numeric.to_numpy()
    if not np.all((values == 0) | (values == 1)):
        raise ValueError(f"{name} workbook must contain only binary 0/1 values")

    return values.astype(np.int8, copy=False)

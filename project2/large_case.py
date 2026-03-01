from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project2.matchers.bm2d import find_first_match_bm2d
from project2.matchers.naive import find_first_match_naive
from project2.ops import OpCounter


DEFAULT_TARGET_BYTES = 100 * 1024 * 1024
DEFAULT_COLS = 1024
DEFAULT_PATTERN_HEIGHT = 256
DEFAULT_TAIL_MARGIN_ROWS = 128


@dataclass(slots=True)
class LargeCaseSpec:
    text_path: Path
    pattern_path: Path
    metadata_path: Path
    rows: int
    cols: int
    pattern_height: int
    match_row: int
    match_col: int
    file_bytes: int


def generate_large_case(
    output_dir: str | Path,
    *,
    target_bytes: int = DEFAULT_TARGET_BYTES,
    cols: int = DEFAULT_COLS,
    pattern_height: int = DEFAULT_PATTERN_HEIGHT,
    tail_margin_rows: int = DEFAULT_TAIL_MARGIN_ROWS,
) -> LargeCaseSpec:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if cols <= 0:
        raise ValueError("cols must be positive")
    if pattern_height <= 0:
        raise ValueError("pattern_height must be positive")
    if tail_margin_rows < 0:
        raise ValueError("tail_margin_rows must be non-negative")

    minimum_rows = pattern_height + tail_margin_rows + 1
    rows = max(minimum_rows, target_bytes // cols)
    if rows <= pattern_height:
        raise ValueError("target_bytes is too small for the requested shape")

    match_row = rows - pattern_height - tail_margin_rows
    match_row -= match_row % pattern_height
    if match_row < 0:
        raise ValueError("could not place the match near EOF with the requested parameters")

    text_path = output_path / "large_text.int8.bin"
    pattern_path = output_path / "large_pattern.npy"
    metadata_path = output_path / "large_case.json"

    pattern = np.ones((pattern_height, cols), dtype=np.int8)
    text = np.memmap(text_path, dtype=np.int8, mode="w+", shape=(rows, cols))
    text[:] = 0
    text[match_row : match_row + pattern_height, :] = pattern
    text.flush()
    del text

    np.save(pattern_path, pattern, allow_pickle=False)

    spec = LargeCaseSpec(
        text_path=text_path,
        pattern_path=pattern_path,
        metadata_path=metadata_path,
        rows=rows,
        cols=cols,
        pattern_height=pattern_height,
        match_row=match_row,
        match_col=0,
        file_bytes=text_path.stat().st_size,
    )
    metadata_path.write_text(
        json.dumps(
            {
                "text_path": str(text_path),
                "pattern_path": str(pattern_path),
                "rows": rows,
                "cols": cols,
                "pattern_height": pattern_height,
                "match_row": match_row,
                "match_col": 0,
                "file_bytes": spec.file_bytes,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return spec


def load_large_case(spec: LargeCaseSpec) -> tuple[np.memmap, np.ndarray]:
    text = np.memmap(spec.text_path, dtype=np.int8, mode="r", shape=(spec.rows, spec.cols))
    pattern = np.load(spec.pattern_path, allow_pickle=False)
    return text, pattern


def run_large_case(
    spec: LargeCaseSpec,
    *,
    algo: str,
    d: int | None = None,
) -> dict[str, object]:
    text, pattern = load_large_case(spec)
    try:
        ops = OpCounter()
        started_at = time.perf_counter()
        if algo == "naive":
            match = find_first_match_naive(text, pattern, ops=ops)
        elif algo == "bm2d":
            match = find_first_match_bm2d(text, pattern, d=d, ops=ops)
        else:
            raise ValueError(f"unsupported algorithm: {algo}")
        elapsed = time.perf_counter() - started_at
    finally:
        del text

    return {
        "algorithm": algo,
        "match": match,
        "runtime_seconds": elapsed,
        "ops": ops.as_dict(),
    }

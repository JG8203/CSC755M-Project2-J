from __future__ import annotations

from pathlib import Path

from project2.large_case import generate_large_case, run_large_case


def test_large_case_generator_places_first_match_near_tail(tmp_path: Path) -> None:
    spec = generate_large_case(
        tmp_path,
        target_bytes=64 * 16,
        cols=16,
        pattern_height=4,
        tail_margin_rows=2,
    )

    assert spec.file_bytes == spec.rows * spec.cols
    rows_after_match = spec.rows - (spec.match_row + spec.pattern_height)
    assert 0 <= rows_after_match <= 2 + spec.pattern_height

    naive = run_large_case(spec, algo="naive")
    bm2d = run_large_case(spec, algo="bm2d", d=4)

    assert naive["match"] == (spec.match_row, 0)
    assert bm2d["match"] == (spec.match_row, 0)

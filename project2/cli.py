from __future__ import annotations

import argparse
import time

from project2.io import load_text_and_pattern
from project2.large_case import (
    DEFAULT_COLS,
    DEFAULT_PATTERN_HEIGHT,
    DEFAULT_TARGET_BYTES,
    DEFAULT_TAIL_MARGIN_ROWS,
    generate_large_case,
    run_large_case,
)
from project2.matchers.bm2d import find_first_match_bm2d
from project2.matchers.naive import find_first_match_naive
from project2.ops import OpCounter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Binary 2D pattern matching CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run a matcher on the project datasets")
    run_parser.add_argument("--algo", choices=("naive", "bm2d"), required=True)
    run_parser.add_argument("--d", type=int, default=None, help="d-gram length for bm2d")
    run_parser.add_argument(
        "--text-path",
        default="Project 2 dataset - binary.xlsx",
        help="path to the text workbook",
    )
    run_parser.add_argument(
        "--pattern-path",
        default="Project 2 dataset - risk taker tag.xlsx",
        help="path to the pattern workbook",
    )

    large_parser = subparsers.add_parser(
        "large-case",
        help="generate a large raw binary case and run one or both matchers",
    )
    large_parser.add_argument("--algo", choices=("naive", "bm2d", "both"), default="both")
    large_parser.add_argument("--d", type=int, default=12, help="d-gram length for bm2d")
    large_parser.add_argument(
        "--output-dir",
        default="generated/large-case",
        help="directory for the generated large-case files",
    )
    large_parser.add_argument(
        "--target-bytes",
        type=int,
        default=DEFAULT_TARGET_BYTES,
        help="target size for the raw text file in bytes",
    )
    large_parser.add_argument(
        "--cols",
        type=int,
        default=DEFAULT_COLS,
        help="number of columns in the generated matrix",
    )
    large_parser.add_argument(
        "--pattern-height",
        type=int,
        default=DEFAULT_PATTERN_HEIGHT,
        help="height of the generated all-ones pattern",
    )
    large_parser.add_argument(
        "--tail-margin-rows",
        type=int,
        default=DEFAULT_TAIL_MARGIN_ROWS,
        help="how many rows remain after the pattern ends",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "large-case":
        spec = generate_large_case(
            args.output_dir,
            target_bytes=args.target_bytes,
            cols=args.cols,
            pattern_height=args.pattern_height,
            tail_margin_rows=args.tail_margin_rows,
        )
        print(f"LargeCaseText: {spec.text_path}")
        print(f"LargeCasePattern: {spec.pattern_path}")
        print(f"LargeCaseMetadata: {spec.metadata_path}")
        print(f"LargeCaseShape: ({spec.rows}, {spec.cols})")
        print(f"LargeCaseBytes: {spec.file_bytes}")
        print(f"ExpectedFirstMatch: ({spec.match_row}, {spec.match_col})")

        algos = ("naive", "bm2d") if args.algo == "both" else (args.algo,)
        for algo in algos:
            result = run_large_case(spec, algo=algo, d=args.d if algo == "bm2d" else None)
            print(f"Algorithm: {result['algorithm']}")
            print(f"Match: {result['match']}")
            print(f"RuntimeSeconds: {result['runtime_seconds']:.6f}")
            print("OperationCounts:")
            for key, value in result["ops"].items():
                print(f"  {key}: {value}")
        return 0

    if args.command != "run":
        parser.error(f"unsupported command: {args.command}")

    text, pattern = load_text_and_pattern(
        text_path=args.text_path,
        pattern_path=args.pattern_path,
    )

    ops = OpCounter()
    started_at = time.perf_counter()
    if args.algo == "naive":
        match = find_first_match_naive(text, pattern, ops=ops)
    else:
        match = find_first_match_bm2d(text, pattern, d=args.d, ops=ops)
    elapsed = time.perf_counter() - started_at

    print(f"Algorithm: {args.algo}")
    print(f"Match: {match}")
    print(f"RuntimeSeconds: {elapsed:.6f}")
    print("OperationCounts:")
    for key, value in ops.as_dict().items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

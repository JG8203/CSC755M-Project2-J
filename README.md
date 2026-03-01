# Project 2: 2D Binary Pattern Matching

This repository compares two exact 2D pattern matchers on binary matrices using an explicit operation-count model rather than wall-clock time:

- Naive 2D sliding-window exact match
- Tarhio-style 2D Boyer-Moore/Horspool filter (`bm2d`)

Both matchers return the first match in row-major order or `None` if no match exists.

## Setup

This project uses Poetry. Context7 was used to confirm the current Poetry dependency-group syntax, so dev tools live under `[tool.poetry.group.dev.dependencies]`.

```bash
poetry install
```

## Run

```bash
poetry run python -m project2.cli run --algo naive
poetry run python -m project2.cli run --algo bm2d --d 12
```

The CLI prints:

- the selected algorithm
- the match `(row, col)` or `None`
- runtime in seconds
- all operation counters

## Operation Model

`project2/ops.py` defines the shared counting model.

- `cell_reads`: incremented for every text or pattern cell access
- `cell_comparisons`: incremented for every equality test
- `window_attempts`: naive top-left windows considered
- `candidate_verifications`: calls to the full exact-check routine
- `dgram_build_ops`: binary d-gram build or roll operations
- `dgram_probes`: text d-grams probed during BM2D search
- `table_lookups`: accesses to the BM2D `D`, `M`, and `N` tables
- `shifts`: BM2D shift applications

The d-gram model is explicit and testable:

- initial length-`d` build: `d` cell reads and `d` build ops
- rolling update: 2 cell reads and 3 build ops

## Data Loading

`project2/io.py` loads the first sheet from each workbook. Context7 was used to confirm that `pandas.read_excel(..., sheet_name=0)` returns the first sheet and that engine selection can be left to pandas auto-detection for `.xlsx` inputs.

The loader:

- drops the `RiskTaker ?` label column from the pattern workbook
- drops empty trailing unnamed columns
- reorders the pattern columns to match the text columns
- raises `ValueError` on missing/extra columns or non-binary values
- returns `np.int8` arrays

## Test

```bash
poetry run pytest -q
```

The test suite covers:

- operation counter helpers
- workbook loading and validation
- naive correctness and exact small-case counts
- BM2D correctness and exact small-case counts
- randomized equivalence between both algorithms
- end-to-end validation on the provided Excel datasets
- a generated raw-binary large-case integration test

## Large Synthetic Case

To generate and run a roughly 100 MiB raw `int8` file containing only `0` and `1`
values, with the first full match near EOF:

```bash
poetry run python -m project2.cli large-case --algo both
```

This writes:

- `generated/large-case/large_text.int8.bin`
- `generated/large-case/large_pattern.npy`
- `generated/large-case/large_case.json`

The generator uses a single-column window layout in row-major terms by setting the
pattern width equal to the text width, so the first match can be placed near EOF
without making the naive baseline impractically slow.

## Slides

The Beamer deck is at `slides/project2_slides.tex`.

Compile with either:

```bash
pdflatex slides/project2_slides.tex
```

or

```bash
latexmk -pdf slides/project2_slides.tex
```

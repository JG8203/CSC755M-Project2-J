# Project 2 — 2D Pattern Matching (Binary Survey) — Codex Spec (TDD, Ops-Count Focus)
**Primary purpose:** Compare algorithms by **number of operations** (NOT runtime).  
Implement and verify correctness + operation counters for:

1) **Naive 2D sliding-window exact match** (baseline)  
2) **2D Boyer–Moore-style matcher** (Tarhio / 2D BMH variant; d-gram probe + vertical shifts)

**Hard requirements**
- Python (preferred)
- Return **first match only** (row-major: top→bottom, left→right). If not found: return `None`.
- `.xlsx` files are assumed to be in the same directory as the code.
- Work in **pairs (duos)** (context only; code doesn’t need to enforce it).
- Use **Poetry** (`pyproject.toml`) for dependency management.
- Use **Context7** whenever you need “latest docs” (pandas/openpyxl/pytest/poetry config, etc.).  
  - If any API usage is uncertain, **look it up via Context7** before finalizing code or tests.

---

## Data Files (repo root)
- `Project 2 dataset - binary.xlsx`  → TEXT matrix **T** (larger 2D array)
- `Project 2 dataset - risk taker tag.xlsx` → PATTERN matrix **P** after dropping label column

Pattern file contains a label column named exactly: `RiskTaker ?` → **drop it**.

### Problem definition
Treat each dataset as a 2D matrix of integers (0/1).

Find `(row, col)` such that:
`T[row:row+h, col:col+w] == P` exactly (element-wise).

Return the **first** match in row-major scan order.

---

## Repo Layout (recommended)
```

project2/
**init**.py
io.py
ops.py                 # operation counter model + helpers
matchers/
**init**.py
naive.py
bm2d.py
cli.py
slides/
project2_slides.tex    # LaTeX Beamer deck
tests/
test_ops_model.py
test_io.py
test_naive_correctness.py
test_naive_ops.py
test_bm2d_small_correctness.py
test_bm2d_ops_small.py
test_randomized_equivalence.py
test_e2e_datasets.py
pyproject.toml
README.md

````

---

## Dependency Management (Poetry)
Use Poetry with a `pyproject.toml` that includes:
- `python` (>=3.10 or >=3.11 recommended)
- `numpy`, `pandas`, `openpyxl`, `pytest`

Also include dev tools (optional but recommended):
- `ruff`, `mypy`

**Commands**
- Install: `poetry install`
- Test: `poetry run pytest -q`
- Run: `poetry run python -m project2.cli run --algo naive`

> Use Context7 to confirm the most current recommended Poetry pyproject structure and dependency group syntax (e.g., `[tool.poetry.group.dev.dependencies]`).

---

## Operation Counting Model (Core Requirement)
We are measuring **operation counts**, not runtime.

### Define a strict, explicit “operation” model
Create `project2/ops.py` with:

```python
from dataclasses import dataclass

@dataclass
class OpCounter:
    # data-level work
    cell_reads: int = 0           # reading a matrix cell value
    cell_comparisons: int = 0     # comparing two cell values

    # window/candidate-level work
    window_attempts: int = 0      # naive windows tried (top-left positions)
    candidate_verifications: int = 0  # full verification calls (bm2d or naive, if separated)

    # bm2d-specific work
    dgram_build_ops: int = 0      # building/rolling d-grams (bit ops / arithmetic)
    dgram_probes: int = 0         # number of probe d-grams read from text
    table_lookups: int = 0        # D/M/N table accesses
    shifts: int = 0               # shift steps applied (count each shift application as 1)
````

### Counting rules (must be consistent and testable)

Implement matrix access wrappers to ensure counting is consistent:

* Every time you read `text[i, j]` or `pattern[i, j]`, increment `cell_reads`.
* Every element equality check increments `cell_comparisons` (whether match or mismatch).
* For the naive approach:

  * Each top-left window considered increments `window_attempts`.
* For verification:

  * Each call to `check_full_match(...)` increments `candidate_verifications` by 1.
* For BM2D:

  * Each time you form a d-gram from the text increments `dgram_probes` by 1.
  * Each time you update/roll a d-gram value increments `dgram_build_ops` (define precisely; see below).
  * Each access to `D[x]`, `M[x]`, `N[k]` increments `table_lookups`.
  * Each vertical shift application increments `shifts` by 1 (not by distance).

**Important:** Do NOT use vectorized `numpy` equality for matching if you need exact operation counts. Use explicit loops with early exit.

### d-gram encoding (binary)

Use base-2 integer encoding for a length-`d` slice:

* Build initial d-gram for a row slice: count build ops as:

  * For each element included: 1 read + 1 build-op (shift/add)
* For rolling update from position `j` to `j+1`:

  * Define a rolling update formula; count:

    * reads for entering/leaving bits
    * arithmetic/bit ops as `dgram_build_ops += K` (choose a simple constant model, e.g. 2–4 ops per roll)
      Document this model in `ops.py` docstring and enforce via tests.

---

## I/O Requirements (`project2/io.py`)

Implement:

```python
def load_text_and_pattern(
    text_path: str = "Project 2 dataset - binary.xlsx",
    pattern_path: str = "Project 2 dataset - risk taker tag.xlsx",
    label_col: str = "RiskTaker ?",
) -> tuple[np.ndarray, np.ndarray]:
    ...
```

Rules:

1. Read both xlsx (first sheet).
2. Drop `label_col` from the pattern file if present.
3. Align columns:

   * Pattern must use the **same column order as the text**.
   * If columns mismatch or missing: raise `ValueError` with helpful message.
4. Convert to `np.ndarray` of ints (`np.int8`).
5. Validate values are 0/1 (or safely coercible). Else raise.

> Use Context7 to confirm current `pandas.read_excel` / openpyxl behavior if anything is unclear.

---

## Matching APIs

### Naive matcher (`project2/matchers/naive.py`)

```python
def find_first_match_naive(
    text: np.ndarray,
    pattern: np.ndarray,
    *,
    ops: OpCounter | None = None,
) -> tuple[int, int] | None:
    """Return (row, col) of the first exact match, else None."""
```

Naive algorithm:

* For each `(a,b)` top-left window in row-major order:

  * `ops.window_attempts += 1`
  * verify match with `check_full_match(text, pattern, a, b, ops=ops)`
* Return immediately on first match, else None.

Edge cases:

* If pattern larger than text: return None
* Empty pattern: raise ValueError

### Shared verification (`check_full_match`)

Put in `project2/matchers/__init__.py` or `project2/matchers/common.py`:

```python
def check_full_match(
    text: np.ndarray,
    pattern: np.ndarray,
    a: int,
    b: int,
    *,
    ops: OpCounter | None = None,
) -> bool:
    """Exact check with early exit; updates op counters."""
```

Must:

* `ops.candidate_verifications += 1` per call
* For each cell:

  * increment reads and comparisons explicitly
* early-exit on mismatch

---

## 2D BM2D (Tarhio / 2D BMH variant) (`project2/matchers/bm2d.py`)

API:

```python
def find_first_match_bm2d(
    text: np.ndarray,
    pattern: np.ndarray,
    *,
    d: int | None = None,
    ops: OpCounter | None = None,
) -> tuple[int, int] | None:
    """Return first match, else None."""
```

Parameter choice:

* `d = min(12, w)` if not provided (binary alphabet; keep `2**d` manageable)
* `r = w - d + 1`

### Preprocessing (must count operations where relevant)

Build:

* `D` shift table (size `2**d`, default `h`)
* `M` and `N` linked-list structures for occurrences of d-grams in the pattern’s last row

Count:

* d-gram construction/rolling as `dgram_build_ops`
* table accesses as `table_lookups`
  (You may choose to count preprocessing ops separately or include them; if separate, create `OpCounter.preprocess_*` fields or keep a second counter. Decide and document clearly.)

### Search loop

* Probe d-grams in the aligned last row position within each strip
* For each probe:

  * `ops.dgram_probes += 1`
  * Lookup `D[x]`, `M[x]` (increment `table_lookups`)
  * For each candidate occurrence:

    * compute `(a,b)` and call `check_full_match(...)`
  * Apply vertical shift:

    * `ops.shifts += 1`

Termination must be safe (no infinite loops):

* If `D[x] == 0`, force shift of at least 1 row, still count 1 shift application.

### First match guarantee

Even if BM2D’s internal scan order is different, you MUST still return the **first match in row-major order** overall.
Implement this as:

* Track best match found so far `(best_a, best_b)`
* Continue scanning until you can prove no earlier row-major match could appear (hard), OR simpler:

  * Option A (recommended for correctness): **BM2D as a filter** that returns candidates; push candidates into a structure, but ultimately enforce row-major by:

    * only accept a match if it is the earliest seen AND ensure scan order covers row-major naturally.
  * Option B (simpler): change BM2D scan order to row-major windows while using BM2D shifts within each row-block.

**Pragmatic approach for this class project:**

* If the datasets guarantee pattern width equals text width (so only col=0 is possible), “first match” reduces to minimal row index. In that case BM2D vertical scan naturally finds earliest row if you scan from top downward.
* Still keep implementation general, but you may document that the real dataset likely matches at col=0.

---

## CLI (`project2/cli.py`)

Commands:

```bash
poetry run python -m project2.cli run --algo naive
poetry run python -m project2.cli run --algo bm2d --d 12
```

CLI output must include:

* Match: `(row, col)` or `None`
* Operation counts (pretty-printed):

  * `cell_reads`, `cell_comparisons`, `window_attempts`, `candidate_verifications`, etc.
* (Optional) runtime may be printed but is NOT the evaluation focus.

---

## TDD Plan (Mandatory)

### Tests must validate BOTH correctness and operation counts on small inputs.

1. `test_ops_model.py`

* Verify wrappers increment counters exactly as specified.
* Verify d-gram build/roll increments match the defined model.

2. `test_io.py`

* Drops `RiskTaker ?`
* Aligns columns
* Raises helpful errors on mismatch
* Values are 0/1

3. `test_naive_correctness.py`

* Known match
* No match
* Multiple matches → returns first row-major

4. `test_naive_ops.py`

* Construct tiny matrices where you can compute exact expected counts:

  * window_attempts
  * candidate_verifications
  * cell_reads / cell_comparisons (including early exits)

5. `test_bm2d_small_correctness.py`

* Tiny hand-constructed examples, assert bm2d == naive

6. `test_bm2d_ops_small.py`

* For a tiny case, assert bm2d counters are deterministic and match expected values
  (keep it small so counting is tractable)

7. `test_randomized_equivalence.py`

* Fixed RNG seed, multiple trials:

  * embed pattern, compare outputs (bm2d == naive)
  * no-embed cases

8. `test_e2e_datasets.py`

* Load the provided `.xlsx`
* Use naive once to define expected answer
* Ensure bm2d returns the same

---

## Slides (LaTeX Beamer) — `slides/project2_slides.tex`

Use LaTeX (Beamer). Include math and a results table.

Deck outline (~10–14 frames):

1. Title / members
2. Problem definition (2D exact match)
3. Data representation (binary matrices)
4. Naive algorithm (pseudocode + complexity)
5. Operation-count model (define what we count)
6. BM2D overview (d-grams + shift intuition)
7. Preprocessing structures (D, M, N)
8. Search loop (probe → candidates → shift)
9. Correctness strategy (first match only)
10. Experimental setup (same op model, same data)
11. Results (table of op counts)
12. Discussion: where BM2D saves ops
13. Limitations / future work
14. Conclusion

Include equations like:

* naive comparisons worst-case: `O((H-h+1)(W-w+1)hw)`
* BM2D expected reductions via shifts (qualitative)

---

## README Expectations

* How to install/run with Poetry
* How operation counting works (explicit definitions)
* How to reproduce results and generate the LaTeX PDF:

  * `pdflatex` or `latexmk` instructions (optional)
* Mention that Context7 was used to confirm up-to-date docs for any uncertain APIs/config.

---

## Context7 Requirement

Whenever there is uncertainty about:

* Poetry `pyproject.toml` format or dependency groups
* pandas/openpyxl reading details
* pytest behaviors or parameterization patterns

**Use Context7 to fetch latest docs** and implement accordingly.
Document any key doc findings briefly in code comments or README.


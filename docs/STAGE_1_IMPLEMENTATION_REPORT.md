# Hybrid Miner — Stage 1 Implementation & Benchmark Report

**Branch:** `feature/deeper-pattern-discovery` (branched from `f4a15d4`)  
**Pinned Runtime Verified:** `PeTTa` (`ebdb51168135f7fdf68c59acf7521a1b85c19ba0`) + `./hyperon-miner` (`e955479bca1603597529d175cc22ac1583c67e15`)  
**Environment:** Linux `x86_64`, Python `3.14.4`, `SWI-Prolog 11.0.0`, `pydantic 2.14.4`, `scipy 1.18.1`, `pytest 9.1.1`

---

## 1. Status Classification

### Implemented and Verified
- **Depth 1–3 Cumulative Discovery (`petta_runner.py`, `admitted_support.py`, `mining/__main__.py`, `build_pattern_records.py`):**
  - Backward-compatible default `max_depth=0` preserves the exact pinned depth-0 baseline (2-clause patterns).
  - `max_depth >= 1` (verified for depths `1, 2, 3`) extracts 1-clause `CandidatePattern` seeds alongside depth-0 patterns from upstream `hyperon-miner`, iteratively expands canonical frontier patterns with linked seeds using upstream variable-linkage semantics, deduplicates canonical forms before PeTTa evaluation, and verifies exact PeTTa `match &db` support `>= min_support`.
  - Records `generator_history` progression on `PatternRecord` (`hyperon-miner:depth-zero`, `hyperon-miner:depth-1`, ...).
  - Verified by unit tests and real PeTTa end-to-end integration tests across `max_depth` `0..3` through `PatternRecord` output.
- **Scalable Deterministic Canonicalization (`canonicalize_patterns.py`, `exact_matches.py`):**
  - Replaced $O(k!)$ `permutations(clauses)` (capped at 6 clauses) with `canonicalize_clauses` using prefix-monotonic branch-and-bound over alpha-normalized clauses with duplicate-clause and private-variable symmetry pruning.
  - Preserves exact 100% compatibility with existing `k <= 6` canonical forms while handling `> 6` clauses (tested up to 20 clauses).
  - Removed the 6-clause restriction in `exact_matches.py:_pattern_clauses`.
- **Per-Binding Cross-Document Exclusion (`exact_matches.py`):**
  - Added `_CrossDocumentBinding(ValueError)` and handled it alongside `_ReusedGroundFact` inside `recover_exact_matches`'s per-binding loop.
  - Valid intra-document bindings now survive independently when a pattern also yields cross-document bindings, with each excluded binding and reason recorded in `excluded_bindings`.
  - Verified in unit tests and real PeTTa provisional-relation integration tests.
- **Search Budgets, Cancellation, and Execution Summaries (`petta_runner.py`, `admitted_support.py`, `mining/__main__.py`):**
  - Added `DiscoveryConfig` (`min_support`, `max_depth`, `max_candidates`, `time_budget_seconds`, `max_memory_mb`) and `DiscoverySummary` (`completed`, `stopped_reason`, `depth_reached`, candidate/rejection/budget counts, `elapsed_seconds`, `peak_rss_mb`, `notes`).
  - Added `subprocess.Popen`-based `_run_petta_script` supporting `cancel_event` termination, wall-clock `time_budget_seconds`, SWI-Prolog `--stack_limit`, Python RSS monitoring, and empty-input fast path.
  - Exposed CLI options `--max-depth`, `--max-candidates`, `--time-budget-seconds`, `--max-memory-mb`, and `--summary-output` on both mining CLIs.

### Implemented but Not Fully Integration-Tested
- **Python RSS memory budget exceedance (`max_memory_mb`):** Tested in unit tests (monkeypatching `_current_rss_mb`) and CLI option wiring (`--max-memory-mb 1024`), not triggered via forced OOM inside a live SWI-Prolog subprocess integration test.
- **7+ clause real PeTTa end-to-end discovery (`max_depth >= 5`):** Canonicalization and deduplication at 7+ clauses are unit-tested (`test_mining_canonicalization.py`, `test_petta_runner.py`); real PeTTa integration tests exercised depths `0..3` (up to 5 clauses).

### Not Implemented (Out of Stage 1 Scope)
- Stage 2–4 capabilities: SVM/STLM search controllers, cheap-feature expansion beyond structural counts, LLM semantic extraction, Transformer symbolic-head integration, randomized causal evaluation, pattern usefulness scoring, pattern-library promotion/indexing, and predicate invention.
- PeTTa-side pruning of degenerate self-joins (`(Agent $v0 $v1) (Agent $v0 $v2)`) prior to `exact_matches.py` (`distinct-ground-facts-v1`).

### Blocked by External Tooling / Environment
- **`ruff`, `black`, `mypy`:** Not installed in `/usr/bin/python3` in this workspace environment, so CI lint/formatting/strict-type checks could not be executed locally.
- **Unpinned sibling checkouts (`../PeTTa` at `ee5cacb6`, `../hyperon-miner` at `69e447fb`):** Incompatible with pinned `common-utils.metta` (`setInsert` type conflict). Real integration tests require the pinned `PeTTa` (`ebdb51168135f7fdf68c59acf7521a1b85c19ba0`) and initialized `./hyperon-miner` submodule (`e955479bca1603597529d175cc22ac1583c67e15`).

---

## 2. Depth Semantics

In upstream `hyperon-miner`:
- `candidate-pattern-miner` discovers 1-clause atomic seeds.
- Conjunction expansion depth `d` applies `d + 1` expansion steps (`d=0 -> 2 clauses`, `d=1 -> 3 clauses`, `d=2 -> 4 clauses`, `d=3 -> 5 clauses`), and upstream `do-conjunct` returns only the terminal level `d + 2`.

In Hybrid Miner Stage 1:
- `max_depth = 0` (default) executes the exact pinned upstream depth-0 call (`2`-clause patterns).
- `max_depth = d` (`d >= 1`) mines **cumulatively** across depths `0..d`, returning all supported patterns from `2` up to `d + 2` clauses (`d=1`: 2–3 clauses; `d=2`: 2–4 clauses; `d=3`: 2–5 clauses).

---

## 3. Reproducible Benchmark Results

**Benchmark command:**
```sh
PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src \
  python3 benchmarks/stage1_benchmark.py --docs 4 --min-support 2 --output-json docs/stage1_benchmark_results.json
```

**Dataset & methodology:**
- 4 synthetic `SemanticDocument` records (`20` ground facts total: `Event`, `Agent`, `Person`, `Theme`, `Item` per document; `min_support = 2`).
- Measured end-to-end across `mine_admitted_support`, `recover_exact_matches`, and `build_pattern_records`, verifying every `PatternRecord` against `distinct-ground-facts-v1` and source provenance.

### Depth Comparison (`docs = 4`, `facts = 20`, `min_support = 2`)

| Depth | Max Clauses | Candidates Evaluated | Unique PeTTa Patterns | Exact Accepted | Exact Rejected (Self-Joins) | Records Built | Mine Time (s) | Exact Time (s) | Total Time (s) | Python Traced Peak (MiB) | Process RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | 2 | 9 | 9 | 5 | 4 | 5 | 3.614 | 0.341 | 3.983 | 0.856 | 38.09 |
| `1` | 3 | 191 | 32 | 10 | 22 | 10 | 4.401 | 0.350 | 4.784 | 2.369 | 42.24 |
| `2` | 4 | 862 | 102 | 13 | 89 | 13 | 7.341 | 0.526 | 7.910 | 4.341 | 49.20 |
| `3` | 5 | 3563 | 318 | 14 | 304 | 14 | 16.993 | 0.808 | 17.841 | 7.080 | 54.93 |

*Observation:* PeTTa-level raw pattern counts grow from `9 -> 32 -> 102 -> 318` due to repeated-predicate self-join combinations (e.g. `(Agent $v0 $v1) (Agent $v0 $v2)`), which `exact_matches.py` deterministically filters out under `distinct-ground-facts-v1` (`14` non-degenerate multi-clause `PatternRecord`s at depth 3).

### Budget Controls (`max_depth = 3` on same corpus)

| Scenario | Completed | Stopped Reason | Depth Reached | Candidates Generated | Unique Patterns | Skipped Budget | Frontier Not Expanded | Elapsed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `max_candidates=20` | `False` | `candidate_budget_exceeded` | `1` | `20` | `12` | `1` | `9` | `3.381` |
| `time_budget_seconds=0.5` | `False` | `time_budget_exceeded` | `0` | `0` | `0` | `0` | `0` | `0.513` |

### Canonicalization Scaling (Chain `(Link@bench-v1 $v_i $v_{i+1})`, forward vs reversed)

| Clauses | 2 | 4 | 6 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| Time (ms) | 0.241 | 0.183 | 0.445 | 0.880 | 48.592 | 2.530 |

---

## 4. Test Commands

```sh
# Unit suite (185 tests)
PYTHONPATH=src python3 -m pytest tests/unit -v

# Real PeTTa + Hyperon Miner integration suite (23 tests)
PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 -m pytest tests/integration -v

# Stage 1 reproducible benchmark
PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 benchmarks/stage1_benchmark.py --docs 4 --min-support 2
```

# Stage 1 Implementation Progress — Deeper and Scalable Pattern Discovery

## Checklist

- [x] Git configuration and feature branch verified.
- [x] M1 — Depth 1–3 discovery.
- [x] M2 — Canonicalization and duplicate handling.
- [x] M3 — Binding and provenance correctness.
- [x] M4 — Search budgets and scalability.
- [x] M5 — Benchmark and documentation.

---

## Git & Runtime Environment Baseline

- **Repository root:** `/home/hope/Projects/hybrid-miner`
- **Remotes:**
  - `origin`: `https://github.com/Tesfalegnp/hybrid-miner.git`
  - `upstream`: `https://github.com/iCog-Labs-Dev/hybrid-miner.git`
- **Baseline commit:** `f4a15d4a2cc9e205fbd5774a2d13b821ce7ff277` (`origin/main` == `upstream/main` == `HEAD`, tag `v0.1.1`)
- **Active branch:** `feature/deeper-pattern-discovery` (branched from `f4a15d4`; untouched untracked `HYBRID_MINER_IMPLEMENTATION_AND_TEST_AUDIT.md` preserved)
- **Submodule `./hyperon-miner`:** initialized at pinned commit `e955479bca1603597529d175cc22ac1583c67e15`
- **Pinned PeTTa checkout:** verified at `ebdb51168135f7fdf68c59acf7521a1b85c19ba0` (isolated clone `/tmp/petta-pinned` from `../PeTTa` without mutating `../PeTTa`)
- **Baseline tests:**
  - Unit suite (`PYTHONPATH=src python3 -m pytest tests/unit -v`): **152 passed**
  - Integration suite (`PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 -m pytest tests/integration -v`): **19 passed**
  - Note: `ruff`, `black`, `mypy` are not installed in `/usr/bin/python3`; sibling `../PeTTa` (`ee5cacb6`) + `../hyperon-miner` (`69e447fb`) were not used for integration runs because a pinned `ebdb5116` checkout in `/tmp/petta-pinned` + initialized `./hyperon-miner` (`e955479b`) reproduced the CI runtime environment cleanly.

---

## M1 — Depth 1–3 Discovery

- **Objective:** Implement and verify multi-clause pattern discovery (`depth 1–3`) while preserving depth-0 backward compatibility, deterministic behavior, support accounting, and downstream `PatternRecord` provenance.
- **Existing implementation discovered:**
  - `src/hybrid_miner/mining/petta_runner.py` hardcoded `!(pattern-miner &res &db $x {min_support} 0 none none none True)` at depth `0`, producing only 2-clause patterns.
  - Upstream `hyperon-miner` (`experiments/frequent-pattern-miner/conjunction-expansion.metta`) defines `depth = d` as `d + 1` conjunction expansion steps from 1-clause `CandidatePattern` seeds (`d=0 -> 2 clauses`, `d=1 -> 3 clauses`, `d=2 -> 4 clauses`, `d=3 -> 5 clauses`). However, upstream `do-conjunct` discards intermediate depths and blows up combinatorially inside interpreted MeTTa at `depth >= 2` (32.3s on 4 unary predicates at depth 2; timeouts on 5 predicates).
  - `src/hybrid_miner/mining/build_pattern_records.py` hardcoded `generator_history=("hyperon-miner:depth-zero",)`.
- **Identified gap:**
  - `mine_support`, `mine_admitted_support`, and both mining CLIs lacked `max_depth` configuration.
  - Direct upstream `pattern-miner ... <depth> ... True` invocation could not preserve cumulative patterns across depths `0..d` or scale practically to depth 2–3.
- **Technical approach:**
  - Kept `max_depth = 0` as the backward-compatible default running the exact depth-0 baseline script (`_runner_source`).
  - For `max_depth >= 1`, extracted 1-clause `CandidatePattern` seeds (`SeedPattern`) alongside depth-0 patterns in a single upstream `pattern-miner` call, then iteratively expanded canonical frontier patterns (`_expand_frontier`) using upstream variable-linkage semantics (at least one shared variable, fresh unlinked variables, duplicate-clause filtering), canonicalized and deduplicated candidates in Python before batch support evaluation in PeTTa (`_evaluate_candidate_supports` via `!(match &db <pattern> 1)`).
  - Updated `build_pattern_records.py` to record `generator_history` steps `("hyperon-miner:depth-zero", ..., f"hyperon-miner:depth-{d}")` while keeping depth-0 output identical.
- **Files modified:**
  - `src/hybrid_miner/mining/petta_runner.py`
  - `src/hybrid_miner/mining/__main__.py`
  - `src/hybrid_miner/mining/admitted_support.py`
  - `src/hybrid_miner/mining/build_pattern_records.py`
  - `tests/unit/test_petta_runner.py`
  - `tests/unit/test_admitted_support.py`
  - `tests/integration/test_raw_graph_mining.py`
  - `tests/integration/test_petta_runtime.py`
- **Tests added & results:**
  - Unit tests (`PYTHONPATH=src python3 -m pytest tests/unit -v`): **159 passed** (7 new M1 unit tests in `test_petta_runner.py` and `test_admitted_support.py`).
  - Integration tests (`PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 -m pytest tests/integration/test_raw_graph_mining.py tests/integration/test_petta_runtime.py -k "depth_one or test_real_raw_graph_cli" -v`): **3 passed** in 52.69s (real PeTTa depths 0–3 discovery + `recover_exact_matches` + `build_pattern_records`).
- **Known limitations:**
  - `canonicalize_patterns.py` still uses `O(k!)` permutations capped at 6 clauses (addressed in M2).
  - Self-join candidates (`(Agent $v0 $v1) (Agent $v0 $v2)`) are still evaluated at PeTTa match level and filtered downstream by `distinct-ground-facts-v1` in `exact_matches.py`.
- **Acceptance criteria status:** Met for M1.

---

## M2 — Canonicalization and Duplicate Handling

- **Objective:** Replace factorial $O(k!)$ permutation canonicalization capped at 6 clauses with a scalable, deterministic, order-invariant canonicalization strategy integrated into deeper discovery.
- **Existing implementation discovered:**
  - `src/hybrid_miner/mining/canonicalize_patterns.py` enumerated all `itertools.permutations(clauses)` (`k!`), capped at `_MAX_COMMUTATIVE_CLAUSES = 6`, taking ~37 ms for a single 6-clause pattern and raising `ValueError` at `k >= 7`.
  - `src/hybrid_miner/mining/exact_matches.py` (`_pattern_clauses`) also rejected `len(clauses) > 6`.
- **Identified gap:**
  - Deeper pattern discovery (`depth > 4`, or any `> 6` clause conjunction) failed, and even at 5–6 clauses factorial permutation enumeration caused heavy Python CPU overhead during frontier expansion.
- **Technical approach:**
  - Replaced brute-force `permutations(clauses)` in `canonicalize_patterns.py` with `canonicalize_clauses(clauses)` implementing prefix-monotonic branch-and-bound over alpha-normalized clause extensions plus exact duplicate-clause and private-variable symmetry pruning.
  - Preserved 100% output equivalence with the existing `k <= 6` canonical forms (verified on 500 random patterns for `k = 1..6`) while scaling to 7–20+ clauses in milliseconds (e.g., 10-clause chain ~2 ms, 12-clause star ~8 ms, 20-clause chain ~42 ms, `k=6` ~0.36 ms vs ~37 ms previously).
  - Removed the `len(clauses) > 6` cap in `exact_matches.py:_pattern_clauses`.
  - Integrated `canonicalize_clauses` directly into `petta_runner.py:_expand_frontier` (avoiding re-parsing rendered strings) and added cross-depth `seen_candidates` deduplication in `mine_support`.
- **Files modified:**
  - `src/hybrid_miner/mining/canonicalize_patterns.py`
  - `src/hybrid_miner/mining/exact_matches.py`
  - `src/hybrid_miner/mining/petta_runner.py`
  - `tests/unit/test_mining_canonicalization.py`
  - `tests/unit/test_petta_runner.py`
- **Tests added & results:**
  - Unit tests (`PYTHONPATH=src python3 -m pytest tests/unit -v`): **164 passed** (including repeated-variable, multi-clause shared-variable, `>6`-clause chain/star/multi-predicate, and 7-clause discovery deduplication tests).
  - Integration check (`PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 -m pytest tests/integration/test_petta_runtime.py -k "depth_one_to_three" -v`): **1 passed** in 35.48s.
- **Known limitations:**
  - Worst-case adversarial graphs with very high symmetry and many non-private intertwined ties can still branch, though exact symmetry pruning handles stars, chains, cycles, and disconnected components cleanly.
- **Acceptance criteria status:** Met for M2.

---

## M3 — Binding and Provenance Correctness

- **Objective:** Fix the mixed intra-document/cross-document binding bug so invalid cross-document bindings are excluded individually without discarding valid intra-document bindings or breaking document-isolation provenance rules.
- **Existing implementation discovered:**
  - `src/hybrid_miner/mining/exact_matches.py` (`_linked_binding`, line 449) raised a plain `ValueError("one binding crosses source documents")`, while `recover_exact_matches` (line 653) only caught `_ReusedGroundFact` in the per-binding loop, letting `ValueError` abort the entire pattern and discard all valid intra-document bindings.
- **Identified gap:**
  - Any pattern yielding both valid intra-document bindings and cross-document bindings (such as shared-relation provisional patterns or disconnected multi-clause conjunctions) was rejected wholesale instead of excluding only the cross-document bindings.
  - Missing evidence or missing document keys inside `_linked_binding` raised raw `KeyError` rather than explicit `ValueError`.
- **Technical approach:**
  - Added `_CrossDocumentBinding(ValueError)` in `exact_matches.py` and raised it specifically when `len(identities) > 1` in `_linked_binding`.
  - Added explicit `ValueError` checks in `_linked_binding` for missing supporting evidence or unknown source document identities.
  - Updated `recover_exact_matches` to catch `(_ReusedGroundFact, _CrossDocumentBinding)` per binding, recording each excluded binding and reason in `excluded_bindings` while preserving valid intra-document bindings, accurate `qualifying_support` / `reported_support` accounting, and informative rejection reasons when `qualifying_support < min_support`.
- **Files modified:**
  - `src/hybrid_miner/mining/exact_matches.py`
  - `tests/unit/test_exact_matches.py`
  - `tests/integration/test_petta_runtime.py`
- **Tests added & results:**
  - Unit tests (`PYTHONPATH=src python3 -m pytest tests/unit -v`): **167 passed** (3 new unit tests covering mixed intra/cross-document bindings + `build_pattern_records`, cross-document-only rejection, and missing evidence/document checks).
  - Integration check (`PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 -m pytest tests/integration/test_petta_runtime.py -k "mixed_intra_and_cross_document" -v`): **1 passed** in 4.33s (real PeTTa provisional-relation run verifying valid intra-doc bindings survive while cross-doc and reused-fact bindings are excluded per binding).
- **Known limitations:**
  - None for M3; document-isolation and distinct-ground-facts policies remain strictly enforced.
- **Acceptance criteria status:** Met for M3.

---

## M4 — Search Budgets and Scalability

- **Objective:** Make deeper pattern discovery controllable, deterministic, and safe via validated configuration budgets, cancellation support, memory/time safeguards, and explicit execution summaries.
- **Existing implementation discovered:**
  - `petta_runner.py` had only `min_support` and per-subprocess `timeout_seconds`, with no candidate limit, overall time budget, memory safeguard, cancellation support, or execution summary.
  - Empty fact graphs still spawned SWI-Prolog + 31 MeTTa modules before returning empty results.
- **Identified gap:**
  - Deeper discovery could grow unboundedly on larger schemas/corpora without explicit stopping reasons or partial-result accounting.
- **Technical approach:**
  - Added `DiscoveryConfig` (validating `min_support`, `max_depth`, `max_candidates`, `time_budget_seconds`, `max_memory_mb`) and `DiscoverySummary` (tracking `depth_reached`, `completed`, `stopped_reason`, `candidates_generated`, `candidates_evaluated`, `candidates_accepted`, `candidates_rejected_support`, `candidates_skipped_budget`, `candidates_skipped_duplicate`, `frontier_not_expanded`, `elapsed_seconds`, `peak_rss_mb`, and `notes`).
  - Added `write_discovery_summary` and exposed `--max-candidates`, `--time-budget-seconds`, `--max-memory-mb`, and `--summary-output` on both `hybrid_miner.mining` and `hybrid_miner.mining.admitted_support` CLIs/APIs while preserving backward compatibility for default callers.
  - Replaced blocking `subprocess.run` in `petta_runner.py` with `_run_petta_script` using `subprocess.Popen` + threaded stdout/stderr draining and polling for `cancel_event` and `deadline`, terminating child processes cleanly upon cancellation or budget expiration.
  - Added empty-input short-circuit (`stopped_reason="empty_input"`), deterministic `_expand_frontier_budgeted` truncation, and `--stack_limit={max_memory_mb}m` + `/proc/self/statm` RSS checks (`memory_budget_exceeded`).
- **Files modified:**
  - `src/hybrid_miner/mining/petta_runner.py`
  - `src/hybrid_miner/mining/__main__.py`
  - `src/hybrid_miner/mining/admitted_support.py`
  - `tests/unit/test_petta_runner.py`
  - `tests/unit/test_admitted_support.py`
  - `tests/integration/test_raw_graph_mining.py`
- **Tests added & results:**
  - Unit tests (`PYTHONPATH=src python3 -m pytest tests/unit -v`): **185 passed** (testing `DiscoveryConfig` validation, empty input, deterministic `max_candidates` truncation, `time_budget_seconds`, `max_memory_mb`, mid-run `cancel_event` termination, and CLI `--summary-output`).
  - Full integration suite (`PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 -m pytest tests/integration -v`): **23 passed** in 98.68s.
- **Known limitations:**
  - Memory safeguard monitors Python RSS and sets SWI-Prolog `--stack_limit`; OS-level cgroup RSS limits for child Prolog processes are external to Python.
- **Acceptance criteria status:** Met for M4.

---

## M5 — Benchmark and Documentation

- **Objective:** Verify the completed Stage 1 implementation with reproducible benchmarks and update repository documentation and Stage 1 reporting.
- **Files created/modified:**
  - `benchmarks/stage1_benchmark.py`
  - `docs/stage1_benchmark_results.json`
  - `docs/STAGE_1_IMPLEMENTATION_REPORT.md`
  - `README.md`
- **Commands executed:**
  - `PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src python3 benchmarks/stage1_benchmark.py --docs 4 --min-support 2 --output-json docs/stage1_benchmark_results.json`
- **Measured results:**
  - Depth `0 -> 3` completed deterministically (`3.98s -> 17.84s`, `9 -> 318` unique PeTTa patterns, `5 -> 14` distinct-ground-fact verified `PatternRecord`s, `38.09 -> 54.93 MiB` RSS).
  - `max_candidates=20` stopped cleanly with `candidate_budget_exceeded` at depth 1 (`12` patterns in `3.381s`).
  - `time_budget_seconds=0.5` stopped cleanly with `time_budget_exceeded` in `0.513s`.
- **Acceptance criteria status:** Met for M5.

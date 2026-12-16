# Hybrid Miner — Stage 1 Implementation & Benchmark Report

**Branch:** `feature/deeper-pattern-discovery`  
**Verified Pinned Runtime:** `PeTTa` (`ebdb51168135f7fdf68c59acf7521a1b85c19ba0`) + `./hyperon-miner` (`e955479bca1603597529d175cc22ac1583c67e15`)  
**Environment:** Linux `x86_64`, Python `3.14.4`, `SWI-Prolog 11.0.0`, `pydantic`, `scipy 1.18.1`, `pytest 9.2.0`

---

## 1. Stage 1 Requirements: What Was Done and How

### Requirement A — Pattern-Growth Strategy & Structural/Type Constraints
- **What was done:** Replaced the unconfigured depth-0-only runner with a unified, validated `DiscoveryConfig` and pre-PeTTa `GrowthSchema` constraint engine (`PredicateSpec`, `unknown_type_policy`, arity checks, connectivity checks, variable-reuse rules, and self-join controls).
- **How it works:**
  - `DiscoveryConfig` validates depth limits, strategy selections, allowed predicates, `max_pattern_size`, `unknown_type_policy`, `allow_variable_reuse`, `require_shared_variable`, `allow_duplicate_clauses`, `allow_self_joins`, `allow_parallel_self_joins`, rare-exploration settings, and resource budgets before any PeTTa subprocess launches.
  - `GrowthSchema.validate_clauses` checks every candidate before PeTTa evaluation: predicate existence, arity, shared-variable type intersections, graph connectivity, duplicate clauses, and invalid self-joins (recording counts per reason in `DiscoverySummary.constraint_rejection_reasons`).
  - `mine_admitted_support` automatically compiles `PredicateSpec`s from the caller's `OntologyBundle` (`predicate_specs_from_bundle`), pruning type-incompatible joins (e.g., joining an `Entity` slot with an `Item` slot) before expensive PeTTa queries.
- **Where:** [pattern_growth.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/pattern_growth.py), [petta_runner.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/petta_runner.py), [admitted_support.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/admitted_support.py).

### Requirement B — Deeper Expansion Strategies (A–D)
- **What was done:** Implemented four integrated growth strategies sharing validation and canonicalization primitives, rather than relying on a single expansion heuristic:
  - **Strategy A (`seed_extension`):** Cumulative depth `0..max_depth` shared-variable-linked 1-clause seed expansion (`expand_seed_extension`).
  - **Strategy B (`motif_gluing`):** Combines compatible smaller connected motifs by unifying shared variables while renaming unshared variables to fresh non-colliding names to prevent variable capture and merging overlapping clauses (`expand_motif_gluing`).
  - **Strategy C (`bundle_expansion`):** Attaches compatible multi-clause `BundleSpec`s (caller-supplied or auto-derived via `derive_auto_bundles`) in a single step with explicit `depth_cost` accounting (`expand_bundles`).
  - **Strategy D (`direct_proposal`):** Validates explicit `StructuredPatternProposal` objects for predicate existence, arity, variable references, connectivity, type compatibility, pattern size, canonical duplicates, and budgets (`validate_direct_proposals`), recording explicit rejection reasons in `DiscoverySummary.rejected_proposals`.
- **Where:** [pattern_growth.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/pattern_growth.py), [petta_runner.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/petta_runner.py).

### Requirement C — Controlled Rare-Pattern Exploration
- **What was done:** Added an opt-in rare-pattern exploration path (`RareExplorationConfig`, `evaluate_rare_policy`) that leaves ordinary `min_support` mining untouched when disabled.
- **How it works:**
  - Supports explicit structural/task policies: `structural_novelty`, `predicate_focus`, `motif_uniqueness`, `task_relevance`, `combined`, and `support_band`, bounded by independent `max_rare_candidates` and `rare_time_budget_seconds` limits.
  - Rare candidates (`min_rare_support <= support < min_support`) are admitted only when they satisfy the active policy, are tagged with `discovery_mode="rare"` and `exploration_reason`, and must still pass PeTTa matching, `distinct-ground-facts-v1`, and intra-document provenance checks in `exact_matches.py`.
- **Where:** [pattern_growth.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/pattern_growth.py), [petta_runner.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/petta_runner.py), [exact_matches.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/exact_matches.py).

### Requirement D — Scalable Canonicalization & Deduplication
- **What was done:** Replaced $O(k!)$ permutation enumeration (previously capped at 6 clauses) with prefix-monotonic branch-and-bound canonicalization (`canonicalize_clauses`), added associative flattening for nested `(, ...)` conjunctions (`_flatten_conjunction`), removed the 6-clause cap in `exact_matches.py`, and deduplicated across depths and growth strategies before PeTTa evaluation.
- **Verification & complexity scope:** Verified 100% equivalence against a brute-force permutation oracle on chains, stars, cycles, symmetric triangles, and duplicate-predicate graphs, plus scaling tests up to 12–20 clauses. Worst-case branching remains exponential on adversarial dense symmetric structures with many intertwined unmapped variables.
- **Where:** [canonicalize_patterns.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/canonicalize_patterns.py), [exact_matches.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/exact_matches.py), [petta_runner.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/petta_runner.py).

### Requirement E — Exact Evidence, Provenance & Output Contracts
- **What was done:** Fixed mixed intra-document/cross-document handling (`_CrossDocumentBinding` vs `_ReusedGroundFact`) so invalid bindings are excluded individually without discarding valid same-document evidence, and propagated full discovery provenance through `support.jsonl`, `exact.jsonl`, and `PatternRecord`.
- **How it works:**
  - `write_support_jsonl`, `exact_matches.py`, and `build_pattern_records.py` retain actual `discovery_depth` (never inferred from clause count when discovery provenance is present), `generator_strategy`, `generator_history`, `discovery_mode`, `exploration_reason`, `raw_support`, `qualifying_support`, `distinct_document_support`, `config_digest`, and `discovery_config`.
  - `PatternRecord` adds an optional backward-compatible `discovery_metadata` field validated as finite JSON (`pattern-record-v1`).
- **Where:** [pattern_record.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/contracts/pattern_record.py), [exact_matches.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/exact_matches.py), [build_pattern_records.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/build_pattern_records.py).

### Requirement F & G — Resource Safeguards, Child Cleanup & CLI/API Summaries
- **What was done:** Added deterministic `max_candidates`, wall-clock `time_budget_seconds`, `cancel_event`, empty-input fast path (`stopped_reason="empty_input"`), SWI-Prolog `--stack_limit`, POSIX `start_new_session=True` + `os.killpg` process-tree cleanup (`child_processes_terminated`), best-effort `/proc/<pid>/statm` process-tree RSS polling, and unified CLI flags + `DiscoverySummary` JSON reporting across both `hybrid_miner.mining` and `hybrid_miner.mining.admitted_support`.
- **Where:** [petta_runner.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/petta_runner.py), [__main__.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/__main__.py), [admitted_support.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/admitted_support.py).

---

## 2. Updated and Created Files (Why & Where)

| File | Action | Why & What Changed |
| --- | --- | --- |
| [pattern_growth.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/pattern_growth.py) | Created | Isolates growth configs, `PredicateSpec`/`GrowthSchema` constraints, Strategies A–D, and `RareExplorationConfig`/`evaluate_rare_policy` without coupling raw mining to `OntologyBundle`. |
| [petta_runner.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/petta_runner.py) | Updated | Unifies `DiscoveryConfig`/`DiscoverySummary`/`SupportCount`, runs multi-strategy & rare-exploration loops, polls process-tree RSS, terminates child process groups cleanly, and exposes shared CLI flags. |
| [admitted_support.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/admitted_support.py) | Updated | Compiles `PredicateSpec`s from `OntologyBundle` (`predicate_specs_from_bundle`) and forwards full `DiscoveryConfig` and CLI options. |
| [__main__.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/__main__.py) | Updated | Exposes growth strategy, constraint, rare-exploration, and budget flags on standalone CLI and reports `rejected_constraints`. |
| [canonicalize_patterns.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/canonicalize_patterns.py) | Updated | Branch-and-bound canonicalizer with `_flatten_conjunction` for nested `(, ...)` and documented scope/complexity. |
| [exact_matches.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/exact_matches.py) | Updated | Per-binding cross-doc exclusion (`_CrossDocumentBinding`), removed 6-clause limit, added `distinct_document_support`, rare `effective_min_support` validation, and metadata propagation. |
| [build_pattern_records.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/mining/build_pattern_records.py) | Updated | Preserves actual `generator_history` & `discovery_depth` without clause-count inference and populates `PatternRecord.discovery_metadata`. |
| [pattern_record.py](file:///home/hope/Projects/hybrid-miner/src/hybrid_miner/contracts/pattern_record.py) | Updated | Adds optional JSON-validated `discovery_metadata` field to `PatternRecord`. |
| [stage1_benchmark.py](file:///home/hope/Projects/hybrid-miner/benchmarks/stage1_benchmark.py) | Updated | Benchmarks depth `0..3`, budget controls, canonicalization scaling, multi-strategy (A–D) + rare exploration, and deterministic rerun verification in one command. |
| [test_pattern_growth.py](file:///home/hope/Projects/hybrid-miner/tests/unit/test_pattern_growth.py) | Created | Unit tests for config validation, type/self-join/unknown-type rules, Strategies A–D, rare policy variants, process-tree memory kill, and CLI flags. |
| [test_mining_canonicalization.py](file:///home/hope/Projects/hybrid-miner/tests/unit/test_mining_canonicalization.py) | Updated | Brute-force permutation oracle tests across graph topologies, nested conjunction flattening, and `>6`-clause scaling. |
| [test_exact_matches.py](file:///home/hope/Projects/hybrid-miner/tests/unit/test_exact_matches.py) | Updated | Mixed intra/cross-doc exclusion tests and rare-pattern cross-document rejection checks. |
| [test_pattern_record_builder.py](file:///home/hope/Projects/hybrid-miner/tests/unit/test_pattern_record_builder.py) | Updated | Verifies `discovery_metadata` retention and non-inferred depth/`generator_history`. |
| [test_petta_runtime.py](file:///home/hope/Projects/hybrid-miner/tests/integration/test_petta_runtime.py) | Updated | Verifies depth 1–3 strategy-tagged `generator_history` and `discovery_metadata` on real PeTTa runs. |
| [test_stage1_acceptance.py](file:///home/hope/Projects/hybrid-miner/tests/integration/test_stage1_acceptance.py) | Created | Dedicated end-to-end Acceptance 1–5 verification suite on pinned PeTTa + Hyperon Miner. |
| [README.md](file:///home/hope/Projects/hybrid-miner/README.md) | Updated | Documents CLI flags, strategies, rare exploration, support semantics, and accurate memory/canonicalization limits. |
| [stage-1_presentation.md](file:///home/hope/Projects/hybrid-miner/docs/stage-1_presentation.md) | Created | Self-contained live presentation & CLI demo guide with pre-demo test verification and verified expected outputs. |
| [stage1_benchmark_results.json](file:///home/hope/Projects/hybrid-miner/docs/stage1_benchmark_results.json) | Updated | Live reproduced benchmark results from `benchmarks/stage1_benchmark.py`. |

*(Removed `docs/STAGE_1_IMPLEMENTATION_PROGRESS.md` to consolidate Stage 1 reporting into this single report and `docs/stage-1_presentation.md`.)*

---

## 3. Support Semantics & Toy Verification (`purchases.metta`)

Raw PeTTa `support` counts variable-assignment tuples `(size-atom (collapse (match &db <pattern> 1)))`, **not** distinct documents or distinct ground facts. `exact_matches.py` enforces `distinct-ground-facts-v1` and single-document provenance isolation, separating:
1. `raw_support` (`reported_support` from PeTTa),
2. `qualifying_support` (`observed_support` after excluding reused-fact and cross-document bindings), and
3. `distinct_document_support`.

On the 6-fact toy dataset `(Buyer buyer1)`, `(Purchased buyer1 item1)`, `(Product item1)`, `(Buyer buyer2)`, `(Purchased buyer2 item2)`, `(Product item2)` (`min_support=2`):
- **Unconstrained raw PeTTa counts:** Depth 0 = `4` patterns; Depth 1 = `12` patterns (including `(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))` with raw support `2`); Depth 2 = `31` patterns; Depth 3 = `75` patterns.
- **With `PredicateSpec`s + `allow_self_joins=False` (or exact `distinct-ground-facts-v1` filtering):**
  - Depth 0: `(, (Buyer $v0) (Purchased $v0 $v1))` (`2`), `(, (Product $v0) (Purchased $v1 $v0))` (`2`).
  - Depth 1–3: adds `(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))` (`2`), saturating at `3` distinct-fact patterns.

---

## 4. Whole-Stage Benchmark Results

**Command:**
```sh
PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src \
  .venv/bin/python benchmarks/stage1_benchmark.py --docs 4 --min-support 2 \
  --output-json docs/stage1_benchmark_results.json
```

### Depth Comparison (`docs = 4`, `facts = 20`, `min_support = 2`)

| Depth | Max Clauses | Pre-Filtered (Constraints) | PeTTa Evaluated | Unique Patterns | Exact Accepted | Exact Rejected | Mine Time (s) | Total Time (s) | Python Peak (MiB) | Process-Tree RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | 2 | 0 | 9 | 9 | 5 | 4 | 3.542 | 3.900 | 0.867 | 153.23 |
| `1` | 3 | 212 | 32 | 32 | 10 | 22 | 4.043 | 4.442 | 1.174 | 154.27 |
| `2` | 4 | 1038 | 102 | 102 | 13 | 89 | 5.526 | 6.071 | 3.492 | 155.55 |
| `3` | 5 | 4652 | 318 | 318 | 14 | 304 | 9.705 | 10.538 | 3.572 | 162.10 |

### Budget Controls (`max_depth = 3` on same corpus)

| Scenario | Completed | Stopped Reason | Depth Reached | Candidates Generated | Unique Patterns | Skipped Budget | Frontier Not Expanded | Elapsed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `candidate_budget_20` | `False` | `candidate_budget_exceeded` | `1` | `20` | `20` | `1` | `6` | `3.394` |
| `time_budget_0_5s` | `False` | `time_budget_exceeded` | `0` | `0` | `0` | `0` | `0` | `0.526` |

### Multi-Strategy (`A–D`), Rare Exploration & Determinism Verification (`4` frequent + `1` rare doc)
- `strategies_used`: `["seed_extension", "direct_proposal", "motif_gluing", "bundle_expansion"]`
- `candidates_evaluated`: `151`, `candidates_rejected_constraints`: `504`, `candidates_skipped_duplicate`: `62`
- `rejected_proposals`: `[{"proposal_id": "invalid-type-join", "reason": "type_incompatible:$x"}]`
- `rare_candidates_accepted`: `8`, `unique_supported_patterns`: `59`
- `exact_accepted`: `20`, `exact_rejected`: `39`, `records_built`: `20`
- `deterministic_rerun`: `True`, `elapsed_seconds`: `6.292`

### Canonicalization Scaling (Chain `(Link@bench-v1 $v_i $v_{i+1})`, forward vs reversed)

| Clauses | 2 | 4 | 6 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| Time (ms) | 0.148 | 0.184 | 0.454 | 1.224 | 23.112 | 3.253 |

---

## 5. Acceptance Gate & Verification Counts

1. **Acceptance 1 — Expected patterns at supported depths:** PASS (`test_acceptance_1_expected_patterns_depths_strategies_and_rare`, `test_real_petta_depth_one_to_three_discovery`).
2. **Acceptance 2 — Deterministic canonicalization & deduplication:** PASS (`test_acceptance_2_canonicalization_and_cross_strategy_dedup`, `test_mining_canonicalization.py`).
3. **Acceptance 3 — Trustworthy evidence & provenance:** PASS (`test_acceptance_3_evidence_provenance_and_cross_doc_filtering`, `test_exact_matches.py`, `test_pattern_record_builder.py`).
4. **Acceptance 4 — Resource controls & child cleanup:** PASS (`test_acceptance_4_resource_controls_real_petta`, `test_process_tree_memory_and_child_cleanup`).
5. **Acceptance 5 — Reproducible discovery:** PASS (`test_acceptance_5_reproducible_discovery`, `stage1_benchmark.py` `deterministic_rerun=True`).

Verification totals:
- `black --check src tests benchmarks`: passed
- `ruff check src tests benchmarks`: passed
- `mypy src/hybrid_miner`: passed (`26` source files)
- `pytest tests/unit -v`: **199 passed**
- `pytest tests/integration -v` (pinned PeTTa `ebdb5116` + `./hyperon-miner` `e955479b`): **28 passed**

---

## 6. Known Remaining Limitations

- Memory enforcement relies on best-effort Linux `/proc/<pid>/statm` process-tree RSS polling plus SWI-Prolog `--stack_limit`, rather than an OS kernel cgroup hard cap.
- Canonicalization worst-case branching remains exponential on adversarial dense symmetric structures with many intertwined unmapped variables.
- `motif_gluing` caps simultaneous cross-motif variable unifications per step at `min(2, len(m_vars))`.
- Stage 2–4 capabilities (learned ranking controllers, Transformer extraction, causal evaluation, pattern promotion/indexing) remain unimplemented by Stage 1 scope.

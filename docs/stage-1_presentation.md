# Hybrid Miner Stage 1 — Complete Live Presentation & Demo Guide

**Use this single page for the live Stage 1 demonstration.** Every command below has been executed against the pinned `PeTTa` (`ebdb51168135f7fdf68c59acf7521a1b85c19ba0`) and `./hyperon-miner` (`e955479bca1603597529d175cc22ac1583c67e15`) runtimes, and every expected output matches verified results.

---

## 0. Setup & Environment Check

**Why we do this:** Stage 1 requires exact pinned runtimes (`PeTTa` + `hyperon-miner`), SWI-Prolog, and a clean temporary demo folder before running tests or mining demos.

```sh
set -eu
cd /home/hope/Projects/hybrid-miner
export PYTHONPATH=src
export PETTA_ROOT=/tmp/petta-pinned
export MINER_ROOT=./hyperon-miner
PETTA_REV=ebdb51168135f7fdf68c59acf7521a1b85c19ba0
MINER_REV=e955479bca1603597529d175cc22ac1583c67e15

if [ ! -e "$PETTA_ROOT" ]; then
  git clone https://github.com/trueagi-io/PeTTa.git "$PETTA_ROOT"
  git -C "$PETTA_ROOT" checkout --detach "$PETTA_REV"
fi

test "$(git -C "$PETTA_ROOT" rev-parse HEAD)" = "$PETTA_REV" || {
  printf 'PeTTa checkout at %s is not the required revision %s\n' "$PETTA_ROOT" "$PETTA_REV" >&2
  exit 1
}
test "$(git -C "$MINER_ROOT" rev-parse HEAD)" = "$MINER_REV" || {
  printf 'Hyperon Miner checkout at %s is not the required revision %s\n' "$MINER_ROOT" "$MINER_REV" >&2
  exit 1
}

git -C "$PETTA_ROOT" rev-parse HEAD
git -C "$MINER_ROOT" rev-parse HEAD
swipl --version
```

**Expected output:**
```text
ebdb51168135f7fdf68c59acf7521a1b85c19ba0
e955479bca1603597529d175cc22ac1583c67e15
SWI-Prolog version 11.0.0 for x86_64-linux
```

---

## 1. Pre-Demo Verification: Quality Checks, Unit Suite & Integration Suite

**Requirement & Acceptance Covered:** Full regression safety, contract validation, and **Acceptance 1–5** automated verification against the real runtime before the live CLI walkthrough.  
**Why & What:** Proves formatting (`black`), linting (`ruff`), strict static typing (`mypy`), all deterministic unit tests (`199` tests), and all real PeTTa + Hyperon Miner integration and Stage 1 acceptance tests (`28` tests) pass cleanly.

```sh
set -eu
cd /home/hope/Projects/hybrid-miner

# 1. Code formatting, lint, and strict type checks
.venv/bin/python -m black --check src tests benchmarks
.venv/bin/python -m ruff check src tests benchmarks
.venv/bin/python -m mypy src/hybrid_miner

# 2. Full unit test suite (199 tests)
PYTHONPATH=src .venv/bin/python -m pytest tests/unit -v

# 3. Full real PeTTa + Hyperon Miner integration & Acceptance 1-5 suite (28 tests)
PETTA_ROOT=/tmp/petta-pinned
MINER_ROOT="$(pwd)/hyperon-miner"
test "$(git -C "$PETTA_ROOT" rev-parse HEAD)" = ebdb51168135f7fdf68c59acf7521a1b85c19ba0
test "$(git -C "$MINER_ROOT" rev-parse HEAD)" = e955479bca1603597529d175cc22ac1583c67e15
PETTA_ROOT="$PETTA_ROOT" MINER_ROOT="$MINER_ROOT" PYTHONPATH=src \
  .venv/bin/python -m pytest tests/integration -v
```

**Expected output:**
```text
All done! ✨ 🍰 ✨
47 files would be left unchanged.
All checks passed!
Success: no issues found in 26 source files
...
199 passed in 3.95s
...
28 passed in 140.55s (0:02:20)
```

---

## 2. Prepare Clean Temporary Demo Workspace

**Why we do this:** Existing output files are never overwritten by Hybrid Miner (`FileExistsError`), so we remove any previous `/tmp/stage1_demo` folder first before creating a fresh workspace and writing `purchases.metta`.

```sh
rm -rf /tmp/stage1_demo && mkdir -p /tmp/stage1_demo && cd /tmp/stage1_demo

cat > purchases.metta <<'EOF'
(Buyer buyer1)
(Purchased buyer1 item1)
(Product item1)
(Buyer buyer2)
(Purchased buyer2 item2)
(Product item2)
(Buyer buyer3)
(Purchased buyer3 item3)
(Product item3)
(VIP buyer3)
EOF
```

---

## 3. Understanding Support Semantics

Hybrid Miner separates **four distinct metrics** rather than conflating raw graph matches with verified evidence:

1. **Raw PeTTa support (`support` in `support.jsonl`):** Counts variable-assignment tuples matching `(match &db <pattern> 1)`. A repeated-predicate self-join like `(, (Purchased $v0 $v1) (Purchased $v0 $v2))` can reuse `(Purchased buyer1 item1)` twice (`$v1 = $v2 = item1`) and still report raw support `3`.
2. **Pre-PeTTa constraint filtering (`candidates_rejected_constraints`):** Prunes disconnected clauses, type-incompatible joins, invalid proposals, and disallowed parallel self-joins *before* PeTTa evaluation.
3. **Exact verified support (`qualifying_support` / `observed_support`):** Enforces `distinct-ground-facts-v1` (no reused ground fact across clauses) and single-document provenance isolation (`excluded_bindings` isolates cross-document or reused-fact bindings individually without discarding valid same-document bindings).
4. **Distinct-document support (`distinct_document_support`):** Counts unique `(corpus_id, document_id)` pairs backing a pattern.

---

## Demo 1 — Depth 0 vs Depth 1+ Expansion & Pre-PeTTa Pruning

**Requirement & Acceptance Covered:** Work Package A/B (depth limits, variable linkage, self-join filtering) & **Acceptance 1**.  
**Why & What:** Upstream `hyperon-miner` depth `0` only discovers 2-clause patterns and emits raw self-joins. Here we show `--max-depth 0` vs `--max-depth 1` with `--disallow-parallel-self-joins` pruning degenerate self-joins *before* PeTTa evaluation, unlocking the 3-clause `(Buyer $v0) (Product $v1) (Purchased $v0 $v1)` triangle at depth 1.

### Step 1A — Depth 0 baseline (2-clause patterns)

```sh
cd /tmp/stage1_demo
rm -f d0.support.jsonl d0.summary.json

/home/hope/Projects/hybrid-miner/.venv/bin/python -m hybrid_miner.mining \
  --atoms purchases.metta \
  --petta-root /tmp/petta-pinned \
  --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --output d0.support.jsonl \
  --min-support 2 \
  --max-depth 0 \
  --disallow-parallel-self-joins \
  --summary-output d0.summary.json
```

**Expected stdout:**
```text
Support records: 2 -> d0.support.jsonl
Discovery summary: depth=0/0, stopped_reason=completed, evaluated=2, rejected_support=0, rejected_constraints=2, skipped_budget=0
Graph SHA-256: 691e6f1b2b51f7552ce39b611c43ab385c339c3b6e8191d0b08064d4ff9ca22d
PeTTa revision: ebdb51168135f7fdf68c59acf7521a1b85c19ba0
Hyperon Miner revision: e955479bca1603597529d175cc22ac1583c67e15
```

**Inspect `d0.support.jsonl`:** Notice `rejected_constraints=2` pruned the 2 parallel self-joins `(Purchased $v0 $v1) (Purchased $v0 $v2)` and `(Purchased $v0 $v1) (Purchased $v2 $v1)` before acceptance, leaving:
- `(, (Buyer $v0) (Purchased $v0 $v1))` — `support: 3`, `discovery_depth: 0`
- `(, (Product $v0) (Purchased $v1 $v0))` — `support: 3`, `discovery_depth: 0`

### Step 1B — Depth 1 cumulative discovery (2–3 clause patterns)

```sh
cd /tmp/stage1_demo
rm -f d1.support.jsonl d1.summary.json

/home/hope/Projects/hybrid-miner/.venv/bin/python -m hybrid_miner.mining \
  --atoms purchases.metta \
  --petta-root /tmp/petta-pinned \
  --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --output d1.support.jsonl \
  --min-support 2 \
  --max-depth 1 \
  --disallow-parallel-self-joins \
  --summary-output d1.summary.json
```

**Expected stdout:**
```text
Support records: 5 -> d1.support.jsonl
Discovery summary: depth=1/1, stopped_reason=completed, evaluated=19, rejected_support=14, rejected_constraints=4, skipped_budget=0
Graph SHA-256: 691e6f1b2b51f7552ce39b611c43ab385c339c3b6e8191d0b08064d4ff9ca22d
PeTTa revision: ebdb51168135f7fdf68c59acf7521a1b85c19ba0
Hyperon Miner revision: e955479bca1603597529d175cc22ac1583c67e15
```

**Inspect `d1.support.jsonl`:** Now retains cumulative depth 0 + depth 1 patterns (`5` records), including:
- `(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))` — `support: 3`, `discovery_depth: 1`, `generator_strategy: "seed_extension"`, `generator_history: ["hyperon-miner:depth-zero", "seed_extension:depth-1"]`

*(Note: on the 2-buyer graph without `buyer3`, this pattern has `support: 2`; with `buyer1`, `buyer2`, `buyer3` in our demo graph, its raw PeTTa support is `3`.)*

---

## Demo 2 — Multi-Strategy Growth (`A–D`) & Canonical Deduplication

**Requirement & Acceptance Covered:** Work Packages B & D (`seed_extension`, `motif_gluing`, `bundle_expansion`, `direct_proposal`, canonical deduplication) & **Acceptance 1 + Acceptance 2**.  
**Why & What:** Stage 1 must not rely on one expansion heuristic alone. Here we run **all four strategies together**, supply an explicit multi-clause `BundleSpec` (`bundles.json`) plus two `StructuredPatternProposal`s (`proposals.json`: one valid, one intentionally disconnected), and verify:
1. All 4 strategies run (`strategies_used`).
2. Invalid proposals are rejected with explicit machine-readable reasons (`rejected_proposals`).
3. Equivalent candidates generated by different strategies deduplicate via branch-and-bound canonicalization (`candidates_skipped_duplicate > 0`).

```sh
cd /tmp/stage1_demo
rm -f multi.support.jsonl multi.summary.json

cat > bundles.json <<'EOF'
[
  {
    "name": "buyer-purchased-bundle",
    "clauses": ["(Buyer $b)", "(Purchased $b $p)"],
    "depth_cost": 1
  }
]
EOF

cat > proposals.json <<'EOF'
[
  {
    "proposal_id": "buyer-product-triangle",
    "clauses": [["Buyer", "$b"], ["Purchased", "$b", "$p"], ["Product", "$p"]]
  },
  {
    "proposal_id": "disconnected-buyer-product",
    "clauses": [["Buyer", "$b"], ["Product", "$p"]]
  }
]
EOF

/home/hope/Projects/hybrid-miner/.venv/bin/python -m hybrid_miner.mining \
  --atoms purchases.metta \
  --petta-root /tmp/petta-pinned \
  --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --output multi.support.jsonl \
  --min-support 2 \
  --max-depth 1 \
  --strategies seed_extension,motif_gluing,bundle_expansion,direct_proposal \
  --expansion-bundles-json bundles.json \
  --proposals-json proposals.json \
  --disallow-parallel-self-joins \
  --summary-output multi.summary.json

cat multi.summary.json
```

**Expected stdout & `multi.summary.json`:**
```text
Support records: 11 -> multi.support.jsonl
Discovery summary: depth=1/1, stopped_reason=completed, evaluated=47, rejected_support=36, rejected_constraints=9, skipped_budget=0
Graph SHA-256: 691e6f1b2b51f7552ce39b611c43ab385c339c3b6e8191d0b08064d4ff9ca22d
PeTTa revision: ebdb51168135f7fdf68c59acf7521a1b85c19ba0
Hyperon Miner revision: e955479bca1603597529d175cc22ac1583c67e15
```

Key fields in `multi.summary.json`:
- `"strategies_used": ["seed_extension", "direct_proposal", "motif_gluing", "bundle_expansion"]`
- `"candidates_skipped_duplicate": 40` (zero duplicate canonical forms emitted)
- `"constraint_rejection_reasons": {"disconnected_pattern": 1, "duplicate_clause": 2, "invalid_parallel_self_join:Purchased": 6}`
- `"rejected_proposals": [{"proposal_id": "disconnected-buyer-product", "reason": "disconnected_pattern"}]`

---

## Demo 3 — Controlled Rare-Pattern Exploration

**Requirement & Acceptance Covered:** Work Package C (controlled rare-pattern exploration) & **Acceptance 1**.  
**Why & What:** Lowering `--min-support` globally floods results with noise. Instead, `--rare-explore` keeps ordinary frequent semantics (`--min-support 2`) intact while allowing low-frequency candidates (`support = 1`) **only** when they match an explicit structural or task policy (`--rare-policy predicate_focus --rare-target-predicates VIP`) and tagging them with `discovery_mode="rare"` and `exploration_reason`.

```sh
cd /tmp/stage1_demo
rm -f rare.support.jsonl rare.summary.json

/home/hope/Projects/hybrid-miner/.venv/bin/python -m hybrid_miner.mining \
  --atoms purchases.metta \
  --petta-root /tmp/petta-pinned \
  --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --output rare.support.jsonl \
  --min-support 2 \
  --max-depth 1 \
  --disallow-parallel-self-joins \
  --rare-explore \
  --rare-min-support 1 \
  --rare-policy predicate_focus \
  --rare-target-predicates VIP \
  --summary-output rare.summary.json
```

**Expected stdout:**
```text
Support records: 14 -> rare.support.jsonl
Discovery summary: depth=1/1, stopped_reason=completed, evaluated=250, rejected_support=236, rejected_constraints=11, skipped_budget=0
Graph SHA-256: 691e6f1b2b51f7552ce39b611c43ab385c339c3b6e8191d0b08064d4ff9ca22d
PeTTa revision: ebdb51168135f7fdf68c59acf7521a1b85c19ba0
Hyperon Miner revision: e955479bca1603597529d175cc22ac1583c67e15
```

**Inspect rare vs frequent records in `rare.support.jsonl`:**
- The `5` frequent patterns (`support: 3`, `discovery_mode: "frequent"`) are identical to Demo 1B.
- `9` rare `VIP` patterns (`support: 1`, `effective_min_support: 1`, `discovery_mode: "rare"`, `exploration_reason: "predicate_focus:VIP"`) are discovered, e.g.:
  `(, (Buyer $v0) (Purchased $v0 $v1) (VIP $v0))`

---

## Demo 4 — Full Document Pipeline: Exact Evidence, Type Filtering & Provenance

**Requirement & Acceptance Covered:** Work Packages A, E (`OntologyBundle` pre-filtering, `distinct-ground-facts-v1`, provenance, `PatternRecord.discovery_metadata`) & **Acceptance 3**.  
**Why & What:** Raw PeTTa graphs have no document boundaries or source spans. This 5-step document pipeline creates a fresh `/tmp/stage1_demo/doc_demo` directory (`rm -rf` first), validates `SemanticDocument`s, admits facts via PeTTa's schema gate (compiling `PredicateSpec`s from `bundle.json` automatically to prune `40` type-incompatible candidates pre-PeTTa), filters out self-joins under `distinct-ground-facts-v1`, and materializes `PatternRecord`s retaining `discovery_depth`, `raw_support`, `qualifying_support`, `distinct_document_support`, and `generator_history`.

```sh
rm -rf /tmp/stage1_demo/doc_demo && mkdir -p /tmp/stage1_demo/doc_demo && cd /tmp/stage1_demo/doc_demo

cat > bundle.json <<'EOF'
{
  "contract_version": "ontology-bundle-v1",
  "bundle_id": "demo-shop",
  "bundle_version": "1",
  "ontology_versions": ["shop-v1"],
  "types": ["Buyer", "Product"],
  "predicates": [
    {"name": "Buyer", "ontology_version": "shop-v1", "argument_types": [["Buyer"]]},
    {"name": "Product", "ontology_version": "shop-v1", "argument_types": [["Product"]]},
    {"name": "Purchased", "ontology_version": "shop-v1", "argument_types": [["Buyer"], ["Product"]]}
  ]
}
EOF

cat > documents.jsonl <<'EOF'
{"corpus_id":"demo","document_id":"doc-1","source_text":"buyer1 bought item1.","parser":{"model":"demo","parser_version":"1","prompt_version":"1","ontology_versions":["shop-v1"]},"entities":[{"id":"buyer1","type":"Buyer","span":{"start":0,"end":6}},{"id":"item1","type":"Product","span":{"start":14,"end":19}}],"assertions":[{"predicate":"Buyer","arguments":["buyer1"],"argument_types":["Buyer"],"status":"extracted-hypothesis","confidence":0.95,"source_spans":[{"start":0,"end":6}]},{"predicate":"Product","arguments":["item1"],"argument_types":["Product"],"status":"extracted-hypothesis","confidence":0.94,"source_spans":[{"start":14,"end":19}]},{"predicate":"Purchased","arguments":["buyer1","item1"],"argument_types":["Buyer","Product"],"status":"extracted-hypothesis","confidence":0.92,"source_spans":[{"start":0,"end":19}]}]}
{"corpus_id":"demo","document_id":"doc-2","source_text":"buyer2 bought item2.","parser":{"model":"demo","parser_version":"1","prompt_version":"1","ontology_versions":["shop-v1"]},"entities":[{"id":"buyer2","type":"Buyer","span":{"start":0,"end":6}},{"id":"item2","type":"Product","span":{"start":14,"end":19}}],"assertions":[{"predicate":"Buyer","arguments":["buyer2"],"argument_types":["Buyer"],"status":"extracted-hypothesis","confidence":0.95,"source_spans":[{"start":0,"end":6}]},{"predicate":"Product","arguments":["item2"],"argument_types":["Product"],"status":"extracted-hypothesis","confidence":0.94,"source_spans":[{"start":14,"end":19}]},{"predicate":"Purchased","arguments":["buyer2","item2"],"argument_types":["Buyer","Product"],"status":"extracted-hypothesis","confidence":0.92,"source_spans":[{"start":0,"end":19}]}]}
EOF

PY=/home/hope/Projects/hybrid-miner/.venv/bin/python
export PYTHONPATH=/home/hope/Projects/hybrid-miner/src

$PY -m hybrid_miner.ingestion --bundle bundle.json --input documents.jsonl \
  --accepted-output accepted.jsonl --rejected-output rejected.jsonl

$PY -m hybrid_miner.emission --bundle bundle.json --input accepted.jsonl \
  --atoms-output facts.metta --metadata-output metadata.metta --provenance-output provenance.jsonl

$PY -m hybrid_miner.mining.admitted_support --bundle bundle.json --documents accepted.jsonl \
  --emitted-atoms facts.metta --metadata metadata.metta --provenance provenance.jsonl \
  --petta-root /tmp/petta-pinned --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --admitted-output admitted.metta --admission-output admission.json --quarantine-output quarantine.jsonl \
  --support-output support.jsonl --min-support 2 --max-depth 1 --summary-output summary.json

$PY -m hybrid_miner.mining.exact_matches --bundle bundle.json --documents accepted.jsonl \
  --atoms admitted.metta --provenance provenance.jsonl --admission admission.json --support support.jsonl \
  --petta-root /tmp/petta-pinned --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --min-support 2 --output exact.jsonl --rejected-output exact-rejected.jsonl

$PY -m hybrid_miner.mining.build_pattern_records --bundle bundle.json --documents accepted.jsonl \
  --atoms admitted.metta --provenance provenance.jsonl --admission admission.json --exact exact.jsonl \
  --output pattern-records.jsonl --rejected-output pattern-records.rejected.jsonl
```

**Expected stdout across steps 1–5:**
```text
Accepted: 2 -> accepted.jsonl
Rejected: 0 -> rejected.jsonl
Facts: 6 -> facts.metta
Assertion evidence: 6 -> metadata.metta
Provenance: provenance.jsonl
PeTTa admitted: 6 evidence entries, 6 facts -> admitted.metta
Support records: 12 -> support.jsonl
Discovery summary: depth=1/1, stopped_reason=completed, evaluated=12, rejected_support=0, rejected_constraints=40, skipped_budget=0
Documents: 2 accepted, 0 quarantined
Admission selection: admission.json
Evidence-backed patterns: 3 -> exact.jsonl
Rejected patterns: 9 -> exact-rejected.jsonl
Candidate records: 3 -> pattern-records.jsonl
Rejected records: 0 -> pattern-records.rejected.jsonl
```

**Inspect the 3 verified `PatternRecord`s vs 9 rejected self-joins:**
```sh
cd /tmp/stage1_demo/doc_demo
/home/hope/Projects/hybrid-miner/.venv/bin/python -c 'import json; [print(r["canonical_term"], "| depth=", r["discovery_metadata"]["discovery_depth"], "| raw=", r["discovery_metadata"]["raw_support"], "| qualifying=", r["discovery_metadata"]["qualifying_support"], "| docs=", r["discovery_metadata"]["distinct_document_support"], "| history=", r["generator_history"]) for r in map(json.loads, open("pattern-records.jsonl"))]'
```

**Expected output:**
```text
(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1)) | depth= 1 | raw= 2 | qualifying= 2 | docs= 2 | history= ['hyperon-miner:depth-zero', 'seed_extension:depth-1']
(, (Buyer $v0) (Purchased $v0 $v1)) | depth= 0 | raw= 2 | qualifying= 2 | docs= 2 | history= ['hyperon-miner:depth-zero']
(, (Product $v0) (Purchased $v1 $v0)) | depth= 0 | raw= 2 | qualifying= 2 | docs= 2 | history= ['hyperon-miner:depth-zero']
```
*(The other `9` PeTTa candidates are quarantined in `exact-rejected.jsonl` with `"qualifying support 0 is below minimum 2; a binding that reuses a ground fact is excluded"`.)*

---

## Demo 5 — Resource Budgets, Safeguards & Process-Tree Cleanup

**Requirement & Acceptance Covered:** Work Package F (candidate, time, memory, cancellation, partial results, child cleanup) & **Acceptance 4**.  
**Why & What:** Deeper expansion on larger graphs must stop cleanly within deterministic budgets, preserve partial verified results, and terminate child SWI-Prolog process trees cleanly.

```sh
cd /tmp/stage1_demo
rm -f budget.support.jsonl budget.summary.json

/home/hope/Projects/hybrid-miner/.venv/bin/python -m hybrid_miner.mining \
  --atoms purchases.metta \
  --petta-root /tmp/petta-pinned \
  --miner-root /home/hope/Projects/hybrid-miner/hyperon-miner \
  --output budget.support.jsonl \
  --min-support 2 \
  --max-depth 2 \
  --max-candidates 8 \
  --time-budget-seconds 60 \
  --max-memory-mb 512 \
  --summary-output budget.summary.json

cat budget.summary.json
```

**Expected stdout & summary:**
```text
Support records: 5 -> budget.support.jsonl
Discovery summary: depth=1/2, stopped_reason=candidate_budget_exceeded, evaluated=8, rejected_support=3, rejected_constraints=0, skipped_budget=1
```
Key fields in `budget.summary.json`:
- `"completed": false`, `"stopped_reason": "candidate_budget_exceeded"`, `"depth_reached": 1`, `"candidates_generated": 8`, `"candidates_accepted": 5`, `"frontier_not_expanded": 4`
- `"memory_guarantee": "best_effort_process_tree_rss_and_swipl_stack_limit"`
- `"notes": ["candidate budget (8) reached during depth 1"]`

*(Time-budget expiration, mid-run `cancel_event` child-process-tree termination, empty-input short-circuiting, and process-tree RSS exceedance are also exercised live in `test_acceptance_4_resource_controls_real_petta` and `test_process_tree_memory_and_child_cleanup`.)*

---

## Demo 6 — Whole-Stage Benchmark (`stage1_benchmark.py`) & Cleanup

**Requirement & Acceptance Covered:** Whole-Stage end-to-end verification (depths 0–3, budget controls, canonicalization scaling, multi-strategy `A–D`, rare exploration, exact evidence records, and **Acceptance 5** determinism) in one single command.  
**Why & What:** Runs the entire Stage 1 pipeline end-to-end on the pinned PeTTa runtime, verifies `504` pre-PeTTa constraint prunings, `62` cross-strategy deduplications, `8` rare `ProvisionalRelation` admissions, `20` verified `PatternRecord`s, and `deterministic_rerun: true`, and optionally saves the JSON output to `/tmp/stage1_demo/stage1_benchmark_results.json`.

```sh
cd /home/hope/Projects/hybrid-miner
mkdir -p /tmp/stage1_demo

PETTA_ROOT=/tmp/petta-pinned MINER_ROOT=./hyperon-miner PYTHONPATH=src \
  .venv/bin/python benchmarks/stage1_benchmark.py --docs 4 --min-support 2 \
  --output-json /tmp/stage1_demo/stage1_benchmark_results.json

# Optional cleanup of temporary demo artifacts
rm -rf /tmp/stage1_demo
```

**Expected verified output highlights:**
- `depth_comparison` (`depth 0 -> 3`): `9 -> 32 -> 102 -> 318` PeTTa evaluations (`212`, `1038`, `4652` type-incompatible candidates pruned pre-PeTTa at depths 1–3), `5 -> 10 -> 13 -> 14` exact-accepted `PatternRecord`s, `3.900s -> 4.442s -> 6.071s -> 10.538s` total runtime.
- `budget_controls`: `candidate_budget_20` stops at depth `1` with `stopped_reason: "candidate_budget_exceeded"`; `time_budget_0_5s` stops cleanly with `stopped_reason: "time_budget_exceeded"`.
- `multi_strategy_and_rare`: `strategies_used: ["seed_extension", "direct_proposal", "motif_gluing", "bundle_expansion"]`, `candidates_rejected_constraints: 504`, `candidates_skipped_duplicate: 62`, `rejected_proposals: [{"proposal_id": "invalid-type-join", "reason": "type_incompatible:$x"}]`, `rare_candidates_accepted: 8`, `exact_accepted: 20`, `records_built: 20`, `deterministic_rerun: true`.

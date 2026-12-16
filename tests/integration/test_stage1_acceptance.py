"""End-to-end Stage 1 acceptance suite against pinned PeTTa and Hyperon Miner."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from hybrid_miner.contracts import PatternRecord, SemanticDocument
from hybrid_miner.emission.emit_petta import emit_petta
from hybrid_miner.mining.admitted_support import mine_admitted_support
from hybrid_miner.mining.build_pattern_records import build_pattern_records
from hybrid_miner.mining.exact_matches import recover_exact_matches
from hybrid_miner.mining.pattern_growth import (
    BundleSpec,
    PredicateSpec,
    RareExplorationConfig,
    StructuredPatternProposal,
)
from hybrid_miner.mining.petta_runner import (
    DiscoveryConfig,
    mine_support,
    write_discovery_summary,
    write_support_jsonl,
)
from hybrid_miner.ontology import OntologyBundle


def _runtime_roots() -> tuple[Path, Path]:
    petta = os.environ.get("PETTA_ROOT")
    miner = os.environ.get("MINER_ROOT")
    if not petta or not miner:
        pytest.fail("PETTA_ROOT and MINER_ROOT must point to pinned runtime checkouts")
    return Path(petta).resolve(), Path(miner).resolve()


def _purchases_bundle() -> OntologyBundle:
    return OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "purchases-stage1",
            "bundle_version": "1",
            "ontology_versions": ["shop-v1"],
            "types": ["Buyer", "Product", "Tag"],
            "predicates": [
                {
                    "name": "Buyer",
                    "ontology_version": "shop-v1",
                    "argument_types": [["Buyer"]],
                },
                {
                    "name": "Product",
                    "ontology_version": "shop-v1",
                    "argument_types": [["Product"]],
                },
                {
                    "name": "Purchased",
                    "ontology_version": "shop-v1",
                    "argument_types": [["Buyer"], ["Product"]],
                },
                {
                    "name": "InStock",
                    "ontology_version": "shop-v1",
                    "argument_types": [["Product"]],
                },
                {
                    "name": "VIP",
                    "ontology_version": "shop-v1",
                    "argument_types": [["Buyer"]],
                },
            ],
        }
    )


def _purchases_documents(
    bundle: OntologyBundle, *, include_rare_vip: bool = False
) -> list[SemanticDocument]:
    rows: list[tuple[str, str, str, bool]] = [
        ("doc-1", "buyer1", "item1", False),
        ("doc-2", "buyer2", "item2", False),
    ]
    if include_rare_vip:
        rows.append(("doc-3", "buyer3", "item3", True))
    docs: list[SemanticDocument] = []
    for doc_id, buyer, item, is_vip in rows:
        text = f"{buyer} purchased {item}."
        assertions: list[dict[str, object]] = [
            {
                "predicate": "Buyer",
                "arguments": [buyer],
                "argument_types": ["Buyer"],
                "status": "extracted-hypothesis",
                "confidence": 0.95,
                "source_spans": [{"start": 0, "end": len(buyer)}],
            },
            {
                "predicate": "Product",
                "arguments": [item],
                "argument_types": ["Product"],
                "status": "extracted-hypothesis",
                "confidence": 0.94,
                "source_spans": [
                    {"start": text.index(item), "end": text.index(item) + len(item)}
                ],
            },
            {
                "predicate": "Purchased",
                "arguments": [buyer, item],
                "argument_types": ["Buyer", "Product"],
                "status": "extracted-hypothesis",
                "confidence": 0.92,
                "source_spans": [{"start": 0, "end": len(text) - 1}],
            },
            {
                "predicate": "InStock",
                "arguments": [item],
                "argument_types": ["Product"],
                "status": "extracted-hypothesis",
                "confidence": 0.91,
                "source_spans": [
                    {"start": text.index(item), "end": text.index(item) + len(item)}
                ],
            },
        ]
        if is_vip:
            assertions.append(
                {
                    "predicate": "VIP",
                    "arguments": [buyer],
                    "argument_types": ["Buyer"],
                    "status": "extracted-hypothesis",
                    "confidence": 0.96,
                    "source_spans": [{"start": 0, "end": len(buyer)}],
                }
            )
        docs.append(
            bundle.validate_document(
                SemanticDocument.model_validate(
                    {
                        "document_id": doc_id,
                        "corpus_id": "purchases-corpus",
                        "source_text": text,
                        "parser": {
                            "model": "stage1-fixture",
                            "parser_version": "1",
                            "prompt_version": "1",
                            "ontology_versions": ["shop-v1"],
                        },
                        "entities": [
                            {
                                "id": buyer,
                                "type": "Buyer",
                                "span": {"start": 0, "end": len(buyer)},
                            },
                            {
                                "id": item,
                                "type": "Product",
                                "span": {
                                    "start": text.index(item),
                                    "end": text.index(item) + len(item),
                                },
                            },
                        ],
                        "assertions": assertions,
                    }
                )
            )
        )
    return docs


def _emit_docs(
    tmp_path: Path, bundle: OntologyBundle, docs: list[SemanticDocument]
) -> tuple[Path, Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "documents.jsonl"
    source.write_text(
        "".join(doc.canonical_json() + "\n" for doc in docs), encoding="utf-8"
    )
    atoms = tmp_path / "facts.metta"
    metadata = tmp_path / "metadata.metta"
    provenance = tmp_path / "provenance.jsonl"
    emit_petta(
        bundle=bundle,
        input_path=source,
        atoms_path=atoms,
        metadata_path=metadata,
        provenance_path=provenance,
    )
    return source, atoms, metadata, provenance


def test_acceptance_1_expected_patterns_depths_strategies_and_rare(
    tmp_path: Path,
) -> None:
    """Acceptance 1: depths 0-3 toy expectations, strategies A-D, and rare policy."""
    petta_root, miner_root = _runtime_roots()

    # 1A: Standalone raw purchases.metta across depths 0..3 with expected outputs.
    raw_atoms = tmp_path / "purchases.metta"
    raw_atoms.write_text(
        "(Buyer buyer1)\n(Purchased buyer1 item1)\n(Product item1)\n"
        "(Buyer buyer2)\n(Purchased buyer2 item2)\n(Product item2)\n",
        encoding="utf-8",
    )
    specs = (
        PredicateSpec("Buyer", (("Buyer",),)),
        PredicateSpec("Product", (("Product",),)),
        PredicateSpec("Purchased", (("Buyer",), ("Product",))),
    )
    # With allow_self_joins=False on this 1-to-1 toy dataset, repeated Purchased
    # self-joins are pruned pre-PeTTa and the exact 3 distinct-fact patterns remain.
    raw_by_depth: dict[int, dict[str, int]] = {}
    for depth in (0, 1, 2, 3):
        run = mine_support(
            atoms_path=raw_atoms,
            petta_root=petta_root,
            miner_root=miner_root,
            config=DiscoveryConfig(
                min_support=2,
                max_depth=depth,
                predicate_specs=specs,
                allow_self_joins=False,
            ),
        )
        raw_by_depth[depth] = {r.pattern: r.support for r in run.records}

    assert raw_by_depth[0] == {
        "(, (Buyer $v0) (Purchased $v0 $v1))": 2,
        "(, (Product $v0) (Purchased $v1 $v0))": 2,
    }
    assert raw_by_depth[1] == {
        "(, (Buyer $v0) (Purchased $v0 $v1))": 2,
        "(, (Product $v0) (Purchased $v1 $v0))": 2,
        "(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))": 2,
    }
    assert raw_by_depth[2] == raw_by_depth[1]
    assert raw_by_depth[3] == raw_by_depth[1]

    # With allow_parallel_self_joins=False (and allow_self_joins=True), pure
    # parallel self-joins like (Purchased $v0 $v1) (Purchased $v0 $v2) are pruned
    # pre-PeTTa while constrained repeated-predicate joins are preserved.
    parallel_pruned = mine_support(
        atoms_path=raw_atoms,
        petta_root=petta_root,
        miner_root=miner_root,
        config=DiscoveryConfig(
            min_support=2,
            max_depth=1,
            predicate_specs=specs,
            allow_parallel_self_joins=False,
        ),
    )
    assert parallel_pruned.summary is not None
    assert parallel_pruned.summary.candidates_rejected_constraints > 0
    assert "(, (Purchased $v0 $v1) (Purchased $v0 $v2))" not in {
        r.pattern for r in parallel_pruned.records
    }

    # 1B: 4-predicate document corpus reaches 4-clause patterns at depth 2 and
    # exercises all 4 growth strategies (seed_extension, motif_gluing,
    # bundle_expansion, direct_proposal) + rare exploration on real PeTTa.
    bundle = _purchases_bundle()
    docs = _purchases_documents(bundle, include_rare_vip=True)
    source, atoms, metadata, provenance = _emit_docs(tmp_path / "corpus", bundle, docs)

    # Strategies B (motif_gluing), C (bundle_expansion), and D (direct_proposal).
    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    target_bundle = BundleSpec(
        name="product-stock",
        clauses=("(Product@shop-v1 $p)", "(InStock@shop-v1 $p)"),
        depth_cost=1,
    )
    valid_prop = StructuredPatternProposal(
        proposal_id="buyer-product-direct",
        clauses=(
            ("Buyer@shop-v1", "$b"),
            ("Purchased@shop-v1", "$b", "$p"),
            ("Product@shop-v1", "$p"),
            ("InStock@shop-v1", "$p"),
        ),
    )
    invalid_prop = StructuredPatternProposal(
        proposal_id="bad-type-join",
        clauses=(("Buyer@shop-v1", "$x"), ("Product@shop-v1", "$x")),
    )
    multi_run = mine_admitted_support(
        bundle=bundle,
        documents_path=source,
        emitted_atoms_path=atoms,
        metadata_path=metadata,
        provenance_path=provenance,
        petta_root=petta_root,
        miner_root=miner_root,
        admitted_atoms_path=multi_dir / "admitted.metta",
        quarantine_path=multi_dir / "quarantine.jsonl",
        support_path=multi_dir / "support.jsonl",
        summary_path=multi_dir / "summary.json",
        config=DiscoveryConfig(
            min_support=2,
            max_depth=1,
            strategies=(
                "seed_extension",
                "motif_gluing",
                "bundle_expansion",
                "direct_proposal",
            ),
            bundles=(target_bundle,),
            proposals=(valid_prop, invalid_prop),
            allow_parallel_self_joins=False,
            rare_exploration=RareExplorationConfig(
                enabled=True,
                min_rare_support=1,
                policy="predicate_focus",
                target_predicates=("VIP",),
                max_rare_candidates=10,
            ),
        ),
    )
    assert multi_run.mining.summary is not None
    summary = multi_run.mining.summary
    assert summary.completed is True
    assert set(summary.strategies_used) >= {
        "seed_extension",
        "motif_gluing",
        "bundle_expansion",
        "direct_proposal",
    }
    assert any(
        row["proposal_id"] == "bad-type-join"
        and row["reason"] == "type_incompatible:$x"
        for row in summary.rejected_proposals
    )
    by_pattern = {rec.pattern: rec for rec in multi_run.mining.records}
    four_clause = (
        "(, (Buyer@shop-v1 $v0) (InStock@shop-v1 $v1) "
        "(Product@shop-v1 $v1) (Purchased@shop-v1 $v0 $v1))"
    )
    assert four_clause in by_pattern
    assert by_pattern[four_clause].support == 3
    # At least one rare VIP pattern was discovered with exploration_reason.
    rare_records = [r for r in multi_run.mining.records if r.discovery_mode == "rare"]
    assert rare_records
    assert all(
        r.support == 1
        and r.exploration_reason == "predicate_focus:VIP"
        and "VIP@shop-v1" in r.pattern
        for r in rare_records
    )

    exact_path = multi_dir / "exact.jsonl"
    acc, rej = recover_exact_matches(
        bundle=bundle,
        documents_path=source,
        atoms_path=multi_dir / "admitted.metta",
        provenance_path=provenance,
        admission_path=multi_run.admission.admission_path,
        support_path=multi_run.support_path,
        petta_root=petta_root,
        miner_root=miner_root,
        output_path=exact_path,
        rejected_path=multi_dir / "exact-rejected.jsonl",
        min_support=2,
    )
    assert acc >= 1
    assert acc + rej == len(multi_run.mining.records)
    records_path = multi_dir / "records.jsonl"
    built, rec_rej = build_pattern_records(
        bundle=bundle,
        documents_path=source,
        atoms_path=multi_dir / "admitted.metta",
        provenance_path=provenance,
        admission_path=multi_run.admission.admission_path,
        exact_path=exact_path,
        output_path=records_path,
        rejected_path=multi_dir / "records-rejected.jsonl",
    )
    assert built == acc and rec_rej == 0
    built_records = [
        PatternRecord.from_canonical_json(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        r.discovery_metadata is not None
        and r.discovery_metadata.get("generator_strategy") == "direct_proposal"
        and r.discovery_metadata.get("discovery_depth") == 0
        and r.cheap_features["clause_count"] == 4
        for r in built_records
    )
    assert any(
        r.discovery_metadata is not None
        and r.discovery_metadata["discovery_mode"] == "rare"
        and r.discovery_metadata["exploration_reason"] == "predicate_focus:VIP"
        and r.discovery_metadata["distinct_document_support"] == 1
        for r in built_records
    )


def test_acceptance_2_canonicalization_and_cross_strategy_dedup(
    tmp_path: Path,
) -> None:
    """Acceptance 2: alpha/order-equivalent candidates deduplicate across strategies."""
    petta_root, miner_root = _runtime_roots()
    atoms = tmp_path / "purchases.metta"
    atoms.write_text(
        "(Buyer b1)\n(Purchased b1 i1)\n(Product i1)\n"
        "(Buyer b2)\n(Purchased b2 i2)\n(Product i2)\n",
        encoding="utf-8",
    )
    run = mine_support(
        atoms_path=atoms,
        petta_root=petta_root,
        miner_root=miner_root,
        config=DiscoveryConfig(
            min_support=2,
            max_depth=1,
            strategies=(
                "seed_extension",
                "motif_gluing",
                "bundle_expansion",
                "direct_proposal",
            ),
            proposals=(
                StructuredPatternProposal(
                    proposal_id="reordered-alpha",
                    clauses=(
                        ("Product", "$z"),
                        ("Purchased", "$x", "$z"),
                        ("Buyer", "$x"),
                    ),
                ),
                StructuredPatternProposal(
                    proposal_id="dup-alpha",
                    clauses=(
                        ("Buyer", "$a"),
                        ("Product", "$b"),
                        ("Purchased", "$a", "$b"),
                    ),
                ),
            ),
        ),
    )
    patterns = [r.pattern for r in run.records]
    assert len(patterns) == len(set(patterns))
    assert "(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))" in patterns
    assert run.summary is not None
    assert run.summary.candidates_skipped_duplicate > 0


def test_acceptance_3_evidence_provenance_and_cross_doc_filtering(
    tmp_path: Path,
) -> None:
    """Acceptance 3: mixed intra/cross-doc handling and full metadata provenance."""
    petta_root, miner_root = _runtime_roots()
    bundle = OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "acc3",
            "bundle_version": "1",
            "ontology_versions": ["v1"],
            "types": ["Entity"],
            "predicates": [
                {"name": "P", "ontology_version": "v1", "argument_types": [["Entity"]]},
                {"name": "Q", "ontology_version": "v1", "argument_types": [["Entity"]]},
                {
                    "name": "OnlyDoc1",
                    "ontology_version": "v1",
                    "argument_types": [["Entity"]],
                },
                {
                    "name": "OnlyDoc2",
                    "ontology_version": "v1",
                    "argument_types": [["Entity"]],
                },
            ],
        }
    )
    docs = [
        bundle.validate_document(
            SemanticDocument.model_validate(
                {
                    "document_id": "doc-1",
                    "corpus_id": "c1",
                    "source_text": "e1 e2 e3.",
                    "parser": {
                        "model": "fixture",
                        "parser_version": "1",
                        "prompt_version": "1",
                        "ontology_versions": ["v1"],
                    },
                    "entities": [
                        {"id": "e1", "type": "Entity", "span": {"start": 0, "end": 2}},
                        {"id": "e2", "type": "Entity", "span": {"start": 3, "end": 5}},
                        {"id": "e3", "type": "Entity", "span": {"start": 6, "end": 8}},
                    ],
                    "assertions": [
                        {
                            "predicate": "P",
                            "arguments": ["e1"],
                            "argument_types": ["Entity"],
                            "status": "extracted-hypothesis",
                            "confidence": 0.9,
                            "source_spans": [{"start": 0, "end": 2}],
                        },
                        {
                            "predicate": "Q",
                            "arguments": ["e2"],
                            "argument_types": ["Entity"],
                            "status": "extracted-hypothesis",
                            "confidence": 0.9,
                            "source_spans": [{"start": 3, "end": 5}],
                        },
                        {
                            "predicate": "OnlyDoc1",
                            "arguments": ["e3"],
                            "argument_types": ["Entity"],
                            "status": "extracted-hypothesis",
                            "confidence": 0.9,
                            "source_spans": [{"start": 6, "end": 8}],
                        },
                    ],
                }
            )
        ),
        bundle.validate_document(
            SemanticDocument.model_validate(
                {
                    "document_id": "doc-2",
                    "corpus_id": "c1",
                    "source_text": "f1 f2 f3.",
                    "parser": {
                        "model": "fixture",
                        "parser_version": "1",
                        "prompt_version": "1",
                        "ontology_versions": ["v1"],
                    },
                    "entities": [
                        {"id": "f1", "type": "Entity", "span": {"start": 0, "end": 2}},
                        {"id": "f2", "type": "Entity", "span": {"start": 3, "end": 5}},
                        {"id": "f3", "type": "Entity", "span": {"start": 6, "end": 8}},
                    ],
                    "assertions": [
                        {
                            "predicate": "P",
                            "arguments": ["f1"],
                            "argument_types": ["Entity"],
                            "status": "extracted-hypothesis",
                            "confidence": 0.9,
                            "source_spans": [{"start": 0, "end": 2}],
                        },
                        {
                            "predicate": "Q",
                            "arguments": ["f2"],
                            "argument_types": ["Entity"],
                            "status": "extracted-hypothesis",
                            "confidence": 0.9,
                            "source_spans": [{"start": 3, "end": 5}],
                        },
                        {
                            "predicate": "OnlyDoc2",
                            "arguments": ["f3"],
                            "argument_types": ["Entity"],
                            "status": "extracted-hypothesis",
                            "confidence": 0.9,
                            "source_spans": [{"start": 6, "end": 8}],
                        },
                    ],
                }
            )
        ),
    ]
    source, atoms, metadata, provenance = _emit_docs(tmp_path / "src", bundle, docs)
    out = tmp_path / "out"
    out.mkdir()
    # Submit disconnected direct proposals: one mixed intra/cross, one cross-doc-only.
    run = mine_admitted_support(
        bundle=bundle,
        documents_path=source,
        emitted_atoms_path=atoms,
        metadata_path=metadata,
        provenance_path=provenance,
        petta_root=petta_root,
        miner_root=miner_root,
        admitted_atoms_path=out / "admitted.metta",
        quarantine_path=out / "quarantine.jsonl",
        support_path=out / "support.jsonl",
        config=DiscoveryConfig(
            min_support=1,
            max_depth=0,
            strategies=("direct_proposal",),
            require_shared_variable=False,
            proposals=(
                StructuredPatternProposal(
                    proposal_id="mixed-pq",
                    clauses=(("P@v1", "$a"), ("Q@v1", "$b")),
                ),
                StructuredPatternProposal(
                    proposal_id="cross-only",
                    clauses=(("OnlyDoc1@v1", "$a"), ("OnlyDoc2@v1", "$b")),
                ),
            ),
        ),
    )
    assert len(run.mining.records) == 2
    exact_out = out / "exact.jsonl"
    exact_rej = out / "exact-rejected.jsonl"
    assert recover_exact_matches(
        bundle=bundle,
        documents_path=source,
        atoms_path=out / "admitted.metta",
        provenance_path=provenance,
        admission_path=run.admission.admission_path,
        support_path=run.support_path,
        petta_root=petta_root,
        miner_root=miner_root,
        output_path=exact_out,
        rejected_path=exact_rej,
        min_support=1,
    ) == (1, 1)

    acc_row = json.loads(exact_out.read_text(encoding="utf-8"))
    assert acc_row["reported_support"] == 4
    assert acc_row["qualifying_support"] == 2
    assert acc_row["distinct_document_support"] == 2
    assert len(acc_row["excluded_bindings"]) == 2
    rej_row = json.loads(exact_rej.read_text(encoding="utf-8"))
    assert "crosses source documents" in rej_row["reason"]

    rec_out = out / "records.jsonl"
    assert build_pattern_records(
        bundle=bundle,
        documents_path=source,
        atoms_path=out / "admitted.metta",
        provenance_path=provenance,
        admission_path=run.admission.admission_path,
        exact_path=exact_out,
        output_path=rec_out,
        rejected_path=out / "records-rejected.jsonl",
    ) == (1, 0)
    record = PatternRecord.from_canonical_json(rec_out.read_text(encoding="utf-8"))
    assert record.generator_history == ("direct_proposal:mixed-pq",)
    assert record.discovery_metadata is not None
    assert record.discovery_metadata["discovery_depth"] == 0
    assert record.discovery_metadata["generator_strategy"] == "direct_proposal"
    assert record.discovery_metadata["raw_support"] == 4
    assert record.discovery_metadata["qualifying_support"] == 2
    assert record.discovery_metadata["distinct_document_support"] == 2
    assert record.discovery_metadata["evidence_validation_status"] == "verified"


def test_acceptance_4_resource_controls_real_petta(tmp_path: Path) -> None:
    """Acceptance 4: candidate, time, cancel, and empty-input resource controls."""
    petta_root, miner_root = _runtime_roots()
    atoms = tmp_path / "purchases.metta"
    atoms.write_text(
        "(Buyer b1)\n(Purchased b1 i1)\n(Product i1)\n"
        "(Buyer b2)\n(Purchased b2 i2)\n(Product i2)\n",
        encoding="utf-8",
    )

    # Candidate budget
    cand_run = mine_support(
        atoms_path=atoms,
        petta_root=petta_root,
        miner_root=miner_root,
        config=DiscoveryConfig(min_support=2, max_depth=2, max_candidates=6),
    )
    assert cand_run.summary is not None
    assert cand_run.summary.completed is False
    assert cand_run.summary.stopped_reason == "candidate_budget_exceeded"
    assert cand_run.summary.candidates_generated <= 6
    assert len(cand_run.records) >= 1

    # Time budget during real PeTTa execution
    time_run = mine_support(
        atoms_path=atoms,
        petta_root=petta_root,
        miner_root=miner_root,
        config=DiscoveryConfig(min_support=2, max_depth=2, time_budget_seconds=0.1),
    )
    assert time_run.summary is not None
    assert time_run.summary.completed is False
    assert time_run.summary.stopped_reason == "time_budget_exceeded"
    assert time_run.summary.child_processes_terminated >= 1

    # Mid-run cancellation kills PeTTa child process tree cleanly
    cancel = threading.Event()
    threading.Timer(0.15, cancel.set).start()
    t0 = time.monotonic()
    cancel_run = mine_support(
        atoms_path=atoms,
        petta_root=petta_root,
        miner_root=miner_root,
        config=DiscoveryConfig(min_support=2, max_depth=2),
        cancel_event=cancel,
    )
    assert time.monotonic() - t0 < 5.0
    assert cancel_run.summary is not None
    assert cancel_run.summary.completed is False
    assert cancel_run.summary.stopped_reason == "cancelled"
    assert cancel_run.summary.child_processes_terminated >= 1

    # Empty input fast path
    empty = tmp_path / "empty.metta"
    empty.write_text("; empty\n", encoding="utf-8")
    empty_run = mine_support(
        atoms_path=empty,
        petta_root=petta_root,
        miner_root=miner_root,
        config=DiscoveryConfig(min_support=2, max_depth=2),
    )
    assert empty_run.records == ()
    assert empty_run.summary is not None
    assert empty_run.summary.completed is True
    assert empty_run.summary.stopped_reason == "empty_input"


def test_acceptance_5_reproducible_discovery(tmp_path: Path) -> None:
    """Acceptance 5: repeated runs produce identical normalized results."""
    petta_root, miner_root = _runtime_roots()
    bundle = _purchases_bundle()
    docs = _purchases_documents(bundle, include_rare_vip=True)
    source, atoms, metadata, provenance = _emit_docs(tmp_path / "src", bundle, docs)
    cfg = DiscoveryConfig(
        min_support=2,
        max_depth=1,
        strategies=("seed_extension", "motif_gluing", "bundle_expansion"),
        allow_parallel_self_joins=False,
        rare_exploration=RareExplorationConfig(
            enabled=True,
            min_rare_support=1,
            policy="predicate_focus",
            target_predicates=("VIP",),
        ),
    )

    outputs: list[tuple[bytes, bytes, bytes, dict[str, object]]] = []
    for idx in (1, 2):
        run_dir = tmp_path / f"run-{idx}"
        run_dir.mkdir()
        admitted = run_dir / "admitted.metta"
        support = run_dir / "support.jsonl"
        summary_file = run_dir / "summary.json"
        admitted_run = mine_admitted_support(
            bundle=bundle,
            documents_path=source,
            emitted_atoms_path=atoms,
            metadata_path=metadata,
            provenance_path=provenance,
            petta_root=petta_root,
            miner_root=miner_root,
            admitted_atoms_path=admitted,
            quarantine_path=run_dir / "quarantine.jsonl",
            support_path=support,
            summary_path=summary_file,
            config=cfg,
        )
        exact = run_dir / "exact.jsonl"
        recover_exact_matches(
            bundle=bundle,
            documents_path=source,
            atoms_path=admitted,
            provenance_path=provenance,
            admission_path=admitted_run.admission.admission_path,
            support_path=support,
            petta_root=petta_root,
            miner_root=miner_root,
            output_path=exact,
            rejected_path=run_dir / "exact-rejected.jsonl",
            min_support=2,
        )
        records = run_dir / "records.jsonl"
        build_pattern_records(
            bundle=bundle,
            documents_path=source,
            atoms_path=admitted,
            provenance_path=provenance,
            admission_path=admitted_run.admission.admission_path,
            exact_path=exact,
            output_path=records,
            rejected_path=run_dir / "records-rejected.jsonl",
        )
        summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
        summary_data.pop("elapsed_seconds", None)
        summary_data.pop("peak_rss_mb", None)
        outputs.append(
            (
                support.read_bytes(),
                exact.read_bytes(),
                records.read_bytes(),
                summary_data,
            )
        )
        assert admitted_run.mining.petta_revision
        assert admitted_run.mining.miner_revision
        assert admitted_run.mining.graph_sha256

    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1] == outputs[1][1]
    assert outputs[0][2] == outputs[1][2]
    assert outputs[0][3] == outputs[1][3]
    # Also ensure write_support_jsonl and write_discovery_summary work directly.
    extra = mine_support(
        atoms_path=atoms, petta_root=petta_root, miner_root=miner_root, config=cfg
    )
    write_support_jsonl(extra, tmp_path / "extra.support.jsonl")
    write_discovery_summary(extra, tmp_path / "extra.summary.json")

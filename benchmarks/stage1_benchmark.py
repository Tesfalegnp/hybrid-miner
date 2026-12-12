"""Reproducible Stage 1 benchmark for depth 0-3 discovery and budgets."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import tracemalloc
from pathlib import Path

from hybrid_miner.contracts import PatternRecord, SemanticDocument
from hybrid_miner.emission.emit_petta import emit_petta
from hybrid_miner.mining.admitted_support import mine_admitted_support
from hybrid_miner.mining.build_pattern_records import build_pattern_records
from hybrid_miner.mining.canonicalize_patterns import canonicalize_pattern
from hybrid_miner.mining.exact_matches import recover_exact_matches
from hybrid_miner.ontology import OntologyBundle


def _benchmark_bundle() -> OntologyBundle:
    return OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "stage1-benchmark",
            "bundle_version": "1",
            "ontology_versions": ["bench-v1"],
            "types": ["Event", "Entity", "Item"],
            "predicates": [
                {
                    "name": "Event",
                    "ontology_version": "bench-v1",
                    "argument_types": [["Event"]],
                },
                {
                    "name": "Agent",
                    "ontology_version": "bench-v1",
                    "argument_types": [["Event"], ["Entity"]],
                },
                {
                    "name": "Person",
                    "ontology_version": "bench-v1",
                    "argument_types": [["Entity"]],
                },
                {
                    "name": "Theme",
                    "ontology_version": "bench-v1",
                    "argument_types": [["Event"], ["Item"]],
                },
                {
                    "name": "Item",
                    "ontology_version": "bench-v1",
                    "argument_types": [["Item"]],
                },
            ],
        }
    )


def _benchmark_documents(bundle: OntologyBundle, count: int) -> list[SemanticDocument]:
    docs: list[SemanticDocument] = []
    for index in range(1, count + 1):
        actor = f"actor{index}"
        event = f"event{index}"
        item = f"item{index}"
        text = f"{actor} handled {item} in {event}."
        docs.append(
            bundle.validate_document(
                SemanticDocument.model_validate(
                    {
                        "document_id": f"doc-{index:02d}",
                        "corpus_id": "stage1-bench",
                        "source_text": text,
                        "parser": {
                            "model": "benchmark-fixture",
                            "parser_version": "1",
                            "prompt_version": "1",
                            "ontology_versions": ["bench-v1"],
                        },
                        "entities": [
                            {
                                "id": actor,
                                "type": "Entity",
                                "span": {
                                    "start": text.index(actor),
                                    "end": text.index(actor) + len(actor),
                                },
                            },
                            {
                                "id": event,
                                "type": "Event",
                                "span": {
                                    "start": text.index(event),
                                    "end": text.index(event) + len(event),
                                },
                            },
                            {
                                "id": item,
                                "type": "Item",
                                "span": {
                                    "start": text.index(item),
                                    "end": text.index(item) + len(item),
                                },
                            },
                        ],
                        "assertions": [
                            {
                                "predicate": "Event",
                                "arguments": [event],
                                "argument_types": ["Event"],
                                "status": "extracted-hypothesis",
                                "confidence": 0.95,
                                "source_spans": [
                                    {
                                        "start": text.index(event),
                                        "end": text.index(event) + len(event),
                                    }
                                ],
                            },
                            {
                                "predicate": "Agent",
                                "arguments": [event, actor],
                                "argument_types": ["Event", "Entity"],
                                "status": "extracted-hypothesis",
                                "confidence": 0.9,
                                "source_spans": [{"start": 0, "end": len(text)}],
                            },
                            {
                                "predicate": "Person",
                                "arguments": [actor],
                                "argument_types": ["Entity"],
                                "status": "extracted-hypothesis",
                                "confidence": 0.92,
                                "source_spans": [
                                    {
                                        "start": text.index(actor),
                                        "end": text.index(actor) + len(actor),
                                    }
                                ],
                            },
                            {
                                "predicate": "Theme",
                                "arguments": [event, item],
                                "argument_types": ["Event", "Item"],
                                "status": "extracted-hypothesis",
                                "confidence": 0.88,
                                "source_spans": [{"start": 0, "end": len(text)}],
                            },
                            {
                                "predicate": "Item",
                                "arguments": [item],
                                "argument_types": ["Item"],
                                "status": "extracted-hypothesis",
                                "confidence": 0.91,
                                "source_spans": [
                                    {
                                        "start": text.index(item),
                                        "end": text.index(item) + len(item),
                                    }
                                ],
                            },
                        ],
                    }
                )
            )
        )
    return docs


def benchmark_canonicalization() -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for clauses_count in (2, 4, 6, 8, 10, 12):
        clauses = [f"(Link@bench-v1 $v{i} $v{i + 1})" for i in range(clauses_count)]
        pattern = "(, " + " ".join(clauses) + ")"
        reversed_pattern = "(, " + " ".join(reversed(clauses)) + ")"
        t0 = time.perf_counter()
        canon = canonicalize_pattern(pattern)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert canon == canonicalize_pattern(reversed_pattern)
        results.append({"clauses": clauses_count, "time_ms": round(dt_ms, 3)})
    return results


def run_benchmark(
    *,
    petta_root: Path,
    miner_root: Path,
    doc_count: int = 4,
    min_support: int = 2,
) -> dict[str, object]:
    bundle = _benchmark_bundle()
    docs = _benchmark_documents(bundle, doc_count)
    depth_runs: list[dict[str, object]] = []
    budget_runs: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="hybrid-miner-bench-") as tmp:
        root = Path(tmp)
        source = root / "documents.jsonl"
        source.write_text(
            "".join(doc.canonical_json() + "\n" for doc in docs), encoding="utf-8"
        )
        atoms = root / "facts.metta"
        metadata = root / "metadata.metta"
        provenance = root / "provenance.jsonl"
        emit_petta(
            bundle=bundle,
            input_path=source,
            atoms_path=atoms,
            metadata_path=metadata,
            provenance_path=provenance,
        )

        for depth in (0, 1, 2, 3):
            run_dir = root / f"depth-{depth}"
            run_dir.mkdir()
            admitted = run_dir / "admitted.metta"
            support = run_dir / "support.jsonl"
            exact = run_dir / "exact.jsonl"
            records_path = run_dir / "records.jsonl"

            tracemalloc.start()
            t0 = time.perf_counter()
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
                min_support=min_support,
                max_depth=depth,
            )
            mine_s = time.perf_counter() - t0
            _, py_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            t1 = time.perf_counter()
            exact_acc, exact_rej = recover_exact_matches(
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
                min_support=min_support,
            )
            exact_s = time.perf_counter() - t1

            t2 = time.perf_counter()
            rec_acc, rec_rej = build_pattern_records(
                bundle=bundle,
                documents_path=source,
                atoms_path=admitted,
                provenance_path=provenance,
                admission_path=admitted_run.admission.admission_path,
                exact_path=exact,
                output_path=records_path,
                rejected_path=run_dir / "records-rejected.jsonl",
            )
            rec_s = time.perf_counter() - t2

            records = [
                PatternRecord.from_canonical_json(line)
                for line in records_path.read_text(encoding="utf-8").splitlines()
            ]
            assert len(records) == rec_acc == exact_acc
            assert rec_rej == 0
            max_clauses = max(
                (r.cheap_features["clause_count"] for r in records), default=0
            )
            for record in records:
                assert len(record.provenance.source_document_ids) >= min_support
                assert record.expensive_endpoint is not None
                assert record.expensive_endpoint["observed_support"] >= min_support

            summary = admitted_run.mining.summary
            assert summary is not None
            depth_runs.append(
                {
                    "depth": depth,
                    "completed": summary.completed,
                    "stopped_reason": summary.stopped_reason,
                    "candidates_generated": summary.candidates_generated,
                    "candidates_evaluated": summary.candidates_evaluated,
                    "unique_supported_patterns": len(admitted_run.mining.records),
                    "exact_accepted": exact_acc,
                    "exact_rejected": exact_rej,
                    "records_built": rec_acc,
                    "max_clauses_verified": max_clauses,
                    "mine_seconds": round(mine_s, 3),
                    "exact_seconds": round(exact_s, 3),
                    "records_seconds": round(rec_s, 3),
                    "total_seconds": round(mine_s + exact_s + rec_s, 3),
                    "python_traced_peak_mib": round(py_peak_bytes / (1024 * 1024), 3),
                    "process_rss_mib": round(summary.peak_rss_mb or 0.0, 2),
                }
            )

        budget_scenarios: tuple[tuple[str, int | None, float | None], ...] = (
            ("candidate_budget_20", 20, None),
            ("time_budget_0_5s", None, 0.5),
        )
        for label, cap, time_cap in budget_scenarios:
            b_dir = root / label
            b_dir.mkdir()
            admitted_run = mine_admitted_support(
                bundle=bundle,
                documents_path=source,
                emitted_atoms_path=atoms,
                metadata_path=metadata,
                provenance_path=provenance,
                petta_root=petta_root,
                miner_root=miner_root,
                admitted_atoms_path=b_dir / "admitted.metta",
                quarantine_path=b_dir / "quarantine.jsonl",
                support_path=b_dir / "support.jsonl",
                min_support=min_support,
                max_depth=3,
                max_candidates=cap,
                time_budget_seconds=time_cap,
            )
            summary = admitted_run.mining.summary
            assert summary is not None
            budget_runs.append(
                {
                    "scenario": label,
                    "completed": summary.completed,
                    "stopped_reason": summary.stopped_reason,
                    "depth_reached": summary.depth_reached,
                    "candidates_generated": summary.candidates_generated,
                    "candidates_evaluated": summary.candidates_evaluated,
                    "unique_supported_patterns": len(admitted_run.mining.records),
                    "candidates_skipped_budget": summary.candidates_skipped_budget,
                    "frontier_not_expanded": summary.frontier_not_expanded,
                    "elapsed_seconds": round(summary.elapsed_seconds, 3),
                }
            )

    return {
        "documents": doc_count,
        "facts": doc_count * 5,
        "min_support": min_support,
        "canonicalization_scaling": benchmark_canonicalization(),
        "depth_comparison": depth_runs,
        "budget_controls": budget_runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 benchmark")
    parser.add_argument(
        "--petta-root",
        type=Path,
        default=Path(os.environ.get("PETTA_ROOT", "../PeTTa")),
    )
    parser.add_argument(
        "--miner-root",
        type=Path,
        default=Path(os.environ.get("MINER_ROOT", "./hyperon-miner")),
    )
    parser.add_argument("--docs", type=int, default=4)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    report = run_benchmark(
        petta_root=args.petta_root,
        miner_root=args.miner_root,
        doc_count=args.docs,
        min_support=args.min_support,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

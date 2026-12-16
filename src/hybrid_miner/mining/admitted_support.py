"""Mine support from facts admitted by the PeTTa ingress gate."""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from hybrid_miner.ingestion.petta_gate import GateResult, gate_emitted_facts
from hybrid_miner.mining.pattern_growth import PredicateSpec
from hybrid_miner.mining.pattern_predicates import pattern_predicates
from hybrid_miner.mining.petta_runner import (
    DiscoveryConfig,
    MiningRun,
    add_discovery_cli_arguments,
    discovery_config_from_cli_args,
    mine_support,
    write_discovery_summary,
    write_support_jsonl,
)
from hybrid_miner.ontology import OntologyBundle


class AdmissionRejected(ValueError):
    """No graph survived admission; no mining run was started."""


@dataclass(frozen=True, slots=True)
class AdmittedSupportRun:
    admission: GateResult
    mining: MiningRun
    support_path: Path


def predicate_specs_from_bundle(bundle: OntologyBundle) -> tuple[PredicateSpec, ...]:
    """Compile pre-evaluation structural/type specs from an OntologyBundle."""

    heads = pattern_predicates(bundle)
    signatures = bundle.signatures()
    specs: list[PredicateSpec] = []
    for head, predicate in sorted(heads.items()):
        if predicate.rule:
            specs.append(PredicateSpec(head=head, is_rule=True))
        elif predicate.provisional:
            specs.append(PredicateSpec(head=head, provisional=True))
        else:
            sig = signatures[predicate.name]
            specs.append(
                PredicateSpec(
                    head=head,
                    argument_types=tuple(tuple(sorted(pos)) for pos in sig),
                    arity=len(sig),
                )
            )
    return tuple(specs)


def mine_admitted_support(
    *,
    bundle: OntologyBundle,
    documents_path: str | Path,
    emitted_atoms_path: str | Path,
    metadata_path: str | Path,
    provenance_path: str | Path,
    petta_root: str | Path,
    miner_root: str | Path,
    admitted_atoms_path: str | Path,
    quarantine_path: str | Path,
    support_path: str | Path,
    admission_path: str | Path | None = None,
    min_support: int = 2,
    max_depth: int = 0,
    max_candidates: int | None = None,
    time_budget_seconds: float | None = None,
    max_memory_mb: int | None = None,
    config: DiscoveryConfig | None = None,
    cancel_event: threading.Event | None = None,
    summary_path: str | Path | None = None,
    swipl: str = "swipl",
    timeout_seconds: int = 120,
) -> AdmittedSupportRun:
    """Admit emitted facts, then mine only the returned admitted graph.

    This is the integrated entry point. The raw-graph mining CLI remains
    available separately for standalone use of hybrid-miner.
    """

    cfg = (
        config
        if config is not None
        else DiscoveryConfig(
            min_support=min_support,
            max_depth=max_depth,
            max_candidates=max_candidates,
            time_budget_seconds=time_budget_seconds,
            max_memory_mb=max_memory_mb,
        )
    )
    if not cfg.predicate_specs:
        cfg = replace(cfg, predicate_specs=predicate_specs_from_bundle(bundle))

    manifest = (
        Path(admission_path)
        if admission_path is not None
        else Path(admitted_atoms_path).with_suffix(".admission.json")
    )
    paths: tuple[str | Path, ...] = (
        documents_path,
        emitted_atoms_path,
        metadata_path,
        provenance_path,
        admitted_atoms_path,
        quarantine_path,
        support_path,
        manifest,
    )
    if summary_path is not None:
        paths += (summary_path,)
    if len({Path(path).resolve() for path in paths}) != len(paths):
        raise ValueError("integrated mining input and output paths must differ")
    output = Path(support_path)
    if output.exists():
        raise FileExistsError(f"support output already exists: {output}")
    if summary_path is not None and Path(summary_path).exists():
        raise FileExistsError(f"summary output already exists: {summary_path}")

    admission = gate_emitted_facts(
        bundle=bundle,
        documents_path=documents_path,
        admission_path=manifest,
        atoms_path=emitted_atoms_path,
        metadata_path=metadata_path,
        provenance_path=provenance_path,
        petta_root=petta_root,
        accepted_path=admitted_atoms_path,
        rejected_path=quarantine_path,
        swipl=swipl,
        timeout_seconds=timeout_seconds,
    )
    if not admission.facts:
        raise AdmissionRejected(
            f"PeTTa admitted no facts; mining did not start. "
            f"Inspect {admission.rejected_path}"
        )

    mining = mine_support(
        atoms_path=admission.atoms_path,
        petta_root=petta_root,
        miner_root=miner_root,
        min_support=cfg.min_support,
        max_depth=cfg.max_depth,
        max_candidates=cfg.max_candidates,
        time_budget_seconds=cfg.time_budget_seconds,
        max_memory_mb=cfg.max_memory_mb,
        config=cfg,
        cancel_event=cancel_event,
        swipl=swipl,
        timeout_seconds=timeout_seconds,
    )
    written = write_support_jsonl(mining, output)
    if summary_path is not None:
        write_discovery_summary(mining, summary_path)
    return AdmittedSupportRun(admission, mining, written)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_miner.mining.admitted_support"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--admission-output", type=Path)
    parser.add_argument("--emitted-atoms", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--petta-root", type=Path, required=True)
    parser.add_argument("--miner-root", type=Path, required=True)
    parser.add_argument("--admitted-output", type=Path, required=True)
    parser.add_argument("--quarantine-output", type=Path, required=True)
    parser.add_argument("--support-output", type=Path, required=True)
    add_discovery_cli_arguments(parser)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--swipl", default="swipl")
    options = parser.parse_args(argv)
    try:
        config = discovery_config_from_cli_args(options)
        result = mine_admitted_support(
            bundle=OntologyBundle.load_json(options.bundle),
            documents_path=options.documents,
            admission_path=options.admission_output,
            emitted_atoms_path=options.emitted_atoms,
            metadata_path=options.metadata,
            provenance_path=options.provenance,
            petta_root=options.petta_root,
            miner_root=options.miner_root,
            admitted_atoms_path=options.admitted_output,
            quarantine_path=options.quarantine_output,
            support_path=options.support_output,
            config=config,
            summary_path=options.summary_output,
            swipl=options.swipl,
        )
    except AdmissionRejected as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        f"PeTTa admitted: {result.admission.accepted} evidence entries, "
        f"{result.admission.facts} facts -> {result.admission.atoms_path}"
    )
    print(f"Support records: {len(result.mining.records)} -> {result.support_path}")
    if result.mining.summary is not None:
        print(
            f"Discovery summary: depth={result.mining.summary.depth_reached}/"
            f"{result.mining.summary.max_depth_requested}, "
            f"stopped_reason={result.mining.summary.stopped_reason}, "
            f"evaluated={result.mining.summary.candidates_evaluated}, "
            f"rejected_support={result.mining.summary.candidates_rejected_support}, "
            f"rejected_constraints="
            f"{result.mining.summary.candidates_rejected_constraints}, "
            f"skipped_budget={result.mining.summary.candidates_skipped_budget}"
        )
    print(
        f"Documents: {result.admission.accepted_documents} accepted, "
        f"{result.admission.rejected_documents} quarantined"
    )
    print(f"Admission selection: {result.admission.admission_path}")
    print(f"Graph SHA-256: {result.mining.graph_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

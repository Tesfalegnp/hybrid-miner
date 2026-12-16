"""Mine a standalone fact graph without requiring extraction artifacts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from hybrid_miner.mining.petta_runner import (
    add_discovery_cli_arguments,
    discovery_config_from_cli_args,
    mine_support,
    write_discovery_summary,
    write_support_jsonl,
)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argparse.ArgumentParser(
        prog="python -m hybrid_miner.mining",
        description=(
            "Mine a standalone MeTTa fact graph using the pinned Hyperon Miner "
            "baseline with configurable growth strategies, constraints, rare "
            "exploration, and resource budgets. No ontology bundle or parser "
            "provenance is required; results do not attest semantic admission."
        ),
    )
    arguments.add_argument(
        "--atoms", type=Path, required=True, help="caller-prepared MeTTa fact graph"
    )
    arguments.add_argument("--petta-root", type=Path, required=True)
    arguments.add_argument("--miner-root", type=Path, required=True)
    arguments.add_argument("--output", type=Path, required=True)
    add_discovery_cli_arguments(arguments)
    arguments.add_argument("--summary-output", type=Path)
    arguments.add_argument("--swipl", default="swipl")
    options = arguments.parse_args(argv)
    try:
        config = discovery_config_from_cli_args(options)
        run = mine_support(
            atoms_path=options.atoms,
            petta_root=options.petta_root,
            miner_root=options.miner_root,
            config=config,
            swipl=options.swipl,
        )
        output = write_support_jsonl(run, options.output)
        if options.summary_output is not None:
            write_discovery_summary(run, options.summary_output)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Support records: {len(run.records)} -> {output}")
    if run.summary is not None:
        print(
            f"Discovery summary: depth={run.summary.depth_reached}/"
            f"{run.summary.max_depth_requested}, "
            f"stopped_reason={run.summary.stopped_reason}, "
            f"evaluated={run.summary.candidates_evaluated}, "
            f"rejected_support={run.summary.candidates_rejected_support}, "
            f"rejected_constraints={run.summary.candidates_rejected_constraints}, "
            f"skipped_budget={run.summary.candidates_skipped_budget}"
        )
    print(f"Graph SHA-256: {run.graph_sha256}")
    print(f"PeTTa revision: {run.petta_revision}")
    print(f"Hyperon Miner revision: {run.miner_revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

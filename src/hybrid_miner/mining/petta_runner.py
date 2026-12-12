"""Execute the support-count baseline on a caller-supplied PeTTa fact graph.

This layer has no SemanticDocument, ontology-bundle, or extraction-provenance
dependency. Semantic-document admission is provided by admitted_support.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hybrid_miner.mining.canonicalize_patterns import (
    Expression,
    canonicalize_clauses,
    canonicalize_pattern,
    parse_expression,
)

_MINER_MODULES = (
    "experiments/utils/surp-utils/boost_petta.py",
    "experiments/utils/common-utils",
    "experiments/utils/index_to_var",
    "experiments/utils/constants",
    "experiments/utils/TruthValue",
    "experiments/utils/surp-utils/partition-metta",
    "experiments/utils/surp-utils/binomialMetta",
    "experiments/utils/surp-utils/beta-dist",
    "experiments/utils/surp-utils/surp-utils",
    "experiments/utils/surp-utils/IIsurp_utils",
    "experiments/utils/sort",
    "experiments/utils/variable-combinations",
    "experiments/utils/surp-utils/blk-abstractness",
    "experiments/utils/remove_useless_clauses",
    "experiments/utils/surp-utils/eq-prob-petta",
    "experiments/utils/surp-utils/bs-utils",
    "experiments/utils/surp-utils/jsd-helper",
    "experiments/truth-values/est-tv",
    "experiments/truth-values/emp-tv",
    "experiments/surprisingness/emp-prob",
    "experiments/surprisingness/isurp",
    "experiments/surprisingness/isurp-old",
    "experiments/surprisingness/jsd",
    "experiments/surprisingness/IIsurp-old",
    "experiments/frequent-pattern-miner/valuation",
    "experiments/frequent-pattern-miner/shallow-abstractions",
    "experiments/frequent-pattern-miner/specialization",
    "experiments/frequent-pattern-miner/candidate",
    "experiments/frequent-pattern-miner/conjunction-expansion",
    "experiments/frequent-pattern-miner/frequent-pattern-miner-generic",
    "experiments/pattern-miner/pattern-miner",
)
_SUPPORT = re.compile(r"^\(supportOf (?P<pattern>.+) (?P<support>\d+)\)$")
_SEED = re.compile(r"^\(SeedPattern (?P<pattern>.+) (?P<support>\d+)\)$")
_CANDIDATE_SUPPORT = re.compile(
    r"^\(CandidateSupport (?P<index>\d+) (?P<support>\d+)\)$"
)


@dataclass(frozen=True, slots=True)
class SupportCount:
    pattern: str
    support: int


@dataclass(frozen=True, slots=True)
class MiningRun:
    """Raw support counts with runtime revisions and graph digest."""

    records: tuple[SupportCount, ...]
    graph_sha256: str
    petta_revision: str
    miner_revision: str
    max_depth: int = 0


def _revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _runner_source(
    miner_root: Path,
    atoms: Path,
    min_support: int,
    *,
    include_seeds: bool = False,
) -> str:
    # Upstream depth zero performs the base conjunction expansion (two clauses
    # for atomic seeds). It is not a switch that disables conjunction mining.
    imports = [
        f"!(import! &self {(miner_root / module).as_posix()})"
        for module in _MINER_MODULES
    ]
    queries = [
        f"!(pattern-miner &res &db $x {min_support} 0 none none none True)",
    ]
    if include_seeds:
        queries.append(
            "!(match &cndpspace (CandidatePattern $p $c) "
            "(SeedPattern (replacev $p) $c))"
        )
    queries.append("!(get-atoms &res)")
    return "\n".join(
        [
            *imports,
            f"!(import! &db {atoms.as_posix()})",
            "!(bind! &res (new-space))",
            *queries,
            "",
        ]
    )


def _expression_variables(expression: Expression) -> tuple[str, ...]:
    ordered: list[str] = []

    def visit(node: Expression) -> None:
        if isinstance(node, tuple):
            for item in node:
                visit(item)
        elif node.startswith("$") and node not in ordered:
            ordered.append(node)

    visit(expression)
    return tuple(ordered)


def _substitute_variables(
    expression: Expression, mapping: dict[str, str]
) -> Expression:
    if isinstance(expression, tuple):
        return tuple(_substitute_variables(item, mapping) for item in expression)
    if expression.startswith("$"):
        return mapping.get(expression, expression)
    return expression


def _expand_frontier(
    frontier: Sequence[str], seeds: Sequence[str]
) -> tuple[str, ...]:
    """Expand canonical k-clause frontier patterns by one linked seed clause."""

    candidates: set[str] = set()
    parsed_seeds: list[tuple[Expression, tuple[str, ...]]] = []
    for seed in seeds:
        seed_expr = parse_expression(seed)
        seed_vars = _expression_variables(seed_expr)
        if seed_vars:
            parsed_seeds.append((seed_expr, seed_vars))

    for pattern in frontier:
        parsed = parse_expression(pattern)
        if not isinstance(parsed, tuple):
            continue
        clauses: tuple[Expression, ...] = (
            parsed[1:] if parsed[0] == "," else (parsed,)
        )
        frontier_vars = _expression_variables(parsed)
        if not frontier_vars:
            continue
        clause_set = set(clauses)
        link_choices: tuple[str | None, ...] = (*frontier_vars, None)
        for seed_expr, seed_vars in parsed_seeds:
            for assignment in itertools.product(link_choices, repeat=len(seed_vars)):
                if not any(choice is not None for choice in assignment):
                    continue
                mapping: dict[str, str] = {}
                fresh_index = 0
                for seed_var, choice in zip(seed_vars, assignment, strict=True):
                    if choice is not None:
                        mapping[seed_var] = choice
                    else:
                        candidate_name = f"$__fresh_{fresh_index}"
                        while candidate_name in frontier_vars:
                            fresh_index += 1
                            candidate_name = f"$__fresh_{fresh_index}"
                        mapping[seed_var] = candidate_name
                        fresh_index += 1
                linked_clause = _substitute_variables(seed_expr, mapping)
                if linked_clause in clause_set:
                    continue
                candidates.add(canonicalize_clauses((*clauses, linked_clause)))
    return tuple(sorted(candidates))


def _support_eval_source(atoms: Path, candidates: Sequence[str]) -> str:
    lines = [f"!(import! &db {atoms.as_posix()})"]
    for index, pattern in enumerate(candidates):
        lines.append(
            f"!(let $n (size-atom (collapse (match &db {pattern} 1))) "
            f"(CandidateSupport {index} $n))"
        )
    lines.append("")
    return "\n".join(lines)


def _evaluate_candidate_supports(
    candidates: Sequence[str],
    *,
    atoms: Path,
    main: Path,
    min_support: int,
    swipl: str,
    timeout_seconds: int,
) -> dict[str, int]:
    if not candidates:
        return {}
    with tempfile.TemporaryDirectory(prefix="hybrid-miner-eval-") as temporary:
        script = Path(temporary) / "eval.metta"
        script.write_text(_support_eval_source(atoms, candidates), encoding="utf-8")
        result = subprocess.run(
            [
                swipl,
                "--stack_limit=8g",
                "-q",
                "-s",
                str(main),
                "--",
                str(script),
                "--silent",
            ],
            cwd=temporary,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    if result.returncode:
        raise RuntimeError(
            f"PeTTa candidate evaluation exited {result.returncode}: "
            f"{result.stderr.strip()}\n{result.stdout[-2000:]}"
        )
    supported: dict[str, int] = {}
    for line in result.stdout.splitlines():
        match = _CANDIDATE_SUPPORT.fullmatch(line.strip())
        if match is None:
            continue
        index = int(match.group("index"))
        if index >= len(candidates):
            raise ValueError(f"unexpected candidate support index: {index}")
        support = int(match.group("support"))
        if support >= min_support:
            pattern = candidates[index]
            previous = supported.setdefault(pattern, support)
            if previous != support:
                raise ValueError(f"conflicting support counts for {pattern}")
    return supported


def mine_support(
    *,
    atoms_path: str | Path,
    petta_root: str | Path,
    miner_root: str | Path,
    min_support: int = 2,
    max_depth: int = 0,
    swipl: str = "swipl",
    timeout_seconds: int = 120,
) -> MiningRun:
    """Mine an already prepared graph without asserting semantic admission."""

    if min_support < 1:
        raise ValueError("min_support must be positive")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a non-negative integer")
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive")
    atoms = Path(atoms_path).resolve()
    petta = Path(petta_root).resolve()
    miner = Path(miner_root).resolve()
    main = petta / "src" / "main.pl"
    if not atoms.is_file():
        raise FileNotFoundError(f"PeTTa fact graph not found: {atoms}")
    if not main.is_file():
        raise FileNotFoundError(f"PeTTa entry point not found: {main}")
    if not (miner / "experiments" / "pattern-miner" / "pattern-miner.metta").is_file():
        raise FileNotFoundError(f"Hyperon Miner checkout not found: {miner}")
    graph_sha256 = hashlib.sha256(atoms.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory(prefix="hybrid-miner-") as temporary:
        script = Path(temporary) / "run.metta"
        script.write_text(
            _runner_source(miner, atoms, min_support, include_seeds=max_depth > 0),
            encoding="utf-8",
        )
        result = subprocess.run(
            [
                swipl,
                "--stack_limit=8g",
                "-q",
                "-s",
                str(main),
                "--",
                str(script),
                "--silent",
            ],
            cwd=temporary,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    if result.returncode:
        raise RuntimeError(
            f"PeTTa miner exited {result.returncode}: "
            f"{result.stderr.strip()}\n{result.stdout[-2000:]}"
        )
    support_by_pattern: dict[str, int] = {}
    seeds: set[str] = set()
    for line in result.stdout.splitlines():
        stripped = line.strip()
        seed_match = _SEED.fullmatch(stripped)
        if seed_match is not None:
            if int(seed_match.group("support")) >= min_support:
                seeds.add(canonicalize_pattern(seed_match.group("pattern")))
            continue
        match = _SUPPORT.fullmatch(stripped)
        if match is None:
            continue
        pattern = canonicalize_pattern(match.group("pattern"))
        support = int(match.group("support"))
        previous = support_by_pattern.setdefault(pattern, support)
        if previous != support:
            raise ValueError(f"conflicting support counts for {pattern}")

    if max_depth > 0 and support_by_pattern and seeds:
        sorted_seeds = tuple(sorted(seeds))
        frontier: tuple[str, ...] = tuple(sorted(support_by_pattern))
        seen_candidates: set[str] = set(support_by_pattern)
        for _ in range(1, max_depth + 1):
            if not frontier:
                break
            candidates = tuple(
                candidate
                for candidate in _expand_frontier(frontier, sorted_seeds)
                if candidate not in seen_candidates
            )
            if not candidates:
                break
            seen_candidates.update(candidates)
            next_supported = _evaluate_candidate_supports(
                candidates,
                atoms=atoms,
                main=main,
                min_support=min_support,
                swipl=swipl,
                timeout_seconds=timeout_seconds,
            )
            for pattern, support in next_supported.items():
                previous = support_by_pattern.setdefault(pattern, support)
                if previous != support:
                    raise ValueError(f"conflicting support counts for {pattern}")
            frontier = tuple(sorted(next_supported))

    records = tuple(
        SupportCount(pattern, support_by_pattern[pattern])
        for pattern in sorted(support_by_pattern)
    )
    return MiningRun(
        records,
        graph_sha256,
        _revision(petta),
        _revision(miner),
        max_depth=max_depth,
    )


def write_support_jsonl(run: MiningRun, output_path: str | Path) -> Path:
    """Persist observed support records without overwriting prior runs."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as writer:
        for record in run.records:
            writer.write(
                json.dumps(
                    {
                        "graph_sha256": run.graph_sha256,
                        "miner_revision": run.miner_revision,
                        "pattern": record.pattern,
                        "petta_revision": run.petta_revision,
                        "support": record.support,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
    return output

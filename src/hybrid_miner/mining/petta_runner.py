"""Execute the support-count baseline on a caller-supplied PeTTa fact graph.

This layer has no SemanticDocument, ontology-bundle, or extraction-provenance
dependency. Semantic-document admission is provided by admitted_support.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import resource
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO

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
class DiscoveryConfig:
    """Validated resource budgets and depth settings for pattern discovery."""

    min_support: int = 2
    max_depth: int = 0
    max_candidates: int | None = None
    time_budget_seconds: float | None = None
    max_memory_mb: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_support, bool)
            or not isinstance(self.min_support, int)
            or self.min_support < 1
        ):
            raise ValueError("min_support must be a positive integer")
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or self.max_depth < 0
        ):
            raise ValueError("max_depth must be a non-negative integer")
        if self.max_candidates is not None and (
            isinstance(self.max_candidates, bool)
            or not isinstance(self.max_candidates, int)
            or self.max_candidates < 1
        ):
            raise ValueError("max_candidates must be a positive integer")
        if self.time_budget_seconds is not None and (
            isinstance(self.time_budget_seconds, bool)
            or not isinstance(self.time_budget_seconds, (int, float))
            or not math.isfinite(self.time_budget_seconds)
            or self.time_budget_seconds <= 0.0
        ):
            raise ValueError("time_budget_seconds must be a positive finite number")
        if self.max_memory_mb is not None and (
            isinstance(self.max_memory_mb, bool)
            or not isinstance(self.max_memory_mb, int)
            or self.max_memory_mb < 1
        ):
            raise ValueError("max_memory_mb must be a positive integer")


@dataclass(frozen=True, slots=True)
class DiscoverySummary:
    """Execution summary and explicit stopping/exclusion accounting."""

    max_depth_requested: int
    depth_reached: int
    completed: bool
    stopped_reason: str
    candidates_generated: int = 0
    candidates_evaluated: int = 0
    candidates_accepted: int = 0
    candidates_rejected_support: int = 0
    candidates_skipped_budget: int = 0
    candidates_skipped_duplicate: int = 0
    frontier_not_expanded: int = 0
    elapsed_seconds: float = 0.0
    peak_rss_mb: float | None = None
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(
            asdict(self),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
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
    summary: DiscoverySummary | None = None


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


def _current_rss_mb() -> float | None:
    """Return current process RSS in MiB when available on POSIX/Linux."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (pages * page_size) / (1024.0 * 1024.0)
        except (OSError, ValueError):
            pass
    try:
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ru_maxrss / 1024.0
    except OSError:
        return None


def _has_ground_facts(atoms: Path) -> bool:
    for line in atoms.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith(";"):
            return True
    return False


@dataclass(frozen=True, slots=True)
class _ExpansionResult:
    candidates: tuple[str, ...]
    generated: int
    skipped_duplicate: int
    skipped_budget: int
    frontier_not_expanded: int
    stopped_reason: str | None


def _expand_frontier_budgeted(
    frontier: Sequence[str],
    seeds: Sequence[str],
    *,
    seen_candidates: set[str],
    max_to_generate: int | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    max_memory_mb: int | None = None,
) -> _ExpansionResult:
    ordered_candidates: list[str] = []
    local_seen: set[str] = set()
    skipped_duplicate = 0
    skipped_budget = 0
    parsed_seeds: list[tuple[Expression, tuple[str, ...]]] = []
    for seed in seeds:
        seed_expr = parse_expression(seed)
        seed_vars = _expression_variables(seed_expr)
        if seed_vars:
            parsed_seeds.append((seed_expr, seed_vars))

    checks = 0
    for frontier_index, pattern in enumerate(frontier):
        if cancel_event is not None and cancel_event.is_set():
            return _ExpansionResult(
                tuple(sorted(ordered_candidates)),
                len(ordered_candidates),
                skipped_duplicate,
                skipped_budget,
                len(frontier) - frontier_index,
                "cancelled",
            )
        if deadline is not None and time.monotonic() >= deadline:
            return _ExpansionResult(
                tuple(sorted(ordered_candidates)),
                len(ordered_candidates),
                skipped_duplicate,
                skipped_budget,
                len(frontier) - frontier_index,
                "time_budget_exceeded",
            )
        if max_memory_mb is not None:
            rss = _current_rss_mb()
            if rss is not None and rss > max_memory_mb:
                return _ExpansionResult(
                    tuple(sorted(ordered_candidates)),
                    len(ordered_candidates),
                    skipped_duplicate,
                    skipped_budget,
                    len(frontier) - frontier_index,
                    "memory_budget_exceeded",
                )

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
                checks += 1
                if checks % 256 == 0:
                    if cancel_event is not None and cancel_event.is_set():
                        return _ExpansionResult(
                            tuple(sorted(ordered_candidates)),
                            len(ordered_candidates),
                            skipped_duplicate,
                            skipped_budget,
                            len(frontier) - frontier_index,
                            "cancelled",
                        )
                    if deadline is not None and time.monotonic() >= deadline:
                        return _ExpansionResult(
                            tuple(sorted(ordered_candidates)),
                            len(ordered_candidates),
                            skipped_duplicate,
                            skipped_budget,
                            len(frontier) - frontier_index,
                            "time_budget_exceeded",
                        )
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
                canonical = canonicalize_clauses((*clauses, linked_clause))
                if canonical in seen_candidates or canonical in local_seen:
                    skipped_duplicate += 1
                    continue
                if (
                    max_to_generate is not None
                    and len(ordered_candidates) >= max_to_generate
                ):
                    skipped_budget += 1
                    return _ExpansionResult(
                        tuple(sorted(ordered_candidates)),
                        len(ordered_candidates),
                        skipped_duplicate,
                        skipped_budget,
                        len(frontier) - frontier_index,
                        "candidate_budget_exceeded",
                    )
                local_seen.add(canonical)
                ordered_candidates.append(canonical)
    return _ExpansionResult(
        tuple(sorted(ordered_candidates)),
        len(ordered_candidates),
        skipped_duplicate,
        skipped_budget,
        0,
        None,
    )


def _expand_frontier(
    frontier: Sequence[str], seeds: Sequence[str]
) -> tuple[str, ...]:
    """Expand canonical k-clause frontier patterns by one linked seed clause.

    Follows upstream hyperon-miner's variable-linkage rule: at least one
    variable in the added seed clause must bind to a variable already present
    in the frontier pattern, unlinked seed variables remain fresh and distinct,
    and exact duplicate clauses within a conjunction are excluded.
    """

    return _expand_frontier_budgeted(
        frontier, seeds, seen_candidates=set()
    ).candidates


def _support_eval_source(atoms: Path, candidates: Sequence[str]) -> str:
    lines = [f"!(import! &db {atoms.as_posix()})"]
    for index, pattern in enumerate(candidates):
        lines.append(
            f"!(let $n (size-atom (collapse (match &db {pattern} 1))) "
            f"(CandidateSupport {index} $n))"
        )
    lines.append("")
    return "\n".join(lines)


def _run_petta_script(
    command: list[str],
    *,
    cwd: Path,
    timeout_seconds: int,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, str, str, str | None]:
    """Execute a PeTTa command with cancellation and wall-clock budget checks."""
    start = time.monotonic()
    hard_deadline = start + timeout_seconds
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    with subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        assert process.stdout is not None and process.stderr is not None

        def drain(stream: IO[bytes], target: list[bytes]) -> None:
            while chunk := stream.read(8192):
                target.append(chunk)

        out_thread = threading.Thread(
            target=drain, args=(process.stdout, stdout_chunks), daemon=True
        )
        err_thread = threading.Thread(
            target=drain, args=(process.stderr, stderr_chunks), daemon=True
        )
        out_thread.start()
        err_thread.start()

        aborted_reason: str | None = None
        try:
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    aborted_reason = "cancelled"
                    process.kill()
                    break
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    aborted_reason = "time_budget_exceeded"
                    process.kill()
                    break
                if now >= hard_deadline:
                    process.kill()
                    process.wait()
                    out_thread.join(timeout=2)
                    err_thread.join(timeout=2)
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                time.sleep(0.02)
            process.wait()
        finally:
            out_thread.join(timeout=2)
            err_thread.join(timeout=2)

    stdout = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    return process.returncode or 0, stdout, stderr, aborted_reason


def _evaluate_candidate_supports(
    candidates: Sequence[str],
    *,
    atoms: Path,
    main: Path,
    min_support: int,
    swipl: str,
    timeout_seconds: int,
    max_memory_mb: int | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, int], str | None]:
    if not candidates:
        return {}, None
    stack_limit = (
        f"--stack_limit={max_memory_mb}m" if max_memory_mb else "--stack_limit=8g"
    )
    with tempfile.TemporaryDirectory(prefix="hybrid-miner-eval-") as temporary:
        script = Path(temporary) / "eval.metta"
        script.write_text(_support_eval_source(atoms, candidates), encoding="utf-8")
        returncode, stdout, stderr, aborted_reason = _run_petta_script(
            [
                swipl,
                stack_limit,
                "-q",
                "-s",
                str(main),
                "--",
                str(script),
                "--silent",
            ],
            cwd=Path(temporary),
            timeout_seconds=timeout_seconds,
            deadline=deadline,
            cancel_event=cancel_event,
        )
    if aborted_reason is not None:
        return {}, aborted_reason
    if returncode:
        raise RuntimeError(
            f"PeTTa candidate evaluation exited {returncode}: "
            f"{stderr.strip()}\n{stdout[-2000:]}"
        )
    supported: dict[str, int] = {}
    for line in stdout.splitlines():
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
    return supported, None


def mine_support(
    *,
    atoms_path: str | Path,
    petta_root: str | Path,
    miner_root: str | Path,
    min_support: int = 2,
    max_depth: int = 0,
    max_candidates: int | None = None,
    time_budget_seconds: float | None = None,
    max_memory_mb: int | None = None,
    config: DiscoveryConfig | None = None,
    cancel_event: threading.Event | None = None,
    swipl: str = "swipl",
    timeout_seconds: int = 120,
) -> MiningRun:
    """Mine an already prepared graph without asserting semantic admission.

    Depth semantics follow upstream hyperon-miner cumulatively:
    - ``max_depth=0`` (default): runs the pinned upstream depth-zero baseline
      (one conjunction expansion from 1-clause seeds, producing 2-clause patterns).
    - ``max_depth=d`` (``d >= 1``): retains depth-0..d patterns up to ``d + 2``
      clauses by iteratively expanding canonical frontier patterns with linked
      1-clause seeds and verifying exact PeTTa support ``>= min_support``.

    Budget parameters (``max_candidates``, ``time_budget_seconds``,
    ``max_memory_mb``, ``cancel_event``) bound discovery and record explicit
    stopping/exclusion metadata on ``MiningRun.summary``.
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
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
    ):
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
    petta_rev = _revision(petta)
    miner_rev = _revision(miner)

    start_time = time.monotonic()
    deadline = (
        start_time + cfg.time_budget_seconds
        if cfg.time_budget_seconds is not None
        else None
    )

    if not _has_ground_facts(atoms):
        summary = DiscoverySummary(
            max_depth_requested=cfg.max_depth,
            depth_reached=0,
            completed=True,
            stopped_reason="empty_input",
            elapsed_seconds=round(time.monotonic() - start_time, 6),
            peak_rss_mb=_current_rss_mb(),
            notes=("fact graph contains no ground facts",),
        )
        return MiningRun(
            (),
            graph_sha256,
            petta_rev,
            miner_rev,
            max_depth=cfg.max_depth,
            summary=summary,
        )

    def build_run(
        support_by_pattern: dict[str, int],
        *,
        depth_reached: int,
        completed: bool,
        stopped_reason: str,
        generated: int,
        evaluated: int,
        accepted: int,
        rejected_support: int,
        skipped_budget: int,
        skipped_duplicate: int,
        frontier_not_expanded: int,
        notes: list[str],
    ) -> MiningRun:
        records = tuple(
            SupportCount(pattern, support_by_pattern[pattern])
            for pattern in sorted(support_by_pattern)
        )
        summary = DiscoverySummary(
            max_depth_requested=cfg.max_depth,
            depth_reached=depth_reached,
            completed=completed,
            stopped_reason=stopped_reason,
            candidates_generated=generated,
            candidates_evaluated=evaluated,
            candidates_accepted=accepted,
            candidates_rejected_support=rejected_support,
            candidates_skipped_budget=skipped_budget,
            candidates_skipped_duplicate=skipped_duplicate,
            frontier_not_expanded=frontier_not_expanded,
            elapsed_seconds=round(time.monotonic() - start_time, 6),
            peak_rss_mb=_current_rss_mb(),
            notes=tuple(notes),
        )
        return MiningRun(
            records,
            graph_sha256,
            petta_rev,
            miner_rev,
            max_depth=cfg.max_depth,
            summary=summary,
        )

    notes: list[str] = []
    if cancel_event is not None and cancel_event.is_set():
        notes.append("discovery cancelled before depth-0 mining started")
        return build_run(
            {},
            depth_reached=0,
            completed=False,
            stopped_reason="cancelled",
            generated=0,
            evaluated=0,
            accepted=0,
            rejected_support=0,
            skipped_budget=0,
            skipped_duplicate=0,
            frontier_not_expanded=0,
            notes=notes,
        )
    if cfg.max_memory_mb is not None:
        rss = _current_rss_mb()
        if rss is not None and rss > cfg.max_memory_mb:
            notes.append(
                f"process RSS {rss:.1f} MiB exceeded max_memory_mb={cfg.max_memory_mb}"
            )
            return build_run(
                {},
                depth_reached=0,
                completed=False,
                stopped_reason="memory_budget_exceeded",
                generated=0,
                evaluated=0,
                accepted=0,
                rejected_support=0,
                skipped_budget=0,
                skipped_duplicate=0,
                frontier_not_expanded=0,
                notes=notes,
            )

    stack_limit = (
        f"--stack_limit={cfg.max_memory_mb}m"
        if cfg.max_memory_mb
        else "--stack_limit=8g"
    )
    with tempfile.TemporaryDirectory(prefix="hybrid-miner-") as temporary:
        script = Path(temporary) / "run.metta"
        script.write_text(
            _runner_source(
                miner,
                atoms,
                cfg.min_support,
                include_seeds=cfg.max_depth > 0,
            ),
            encoding="utf-8",
        )
        returncode, stdout, stderr, aborted_reason = _run_petta_script(
            [
                swipl,
                stack_limit,
                "-q",
                "-s",
                str(main),
                "--",
                str(script),
                "--silent",
            ],
            cwd=Path(temporary),
            timeout_seconds=timeout_seconds,
            deadline=deadline,
            cancel_event=cancel_event,
        )
    if aborted_reason is not None:
        notes.append(f"depth-0 PeTTa mining stopped early: {aborted_reason}")
        return build_run(
            {},
            depth_reached=0,
            completed=False,
            stopped_reason=aborted_reason,
            generated=0,
            evaluated=0,
            accepted=0,
            rejected_support=0,
            skipped_budget=0,
            skipped_duplicate=0,
            frontier_not_expanded=0,
            notes=notes,
        )
    if returncode:
        raise RuntimeError(
            f"PeTTa miner exited {returncode}: {stderr.strip()}\n{stdout[-2000:]}"
        )

    support_by_pattern: dict[str, int] = {}
    seeds: set[str] = set()
    for line in stdout.splitlines():
        stripped = line.strip()
        seed_match = _SEED.fullmatch(stripped)
        if seed_match is not None:
            if int(seed_match.group("support")) >= cfg.min_support:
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

    total_depth0 = len(support_by_pattern)
    candidates_generated = total_depth0
    candidates_evaluated = total_depth0
    candidates_skipped_budget = 0
    if cfg.max_candidates is not None and total_depth0 > cfg.max_candidates:
        kept_keys = sorted(support_by_pattern)[: cfg.max_candidates]
        support_by_pattern = {key: support_by_pattern[key] for key in kept_keys}
        candidates_skipped_budget = total_depth0 - cfg.max_candidates
        notes.append(
            f"depth-0 accepted patterns truncated from {total_depth0} to "
            f"max_candidates={cfg.max_candidates}"
        )
        return build_run(
            support_by_pattern,
            depth_reached=0,
            completed=False,
            stopped_reason="candidate_budget_exceeded",
            generated=candidates_generated,
            evaluated=candidates_evaluated,
            accepted=len(support_by_pattern),
            rejected_support=0,
            skipped_budget=candidates_skipped_budget,
            skipped_duplicate=0,
            frontier_not_expanded=len(support_by_pattern) if cfg.max_depth > 0 else 0,
            notes=notes,
        )

    candidates_accepted = len(support_by_pattern)
    candidates_rejected_support = 0
    candidates_skipped_duplicate = 0
    depth_reached = 0
    stopped_reason = "completed"
    completed = True
    frontier_not_expanded = 0

    if cfg.max_depth > 0:
        if not support_by_pattern or not seeds:
            stopped_reason = "frontier_exhausted"
            notes.append("depth-0 produced no expandable frontier or seeds")
        else:
            sorted_seeds = tuple(sorted(seeds))
            frontier: tuple[str, ...] = tuple(sorted(support_by_pattern))
            seen_candidates: set[str] = set(support_by_pattern)
            for depth in range(1, cfg.max_depth + 1):
                if not frontier:
                    stopped_reason = "frontier_exhausted"
                    notes.append(f"frontier exhausted before depth {depth}")
                    break
                remaining_budget = (
                    cfg.max_candidates - candidates_generated
                    if cfg.max_candidates is not None
                    else None
                )
                if remaining_budget is not None and remaining_budget <= 0:
                    completed = False
                    stopped_reason = "candidate_budget_exceeded"
                    frontier_not_expanded = len(frontier)
                    notes.append(
                        f"candidate budget ({cfg.max_candidates}) reached "
                        f"before depth {depth}"
                    )
                    break

                expansion = _expand_frontier_budgeted(
                    frontier,
                    sorted_seeds,
                    seen_candidates=seen_candidates,
                    max_to_generate=remaining_budget,
                    deadline=deadline,
                    cancel_event=cancel_event,
                    max_memory_mb=cfg.max_memory_mb,
                )
                candidates_generated += expansion.generated
                candidates_skipped_duplicate += expansion.skipped_duplicate
                candidates_skipped_budget += expansion.skipped_budget
                seen_candidates.update(expansion.candidates)

                if expansion.stopped_reason in {
                    "cancelled",
                    "time_budget_exceeded",
                    "memory_budget_exceeded",
                }:
                    completed = False
                    stopped_reason = expansion.stopped_reason
                    frontier_not_expanded = expansion.frontier_not_expanded
                    notes.append(
                        f"expansion stopped at depth {depth}: "
                        f"{expansion.stopped_reason}"
                    )
                    break

                if not expansion.candidates:
                    if expansion.stopped_reason is not None:
                        completed = False
                        stopped_reason = expansion.stopped_reason
                        frontier_not_expanded = expansion.frontier_not_expanded
                        notes.append(
                            f"expansion stopped at depth {depth}: "
                            f"{expansion.stopped_reason}"
                        )
                    else:
                        stopped_reason = "frontier_exhausted"
                        notes.append(f"no new unique candidates at depth {depth}")
                    break

                next_supported, eval_abort = _evaluate_candidate_supports(
                    expansion.candidates,
                    atoms=atoms,
                    main=main,
                    min_support=cfg.min_support,
                    swipl=swipl,
                    timeout_seconds=timeout_seconds,
                    max_memory_mb=cfg.max_memory_mb,
                    deadline=deadline,
                    cancel_event=cancel_event,
                )
                if eval_abort is not None:
                    completed = False
                    stopped_reason = eval_abort
                    frontier_not_expanded = len(frontier)
                    notes.append(
                        f"PeTTa evaluation aborted at depth {depth}: {eval_abort}"
                    )
                    break

                depth_reached = depth
                candidates_evaluated += len(expansion.candidates)
                candidates_accepted += len(next_supported)
                candidates_rejected_support += len(expansion.candidates) - len(
                    next_supported
                )
                for pattern, support in next_supported.items():
                    previous = support_by_pattern.setdefault(pattern, support)
                    if previous != support:
                        raise ValueError(f"conflicting support counts for {pattern}")
                frontier = tuple(sorted(next_supported))

                if expansion.stopped_reason == "candidate_budget_exceeded":
                    completed = False
                    stopped_reason = "candidate_budget_exceeded"
                    frontier_not_expanded = expansion.frontier_not_expanded
                    notes.append(
                        f"candidate budget ({cfg.max_candidates}) reached "
                        f"during depth {depth}"
                    )
                    break

    return build_run(
        support_by_pattern,
        depth_reached=depth_reached,
        completed=completed,
        stopped_reason=stopped_reason,
        generated=candidates_generated,
        evaluated=candidates_evaluated,
        accepted=candidates_accepted,
        rejected_support=candidates_rejected_support,
        skipped_budget=candidates_skipped_budget,
        skipped_duplicate=candidates_skipped_duplicate,
        frontier_not_expanded=frontier_not_expanded,
        notes=notes,
    )


def write_discovery_summary(run: MiningRun, output_path: str | Path) -> Path:
    """Persist discovery execution summary JSON without overwriting prior runs."""

    if run.summary is None:
        raise ValueError("mining run has no discovery summary")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as writer:
        writer.write(run.summary.to_json() + "\n")
    return output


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

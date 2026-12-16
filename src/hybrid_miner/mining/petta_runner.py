"""Execute the support-count baseline on a caller-supplied PeTTa fact graph.

This layer has no SemanticDocument, ontology-bundle, or extraction-provenance
dependency. Semantic-document admission is provided by admitted_support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Literal

from hybrid_miner.mining.canonicalize_patterns import (
    Expression,
    canonicalize_pattern,
    parse_expression,
)
from hybrid_miner.mining.pattern_growth import (
    SUPPORTED_STRATEGIES,
    SUPPORTED_UNKNOWN_TYPE_POLICIES,
    BundleSpec,
    CandidateOrigin,
    GrowthSchema,
    PredicateSpec,
    RareExplorationConfig,
    StructuredPatternProposal,
    config_digest_payload,
    derive_auto_bundles,
    evaluate_rare_policy,
    expand_bundles,
    expand_motif_gluing,
    expand_seed_extension,
    split_conjunction_clauses,
    validate_direct_proposals,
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
    """Validated growth constraints, strategies, rare policy, and resource budgets."""

    min_support: int = 2
    max_depth: int = 0
    max_candidates: int | None = None
    time_budget_seconds: float | None = None
    max_memory_mb: int | None = None
    max_pattern_size: int | None = None
    strategies: tuple[str, ...] = ("seed_extension",)
    allowed_predicates: tuple[str, ...] | None = None
    predicate_specs: tuple[PredicateSpec, ...] = ()
    allow_variable_reuse: bool = True
    require_shared_variable: bool = True
    allow_duplicate_clauses: bool = False
    allow_self_joins: bool = True
    allow_parallel_self_joins: bool = True
    unknown_type_policy: Literal["allow", "reject"] = "allow"
    bundles: tuple[BundleSpec, ...] = ()
    proposals: tuple[StructuredPatternProposal, ...] = ()
    rare_exploration: RareExplorationConfig | None = None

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
        if self.max_pattern_size is not None and (
            isinstance(self.max_pattern_size, bool)
            or not isinstance(self.max_pattern_size, int)
            or self.max_pattern_size < 1
        ):
            raise ValueError("max_pattern_size must be a positive integer")
        if not self.strategies:
            raise ValueError("strategies must contain at least one strategy")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies cannot contain duplicates")
        invalid_strategies = [
            item for item in self.strategies if item not in SUPPORTED_STRATEGIES
        ]
        if invalid_strategies:
            raise ValueError(
                f"unsupported growth strategies: {', '.join(invalid_strategies)}"
            )
        if self.allowed_predicates is not None:
            if not self.allowed_predicates or any(
                not item.strip() for item in self.allowed_predicates
            ):
                raise ValueError(
                    "allowed_predicates cannot be empty or contain blank names"
                )
        if self.unknown_type_policy not in SUPPORTED_UNKNOWN_TYPE_POLICIES:
            raise ValueError(
                f"unknown_type_policy must be one of {SUPPORTED_UNKNOWN_TYPE_POLICIES}"
            )
        if self.rare_exploration is not None and self.rare_exploration.enabled:
            if self.rare_exploration.min_rare_support > self.min_support:
                raise ValueError(
                    "rare_exploration.min_rare_support cannot exceed min_support"
                )

    def build_schema(self) -> GrowthSchema:
        """Compile structural and type constraints for candidate filtering."""

        return GrowthSchema(
            predicate_specs=self.predicate_specs,
            allowed_predicates=self.allowed_predicates,
            unknown_type_policy=self.unknown_type_policy,
            allow_variable_reuse=self.allow_variable_reuse,
            require_shared_variable=self.require_shared_variable,
            allow_duplicate_clauses=self.allow_duplicate_clauses,
            allow_self_joins=self.allow_self_joins,
            allow_parallel_self_joins=self.allow_parallel_self_joins,
            max_pattern_size=self.max_pattern_size,
        )

    def to_summary_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable representation of key settings."""

        return {
            "min_support": self.min_support,
            "max_depth": self.max_depth,
            "max_candidates": self.max_candidates,
            "time_budget_seconds": self.time_budget_seconds,
            "max_memory_mb": self.max_memory_mb,
            "max_pattern_size": self.max_pattern_size,
            "strategies": list(self.strategies),
            "allowed_predicates": (
                list(self.allowed_predicates)
                if self.allowed_predicates is not None
                else None
            ),
            "predicate_spec_count": len(self.predicate_specs),
            "allow_variable_reuse": self.allow_variable_reuse,
            "require_shared_variable": self.require_shared_variable,
            "allow_duplicate_clauses": self.allow_duplicate_clauses,
            "allow_self_joins": self.allow_self_joins,
            "allow_parallel_self_joins": self.allow_parallel_self_joins,
            "unknown_type_policy": self.unknown_type_policy,
            "bundle_count": len(self.bundles),
            "proposal_count": len(self.proposals),
            "rare_exploration": (
                asdict(self.rare_exploration)
                if self.rare_exploration is not None
                else None
            ),
        }

    def config_digest(self) -> str:
        return config_digest_payload(self.to_summary_dict())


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
    candidates_rejected_constraints: int = 0
    constraint_rejection_reasons: dict[str, int] = field(default_factory=dict)
    rare_candidates_evaluated: int = 0
    rare_candidates_accepted: int = 0
    rare_candidates_rejected: int = 0
    rare_rejection_reasons: dict[str, int] = field(default_factory=dict)
    rejected_proposals: tuple[dict[str, str], ...] = ()
    strategies_used: tuple[str, ...] = ()
    config_digest: str = ""
    memory_guarantee: str = "best_effort_process_tree_rss_and_swipl_stack_limit"
    child_processes_terminated: int = 0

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
    discovery_depth: int = 0
    generator_strategy: str = "seed_extension"
    generator_history: tuple[str, ...] = ()
    discovery_mode: str = "frequent"
    exploration_reason: str | None = None
    effective_min_support: int | None = None


@dataclass(frozen=True, slots=True)
class MiningRun:
    """Raw support counts with runtime revisions and graph digest."""

    records: tuple[SupportCount, ...]
    graph_sha256: str
    petta_revision: str
    miner_revision: str
    max_depth: int = 0
    summary: DiscoverySummary | None = None
    config: DiscoveryConfig | None = None
    config_digest: str | None = None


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


def _process_rss_mb(pid: int) -> float | None:
    """Return resident memory in MiB for one Linux PID via /proc/<pid>/statm."""

    statm = Path(f"/proc/{pid}/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (pages * page_size) / (1024.0 * 1024.0)
        except (OSError, ValueError):
            pass
    return None


def _descendant_pids(root_pid: int) -> list[int]:
    """Collect descendant PIDs from /proc/<pid>/task/*/children recursively."""

    descendants: list[int] = []
    visited: set[int] = {root_pid}
    stack = [root_pid]
    while stack:
        current = stack.pop()
        task_dir = Path(f"/proc/{current}/task")
        if not task_dir.is_dir():
            continue
        try:
            threads = list(task_dir.iterdir())
        except OSError:
            continue
        for tid_dir in threads:
            children_file = tid_dir / "children"
            try:
                raw = children_file.read_text(encoding="utf-8")
            except OSError:
                continue
            for token in raw.split():
                try:
                    child_pid = int(token)
                except ValueError:
                    continue
                if child_pid not in visited:
                    visited.add(child_pid)
                    descendants.append(child_pid)
                    stack.append(child_pid)
    return descendants


def _current_rss_mb() -> float | None:
    """Return current process RSS in MiB when available on POSIX/Linux."""

    rss = _process_rss_mb(os.getpid())
    if rss is not None:
        return rss
    try:
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ru_maxrss / 1024.0
    except OSError:
        return None


def _process_tree_rss_mb(child_pid: int | None = None) -> float | None:
    """Return best-effort combined RSS in MiB for self and monitored child tree."""

    self_rss = _current_rss_mb()
    if self_rss is None:
        return None
    pids: set[int] = set(_descendant_pids(os.getpid()))
    if child_pid is not None:
        pids.add(child_pid)
        pids.update(_descendant_pids(child_pid))
    total = self_rss
    for pid in pids:
        if pid == os.getpid():
            continue
        child_rss = _process_rss_mb(pid)
        if child_rss is not None:
            total += child_rss
    return total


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
    """Backward-compatible wrapper around Strategy A seed extension."""

    origins = [
        CandidateOrigin(
            pattern=pattern,
            discovery_depth=0,
            generator_strategy="seed_extension",
            generator_history=("hyperon-miner:depth-zero",),
        )
        for pattern in frontier
    ]
    result = expand_seed_extension(
        origins,
        seeds,
        depth=1,
        schema=GrowthSchema(),
        seen_candidates=seen_candidates,
        max_to_generate=max_to_generate,
        deadline=deadline,
        cancel_event=cancel_event,
        max_memory_mb=max_memory_mb,
        rss_fn=_current_rss_mb,
    )
    return _ExpansionResult(
        candidates=tuple(item.pattern for item in result.candidates),
        generated=result.generated,
        skipped_duplicate=result.skipped_duplicate,
        skipped_budget=result.skipped_budget,
        frontier_not_expanded=result.frontier_not_expanded,
        stopped_reason=result.stopped_reason,
    )


def _expand_frontier(frontier: Sequence[str], seeds: Sequence[str]) -> tuple[str, ...]:
    """Expand canonical k-clause frontier patterns by one linked seed clause."""

    return _expand_frontier_budgeted(frontier, seeds, seen_candidates=set()).candidates


def _support_eval_source(atoms: Path, candidates: Sequence[str]) -> str:
    lines = [f"!(import! &db {atoms.as_posix()})"]
    for index, pattern in enumerate(candidates):
        lines.append(
            f"!(let $n (size-atom (collapse (match &db {pattern} 1))) "
            f"(CandidateSupport {index} $n))"
        )
    lines.append("")
    return "\n".join(lines)


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> int:
    """Terminate a spawned subprocess and its process group cleanly."""

    if process.poll() is not None:
        return 0
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return 1
        except ProcessLookupError:
            return 0
        except PermissionError:
            pass
    try:
        process.kill()
        return 1
    except ProcessLookupError:
        return 0


def _run_petta_script(
    command: list[str],
    *,
    cwd: Path,
    timeout_seconds: int,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    max_memory_mb: int | None = None,
    peak_rss_holder: list[float] | None = None,
    terminated_counter: list[int] | None = None,
) -> tuple[int, str, str, str | None]:
    """Execute a PeTTa command with cancellation, time, and process-tree RSS checks."""
    start = time.monotonic()
    hard_deadline = start + timeout_seconds
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    with subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name == "posix"),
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
                    killed = _terminate_process_tree(process)
                    if terminated_counter is not None:
                        terminated_counter[0] += killed
                    break
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    aborted_reason = "time_budget_exceeded"
                    killed = _terminate_process_tree(process)
                    if terminated_counter is not None:
                        terminated_counter[0] += killed
                    break
                if now >= hard_deadline:
                    killed = _terminate_process_tree(process)
                    if terminated_counter is not None:
                        terminated_counter[0] += killed
                    process.wait()
                    out_thread.join(timeout=2)
                    err_thread.join(timeout=2)
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                tree_rss = _process_tree_rss_mb(process.pid)
                if tree_rss is not None and peak_rss_holder is not None:
                    if not peak_rss_holder:
                        peak_rss_holder.append(tree_rss)
                    elif tree_rss > peak_rss_holder[0]:
                        peak_rss_holder[0] = tree_rss
                if (
                    max_memory_mb is not None
                    and tree_rss is not None
                    and tree_rss > max_memory_mb
                ):
                    aborted_reason = "memory_budget_exceeded"
                    killed = _terminate_process_tree(process)
                    if terminated_counter is not None:
                        terminated_counter[0] += killed
                    break
                time.sleep(0.02)
            process.wait()
        except BaseException:
            killed = _terminate_process_tree(process)
            if terminated_counter is not None:
                terminated_counter[0] += killed
            process.wait()
            raise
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
    peak_rss_holder: list[float] | None = None,
    terminated_counter: list[int] | None = None,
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
            max_memory_mb=max_memory_mb,
            peak_rss_holder=peak_rss_holder,
            terminated_counter=terminated_counter,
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


def _expression_clauses(pattern: str) -> tuple[Expression, ...]:
    return split_conjunction_clauses(parse_expression(pattern))


def _record_counts(target: dict[str, int], extra: dict[str, int]) -> None:
    for key, value in extra.items():
        target[key] = target.get(key, 0) + value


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
    """Mine a PeTTa graph with growth strategies, constraints, and budgets."""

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
    cfg_digest = cfg.config_digest()
    schema = cfg.build_schema()

    start_time = time.monotonic()
    deadline = (
        start_time + cfg.time_budget_seconds
        if cfg.time_budget_seconds is not None
        else None
    )
    rare_cfg = cfg.rare_exploration
    rare_enabled = rare_cfg is not None and rare_cfg.enabled
    rare_deadline = (
        start_time + rare_cfg.rare_time_budget_seconds
        if rare_enabled
        and rare_cfg is not None
        and rare_cfg.rare_time_budget_seconds is not None
        else None
    )

    peak_rss_holder: list[float] = []
    initial_rss = _current_rss_mb()
    if initial_rss is not None:
        peak_rss_holder.append(initial_rss)
    terminated_counter = [0]

    def sample_rss() -> float | None:
        rss = _current_rss_mb()
        if rss is not None:
            if not peak_rss_holder:
                peak_rss_holder.append(rss)
            elif rss > peak_rss_holder[0]:
                peak_rss_holder[0] = rss
        return rss

    if not _has_ground_facts(atoms):
        summary = DiscoverySummary(
            max_depth_requested=cfg.max_depth,
            depth_reached=0,
            completed=True,
            stopped_reason="empty_input",
            elapsed_seconds=round(time.monotonic() - start_time, 6),
            peak_rss_mb=peak_rss_holder[0] if peak_rss_holder else None,
            notes=("fact graph contains no ground facts",),
            strategies_used=cfg.strategies,
            config_digest=cfg_digest,
        )
        return MiningRun(
            (),
            graph_sha256,
            petta_rev,
            miner_rev,
            max_depth=cfg.max_depth,
            summary=summary,
            config=cfg,
            config_digest=cfg_digest,
        )

    def build_run(
        accepted_items: dict[str, tuple[int, CandidateOrigin]],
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
        rejected_constraints: int,
        constraint_rejection_reasons: dict[str, int],
        rare_evaluated: int,
        rare_accepted: int,
        rare_rejected: int,
        rare_rejection_reasons: dict[str, int],
        rejected_proposals: list[dict[str, str]],
        strategies_used: list[str],
        notes: list[str],
    ) -> MiningRun:
        records = tuple(
            SupportCount(
                pattern=pattern,
                support=support,
                discovery_depth=origin.discovery_depth,
                generator_strategy=origin.generator_strategy,
                generator_history=origin.generator_history,
                discovery_mode=origin.discovery_mode,
                exploration_reason=origin.exploration_reason,
                effective_min_support=(
                    rare_cfg.min_rare_support
                    if origin.discovery_mode == "rare" and rare_cfg is not None
                    else (1 if origin.discovery_mode == "rare" else cfg.min_support)
                ),
            )
            for pattern in sorted(accepted_items)
            for support, origin in (accepted_items[pattern],)
        )
        sample_rss()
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
            peak_rss_mb=peak_rss_holder[0] if peak_rss_holder else None,
            notes=tuple(notes),
            candidates_rejected_constraints=rejected_constraints,
            constraint_rejection_reasons=dict(
                sorted(constraint_rejection_reasons.items())
            ),
            rare_candidates_evaluated=rare_evaluated,
            rare_candidates_accepted=rare_accepted,
            rare_candidates_rejected=rare_rejected,
            rare_rejection_reasons=dict(sorted(rare_rejection_reasons.items())),
            rejected_proposals=tuple(rejected_proposals),
            strategies_used=tuple(dict.fromkeys(strategies_used)),
            config_digest=cfg_digest,
            child_processes_terminated=terminated_counter[0],
        )
        return MiningRun(
            records,
            graph_sha256,
            petta_rev,
            miner_rev,
            max_depth=cfg.max_depth,
            summary=summary,
            config=cfg,
            config_digest=cfg_digest,
        )

    notes: list[str] = []
    constraint_rejection_reasons: dict[str, int] = {}
    rare_rejection_reasons: dict[str, int] = {}
    rejected_proposals: list[dict[str, str]] = []
    strategies_used: list[str] = []
    candidates_rejected_constraints = 0
    rare_evaluated = 0
    rare_accepted = 0
    rare_rejected = 0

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
            rejected_constraints=0,
            constraint_rejection_reasons={},
            rare_evaluated=0,
            rare_accepted=0,
            rare_rejected=0,
            rare_rejection_reasons={},
            rejected_proposals=[],
            strategies_used=[],
            notes=notes,
        )
    if cfg.max_memory_mb is not None:
        rss = sample_rss()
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
                rejected_constraints=0,
                constraint_rejection_reasons={},
                rare_evaluated=0,
                rare_accepted=0,
                rare_rejected=0,
                rare_rejection_reasons={},
                rejected_proposals=[],
                strategies_used=[],
                notes=notes,
            )

    accepted_items: dict[str, tuple[int, CandidateOrigin]] = {}
    seen_candidates: set[str] = set()
    seen_frequent_signatures: set[tuple[str, ...]] = set()
    frequent_seeds: set[str] = set()
    rare_seeds: set[str] = set()
    frequent_frontier: list[CandidateOrigin] = []
    rare_frontier: list[CandidateOrigin] = []
    discovered_motifs: list[str] = []

    candidates_generated = 0
    candidates_evaluated = 0
    candidates_accepted = 0
    candidates_rejected_support = 0
    candidates_skipped_budget = 0
    candidates_skipped_duplicate = 0
    depth_reached = 0
    completed = True
    stopped_reason = "completed"
    frontier_not_expanded = 0

    needs_baseline_miner = any(
        strategy in ("seed_extension", "motif_gluing", "bundle_expansion")
        for strategy in cfg.strategies
    )
    need_seeds = (
        cfg.max_depth > 0
        or rare_enabled
        or "motif_gluing" in cfg.strategies
        or "bundle_expansion" in cfg.strategies
    )
    effective_depth0_floor = (
        rare_cfg.min_rare_support
        if rare_enabled and rare_cfg is not None
        else cfg.min_support
    )

    if needs_baseline_miner:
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
                    effective_depth0_floor,
                    include_seeds=need_seeds,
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
                max_memory_mb=cfg.max_memory_mb,
                peak_rss_holder=peak_rss_holder,
                terminated_counter=terminated_counter,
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
                rejected_constraints=0,
                constraint_rejection_reasons={},
                rare_evaluated=0,
                rare_accepted=0,
                rare_rejected=0,
                rare_rejection_reasons={},
                rejected_proposals=[],
                strategies_used=strategies_used,
                notes=notes,
            )
        if returncode:
            raise RuntimeError(
                f"PeTTa miner exited {returncode}: {stderr.strip()}\n{stdout[-2000:]}"
            )

        strategies_used.append("seed_extension")
        raw_depth0: dict[str, int] = {}
        for line in stdout.splitlines():
            stripped = line.strip()
            seed_match = _SEED.fullmatch(stripped)
            if seed_match is not None:
                seed_support = int(seed_match.group("support"))
                seed_pattern = canonicalize_pattern(seed_match.group("pattern"))
                seed_clauses = _expression_clauses(seed_pattern)
                seed_check = schema.validate_clauses(seed_clauses)
                if not seed_check.valid:
                    candidates_rejected_constraints += 1
                    reason = seed_check.reason or "constraint_rejected"
                    constraint_rejection_reasons[reason] = (
                        constraint_rejection_reasons.get(reason, 0) + 1
                    )
                    continue
                if seed_support >= cfg.min_support:
                    frequent_seeds.add(seed_pattern)
                elif (
                    rare_enabled
                    and rare_cfg is not None
                    and seed_support >= rare_cfg.min_rare_support
                ):
                    rare_seeds.add(seed_pattern)
                continue
            match = _SUPPORT.fullmatch(stripped)
            if match is None:
                continue
            pattern = canonicalize_pattern(match.group("pattern"))
            support = int(match.group("support"))
            previous = raw_depth0.setdefault(pattern, support)
            if previous != support:
                raise ValueError(f"conflicting support counts for {pattern}")

        # Validate depth-0 patterns against growth schema before accepting.
        valid_frequent_depth0: list[tuple[str, int]] = []
        valid_rare_depth0: list[tuple[str, int]] = []
        for pattern in sorted(raw_depth0):
            support = raw_depth0[pattern]
            clauses = _expression_clauses(pattern)
            validation = schema.validate_clauses(clauses)
            if not validation.valid:
                candidates_rejected_constraints += 1
                reason = validation.reason or "constraint_rejected"
                constraint_rejection_reasons[reason] = (
                    constraint_rejection_reasons.get(reason, 0) + 1
                )
                continue
            if support >= cfg.min_support:
                valid_frequent_depth0.append((pattern, support))
            elif (
                rare_enabled
                and rare_cfg is not None
                and support >= rare_cfg.min_rare_support
            ):
                valid_rare_depth0.append((pattern, support))

        total_freq_d0 = len(valid_frequent_depth0)
        candidates_generated += total_freq_d0
        candidates_evaluated += total_freq_d0
        if cfg.max_candidates is not None and total_freq_d0 > cfg.max_candidates:
            kept = valid_frequent_depth0[: cfg.max_candidates]
            for pattern, support in kept:
                origin = CandidateOrigin(
                    pattern=pattern,
                    discovery_depth=0,
                    generator_strategy="seed_extension",
                    generator_history=("hyperon-miner:depth-zero",),
                )
                accepted_items[pattern] = (support, origin)
                seen_candidates.add(pattern)
            candidates_skipped_budget += total_freq_d0 - cfg.max_candidates
            notes.append(
                f"depth-0 accepted patterns truncated from {total_freq_d0} to "
                f"max_candidates={cfg.max_candidates}"
            )
            return build_run(
                accepted_items,
                depth_reached=0,
                completed=False,
                stopped_reason="candidate_budget_exceeded",
                generated=candidates_generated,
                evaluated=candidates_evaluated,
                accepted=len(accepted_items),
                rejected_support=candidates_rejected_support,
                skipped_budget=candidates_skipped_budget,
                skipped_duplicate=candidates_skipped_duplicate,
                frontier_not_expanded=len(kept) if cfg.max_depth > 0 else 0,
                rejected_constraints=candidates_rejected_constraints,
                constraint_rejection_reasons=constraint_rejection_reasons,
                rare_evaluated=rare_evaluated,
                rare_accepted=rare_accepted,
                rare_rejected=rare_rejected,
                rare_rejection_reasons=rare_rejection_reasons,
                rejected_proposals=rejected_proposals,
                strategies_used=strategies_used,
                notes=notes,
            )

        for pattern, support in valid_frequent_depth0:
            origin = CandidateOrigin(
                pattern=pattern,
                discovery_depth=0,
                generator_strategy="seed_extension",
                generator_history=("hyperon-miner:depth-zero",),
            )
            accepted_items[pattern] = (support, origin)
            seen_candidates.add(pattern)
            frequent_frontier.append(origin)
            discovered_motifs.append(pattern)
            clauses = _expression_clauses(pattern)
            heads = tuple(
                sorted(
                    clause[0]
                    for clause in clauses
                    if isinstance(clause, tuple)
                    and clause
                    and isinstance(clause[0], str)
                )
            )
            seen_frequent_signatures.add(heads)
        candidates_accepted += len(valid_frequent_depth0)

        # Evaluate depth-0 rare patterns under explicit rare policy & budgets.
        if rare_enabled and rare_cfg is not None:
            for pattern, support in valid_rare_depth0:
                if rare_deadline is not None and time.monotonic() >= rare_deadline:
                    notes.append("rare exploration time budget reached at depth 0")
                    break
                if (
                    rare_cfg.max_rare_candidates is not None
                    and rare_evaluated >= rare_cfg.max_rare_candidates
                ):
                    notes.append("rare exploration candidate budget reached at depth 0")
                    break
                if (
                    cfg.max_candidates is not None
                    and candidates_generated >= cfg.max_candidates
                ):
                    break
                candidates_generated += 1
                candidates_evaluated += 1
                rare_evaluated += 1
                seen_candidates.add(pattern)
                clauses = _expression_clauses(pattern)
                admitted, exp_reason, rej_reason = evaluate_rare_policy(
                    clauses,
                    support=support,
                    min_support=cfg.min_support,
                    rare_config=rare_cfg,
                    seen_predicate_signatures=seen_frequent_signatures,
                )
                origin = CandidateOrigin(
                    pattern=pattern,
                    discovery_depth=0,
                    generator_strategy="seed_extension",
                    generator_history=("hyperon-miner:depth-zero",),
                    discovery_mode="rare",
                    exploration_reason=exp_reason,
                )
                if admitted:
                    accepted_items[pattern] = (support, origin)
                    candidates_accepted += 1
                    rare_accepted += 1
                    rare_frontier.append(origin)
                else:
                    candidates_rejected_support += 1
                    rare_rejected += 1
                    key = rej_reason or "rare_policy_unmet"
                    rare_rejection_reasons[key] = rare_rejection_reasons.get(key, 0) + 1
                    if cfg.max_depth > 0:
                        rare_frontier.append(
                            CandidateOrigin(
                                pattern=pattern,
                                discovery_depth=0,
                                generator_strategy="seed_extension",
                                generator_history=("hyperon-miner:depth-zero",),
                                discovery_mode="rare",
                                exploration_reason=None,
                            )
                        )

    # Strategy D: direct structured proposals (independent or with depth 0).
    if "direct_proposal" in cfg.strategies and cfg.proposals:
        strategies_used.append("direct_proposal")
        remaining_budget = (
            cfg.max_candidates - candidates_generated
            if cfg.max_candidates is not None
            else None
        )
        prop_report = validate_direct_proposals(
            cfg.proposals,
            schema=schema,
            seen_candidates=seen_candidates,
            max_to_generate=remaining_budget,
            deadline=deadline,
            cancel_event=cancel_event,
            max_memory_mb=cfg.max_memory_mb,
            rss_fn=sample_rss,
        )
        rejected_proposals.extend(prop_report.rejected)
        for rejected_item in prop_report.rejected:
            reason = rejected_item.get("reason", "proposal_rejected")
            if reason not in ("canonical_duplicate", "candidate_budget_exceeded"):
                candidates_rejected_constraints += 1
                constraint_rejection_reasons[reason] = (
                    constraint_rejection_reasons.get(reason, 0) + 1
                )
        candidates_skipped_duplicate += prop_report.skipped_duplicate
        candidates_skipped_budget += prop_report.skipped_budget

        if prop_report.stopped_reason in {
            "cancelled",
            "time_budget_exceeded",
            "memory_budget_exceeded",
        }:
            return build_run(
                accepted_items,
                depth_reached=depth_reached,
                completed=False,
                stopped_reason=prop_report.stopped_reason,
                generated=candidates_generated,
                evaluated=candidates_evaluated,
                accepted=candidates_accepted,
                rejected_support=candidates_rejected_support,
                skipped_budget=candidates_skipped_budget,
                skipped_duplicate=candidates_skipped_duplicate,
                frontier_not_expanded=len(frequent_frontier) + len(rare_frontier),
                rejected_constraints=candidates_rejected_constraints,
                constraint_rejection_reasons=constraint_rejection_reasons,
                rare_evaluated=rare_evaluated,
                rare_accepted=rare_accepted,
                rare_rejected=rare_rejected,
                rare_rejection_reasons=rare_rejection_reasons,
                rejected_proposals=rejected_proposals,
                strategies_used=strategies_used,
                notes=notes,
            )

        if prop_report.accepted:
            prop_floor = (
                1
                if any(item.discovery_mode == "rare" for item in prop_report.accepted)
                else (
                    rare_cfg.min_rare_support
                    if rare_enabled and rare_cfg is not None
                    else cfg.min_support
                )
            )
            prop_patterns = [item.pattern for item in prop_report.accepted]
            candidates_generated += len(prop_patterns)
            seen_candidates.update(prop_patterns)
            supported_props, eval_abort = _evaluate_candidate_supports(
                prop_patterns,
                atoms=atoms,
                main=main,
                min_support=prop_floor,
                swipl=swipl,
                timeout_seconds=timeout_seconds,
                max_memory_mb=cfg.max_memory_mb,
                deadline=deadline,
                cancel_event=cancel_event,
                peak_rss_holder=peak_rss_holder,
                terminated_counter=terminated_counter,
            )
            if eval_abort is not None:
                return build_run(
                    accepted_items,
                    depth_reached=depth_reached,
                    completed=False,
                    stopped_reason=eval_abort,
                    generated=candidates_generated,
                    evaluated=candidates_evaluated,
                    accepted=candidates_accepted,
                    rejected_support=candidates_rejected_support,
                    skipped_budget=candidates_skipped_budget,
                    skipped_duplicate=candidates_skipped_duplicate,
                    frontier_not_expanded=len(frequent_frontier) + len(rare_frontier),
                    rejected_constraints=candidates_rejected_constraints,
                    constraint_rejection_reasons=constraint_rejection_reasons,
                    rare_evaluated=rare_evaluated,
                    rare_accepted=rare_accepted,
                    rare_rejected=rare_rejected,
                    rare_rejection_reasons=rare_rejection_reasons,
                    rejected_proposals=rejected_proposals,
                    strategies_used=strategies_used,
                    notes=notes,
                )
            candidates_evaluated += len(prop_patterns)
            for item in prop_report.accepted:
                sup = supported_props.get(item.pattern, 0)
                if item.discovery_mode == "rare":
                    rare_evaluated += 1
                    min_req = rare_cfg.min_rare_support if rare_cfg is not None else 1
                    if sup >= min_req:
                        accepted_items[item.pattern] = (sup, item)
                        candidates_accepted += 1
                        rare_accepted += 1
                        rare_frontier.append(item)
                    else:
                        candidates_rejected_support += 1
                        rare_rejected += 1
                        rare_rejection_reasons["below_rare_min_support"] = (
                            rare_rejection_reasons.get("below_rare_min_support", 0) + 1
                        )
                elif sup >= cfg.min_support:
                    accepted_items[item.pattern] = (sup, item)
                    candidates_accepted += 1
                    frequent_frontier.append(item)
                    discovered_motifs.append(item.pattern)
                elif (
                    rare_enabled
                    and rare_cfg is not None
                    and sup >= rare_cfg.min_rare_support
                ):
                    rare_evaluated += 1
                    clauses = _expression_clauses(item.pattern)
                    admitted, exp_reason, rej_reason = evaluate_rare_policy(
                        clauses,
                        support=sup,
                        min_support=cfg.min_support,
                        rare_config=rare_cfg,
                        seen_predicate_signatures=seen_frequent_signatures,
                    )
                    if admitted:
                        rare_origin = CandidateOrigin(
                            pattern=item.pattern,
                            discovery_depth=item.discovery_depth,
                            generator_strategy=item.generator_strategy,
                            generator_history=item.generator_history,
                            discovery_mode="rare",
                            exploration_reason=exp_reason,
                        )
                        accepted_items[item.pattern] = (sup, rare_origin)
                        candidates_accepted += 1
                        rare_accepted += 1
                        rare_frontier.append(rare_origin)
                    else:
                        candidates_rejected_support += 1
                        rare_rejected += 1
                        key = rej_reason or "rare_policy_unmet"
                        rare_rejection_reasons[key] = (
                            rare_rejection_reasons.get(key, 0) + 1
                        )
                else:
                    candidates_rejected_support += 1

        if prop_report.stopped_reason == "candidate_budget_exceeded":
            return build_run(
                accepted_items,
                depth_reached=depth_reached,
                completed=False,
                stopped_reason="candidate_budget_exceeded",
                generated=candidates_generated,
                evaluated=candidates_evaluated,
                accepted=candidates_accepted,
                rejected_support=candidates_rejected_support,
                skipped_budget=candidates_skipped_budget,
                skipped_duplicate=candidates_skipped_duplicate,
                frontier_not_expanded=len(frequent_frontier) + len(rare_frontier),
                rejected_constraints=candidates_rejected_constraints,
                constraint_rejection_reasons=constraint_rejection_reasons,
                rare_evaluated=rare_evaluated,
                rare_accepted=rare_accepted,
                rare_rejected=rare_rejected,
                rare_rejection_reasons=rare_rejection_reasons,
                rejected_proposals=rejected_proposals,
                strategies_used=strategies_used,
                notes=notes,
            )

    # Iterative multi-strategy expansion for max_depth >= 1.
    if cfg.max_depth > 0 and any(
        s in ("seed_extension", "motif_gluing", "bundle_expansion")
        for s in cfg.strategies
    ):
        sorted_freq_seeds = tuple(sorted(frequent_seeds))
        sorted_rare_seeds = tuple(sorted(rare_seeds))
        all_seeds_for_rare = tuple(sorted(frequent_seeds | rare_seeds))
        if not frequent_frontier and not rare_frontier:
            stopped_reason = "frontier_exhausted"
            notes.append("depth-0 produced no expandable frontier")
        else:
            for depth in range(1, cfg.max_depth + 1):
                active_frontier_count = len(frequent_frontier) + (
                    len(rare_frontier) if rare_enabled else 0
                )
                if active_frontier_count == 0:
                    stopped_reason = "frontier_exhausted"
                    notes.append(f"frontier exhausted before depth {depth}")
                    break

                batch_origins: list[CandidateOrigin] = []
                batch_seen: set[str] = set()
                step_stop_reason: str | None = None
                step_frontier_not_expanded = 0

                def add_candidates(
                    res_candidates: Sequence[CandidateOrigin],
                    target_seen: set[str] = batch_seen,
                    target_origins: list[CandidateOrigin] = batch_origins,
                ) -> None:
                    nonlocal candidates_skipped_duplicate
                    for cand in res_candidates:
                        if (
                            cand.pattern in seen_candidates
                            or cand.pattern in target_seen
                        ):
                            candidates_skipped_duplicate += 1
                            continue
                        target_seen.add(cand.pattern)
                        target_origins.append(cand)

                # Expand frequent frontier across enabled expansion strategies.
                if frequent_frontier:
                    for strategy in cfg.strategies:
                        if strategy == "direct_proposal":
                            continue
                        remaining_budget = (
                            cfg.max_candidates
                            - candidates_generated
                            - len(batch_origins)
                            if cfg.max_candidates is not None
                            else None
                        )
                        if remaining_budget is not None and remaining_budget <= 0:
                            step_stop_reason = "candidate_budget_exceeded"
                            step_frontier_not_expanded = len(frequent_frontier)
                            break

                        if strategy == "seed_extension":
                            if not sorted_freq_seeds:
                                continue
                            res = expand_seed_extension(
                                frequent_frontier,
                                sorted_freq_seeds,
                                depth=depth,
                                schema=schema,
                                seen_candidates=seen_candidates | batch_seen,
                                max_to_generate=remaining_budget,
                                deadline=deadline,
                                cancel_event=cancel_event,
                                max_memory_mb=cfg.max_memory_mb,
                                rss_fn=sample_rss,
                            )
                        elif strategy == "motif_gluing":
                            if not discovered_motifs:
                                continue
                            strategies_used.append("motif_gluing")
                            res = expand_motif_gluing(
                                frequent_frontier,
                                discovered_motifs,
                                depth=depth,
                                schema=schema,
                                seen_candidates=seen_candidates | batch_seen,
                                max_to_generate=remaining_budget,
                                deadline=deadline,
                                cancel_event=cancel_event,
                                max_memory_mb=cfg.max_memory_mb,
                                rss_fn=sample_rss,
                            )
                        elif strategy == "bundle_expansion":
                            active_bundles = (
                                cfg.bundles
                                if cfg.bundles
                                else derive_auto_bundles(discovered_motifs)
                            )
                            if not active_bundles:
                                continue
                            strategies_used.append("bundle_expansion")
                            res = expand_bundles(
                                frequent_frontier,
                                active_bundles,
                                depth=depth,
                                schema=schema,
                                seen_candidates=seen_candidates | batch_seen,
                                max_to_generate=remaining_budget,
                                deadline=deadline,
                                cancel_event=cancel_event,
                                max_memory_mb=cfg.max_memory_mb,
                                rss_fn=sample_rss,
                            )
                        else:
                            continue

                        candidates_skipped_duplicate += res.skipped_duplicate
                        candidates_skipped_budget += res.skipped_budget
                        candidates_rejected_constraints += res.skipped_constraint
                        _record_counts(
                            constraint_rejection_reasons, res.rejection_counts
                        )
                        add_candidates(res.candidates)
                        if res.stopped_reason is not None:
                            step_stop_reason = res.stopped_reason
                            step_frontier_not_expanded = res.frontier_not_expanded
                            break

                # Expand rare candidates (rare seeds / frontier) under rare budget.
                if (
                    step_stop_reason is None
                    and rare_enabled
                    and rare_cfg is not None
                    and (rare_deadline is None or time.monotonic() < rare_deadline)
                    and (
                        rare_cfg.max_rare_candidates is None
                        or rare_evaluated < rare_cfg.max_rare_candidates
                    )
                ):
                    rare_cap = (
                        rare_cfg.max_rare_candidates - rare_evaluated
                        if rare_cfg.max_rare_candidates is not None
                        else None
                    )
                    global_cap = (
                        cfg.max_candidates - candidates_generated - len(batch_origins)
                        if cfg.max_candidates is not None
                        else None
                    )
                    eff_rare_cap = (
                        min(rare_cap, global_cap)
                        if rare_cap is not None and global_cap is not None
                        else (rare_cap if rare_cap is not None else global_cap)
                    )
                    if eff_rare_cap is None or eff_rare_cap > 0:
                        if frequent_frontier and sorted_rare_seeds:
                            res_fr = expand_seed_extension(
                                frequent_frontier,
                                sorted_rare_seeds,
                                depth=depth,
                                schema=schema,
                                seen_candidates=seen_candidates | batch_seen,
                                max_to_generate=eff_rare_cap,
                                deadline=deadline,
                                cancel_event=cancel_event,
                                max_memory_mb=cfg.max_memory_mb,
                                rss_fn=sample_rss,
                            )
                            candidates_skipped_duplicate += res_fr.skipped_duplicate
                            candidates_rejected_constraints += res_fr.skipped_constraint
                            _record_counts(
                                constraint_rejection_reasons, res_fr.rejection_counts
                            )
                            add_candidates(
                                [
                                    CandidateOrigin(
                                        pattern=c.pattern,
                                        discovery_depth=c.discovery_depth,
                                        generator_strategy=c.generator_strategy,
                                        generator_history=c.generator_history,
                                        discovery_mode="rare",
                                        exploration_reason=None,
                                    )
                                    for c in res_fr.candidates
                                ]
                            )
                        if rare_frontier and all_seeds_for_rare:
                            rem_rare = (
                                rare_cfg.max_rare_candidates
                                - rare_evaluated
                                - sum(
                                    1
                                    for c in batch_origins
                                    if c.discovery_mode == "rare"
                                )
                                if rare_cfg.max_rare_candidates is not None
                                else None
                            )
                            if rem_rare is None or rem_rare > 0:
                                res_rr = expand_seed_extension(
                                    rare_frontier,
                                    all_seeds_for_rare,
                                    depth=depth,
                                    schema=schema,
                                    seen_candidates=seen_candidates | batch_seen,
                                    max_to_generate=rem_rare,
                                    deadline=deadline,
                                    cancel_event=cancel_event,
                                    max_memory_mb=cfg.max_memory_mb,
                                    rss_fn=sample_rss,
                                )
                                candidates_skipped_duplicate += res_rr.skipped_duplicate
                                candidates_rejected_constraints += (
                                    res_rr.skipped_constraint
                                )
                                _record_counts(
                                    constraint_rejection_reasons,
                                    res_rr.rejection_counts,
                                )
                                add_candidates(res_rr.candidates)

                candidates_generated += len(batch_origins)
                seen_candidates.update(item.pattern for item in batch_origins)

                if step_stop_reason in {
                    "cancelled",
                    "time_budget_exceeded",
                    "memory_budget_exceeded",
                }:
                    completed = False
                    stopped_reason = step_stop_reason
                    frontier_not_expanded = step_frontier_not_expanded
                    notes.append(
                        f"expansion stopped at depth {depth}: {step_stop_reason}"
                    )
                    break

                if not batch_origins:
                    if step_stop_reason is not None:
                        completed = False
                        stopped_reason = step_stop_reason
                        frontier_not_expanded = step_frontier_not_expanded
                        notes.append(
                            f"expansion stopped at depth {depth}: {step_stop_reason}"
                        )
                    else:
                        stopped_reason = "frontier_exhausted"
                        notes.append(f"no new unique candidates at depth {depth}")
                    break

                eval_patterns = [item.pattern for item in batch_origins]
                next_supported, eval_abort = _evaluate_candidate_supports(
                    eval_patterns,
                    atoms=atoms,
                    main=main,
                    min_support=effective_depth0_floor,
                    swipl=swipl,
                    timeout_seconds=timeout_seconds,
                    max_memory_mb=cfg.max_memory_mb,
                    deadline=deadline,
                    cancel_event=cancel_event,
                    peak_rss_holder=peak_rss_holder,
                    terminated_counter=terminated_counter,
                )
                if eval_abort is not None:
                    completed = False
                    stopped_reason = eval_abort
                    frontier_not_expanded = active_frontier_count
                    notes.append(
                        f"PeTTa evaluation aborted at depth {depth}: {eval_abort}"
                    )
                    break

                depth_reached = depth
                candidates_evaluated += len(batch_origins)
                next_frequent_frontier: list[CandidateOrigin] = []
                next_rare_frontier: list[CandidateOrigin] = []

                for item in batch_origins:
                    support = next_supported.get(item.pattern, 0)
                    if support >= cfg.min_support and item.discovery_mode == "frequent":
                        accepted_items[item.pattern] = (support, item)
                        candidates_accepted += 1
                        next_frequent_frontier.append(item)
                        discovered_motifs.append(item.pattern)
                        clauses = _expression_clauses(item.pattern)
                        heads = tuple(
                            sorted(
                                clause[0]
                                for clause in clauses
                                if isinstance(clause, tuple)
                                and clause
                                and isinstance(clause[0], str)
                            )
                        )
                        seen_frequent_signatures.add(heads)
                    elif (
                        rare_enabled
                        and rare_cfg is not None
                        and rare_cfg.min_rare_support <= support < cfg.min_support
                    ):
                        if (
                            rare_cfg.max_rare_candidates is not None
                            and rare_evaluated >= rare_cfg.max_rare_candidates
                        ):
                            candidates_rejected_support += 1
                            continue
                        rare_evaluated += 1
                        clauses = _expression_clauses(item.pattern)
                        admitted, exp_reason, rej_reason = evaluate_rare_policy(
                            clauses,
                            support=support,
                            min_support=cfg.min_support,
                            rare_config=rare_cfg,
                            seen_predicate_signatures=seen_frequent_signatures,
                        )
                        if admitted:
                            rare_origin = CandidateOrigin(
                                pattern=item.pattern,
                                discovery_depth=item.discovery_depth,
                                generator_strategy=item.generator_strategy,
                                generator_history=item.generator_history,
                                discovery_mode="rare",
                                exploration_reason=exp_reason,
                            )
                            accepted_items[item.pattern] = (support, rare_origin)
                            candidates_accepted += 1
                            rare_accepted += 1
                            next_rare_frontier.append(rare_origin)
                        else:
                            candidates_rejected_support += 1
                            rare_rejected += 1
                            key = rej_reason or "rare_policy_unmet"
                            rare_rejection_reasons[key] = (
                                rare_rejection_reasons.get(key, 0) + 1
                            )
                    elif support >= cfg.min_support and item.discovery_mode == "rare":
                        # Rare-seed expansion that actually achieved >= min_support!
                        freq_origin = CandidateOrigin(
                            pattern=item.pattern,
                            discovery_depth=item.discovery_depth,
                            generator_strategy=item.generator_strategy,
                            generator_history=item.generator_history,
                            discovery_mode="frequent",
                            exploration_reason=None,
                        )
                        accepted_items[item.pattern] = (support, freq_origin)
                        candidates_accepted += 1
                        next_frequent_frontier.append(freq_origin)
                        discovered_motifs.append(item.pattern)
                    else:
                        candidates_rejected_support += 1
                        if item.discovery_mode == "rare":
                            rare_evaluated += 1
                            rare_rejected += 1
                            rare_rejection_reasons["below_rare_min_support"] = (
                                rare_rejection_reasons.get("below_rare_min_support", 0)
                                + 1
                            )

                frequent_frontier = next_frequent_frontier
                rare_frontier = next_rare_frontier

                if step_stop_reason == "candidate_budget_exceeded":
                    completed = False
                    stopped_reason = "candidate_budget_exceeded"
                    frontier_not_expanded = step_frontier_not_expanded
                    notes.append(
                        f"candidate budget ({cfg.max_candidates}) reached "
                        f"during depth {depth}"
                    )
                    break

    return build_run(
        accepted_items,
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
        rejected_constraints=candidates_rejected_constraints,
        constraint_rejection_reasons=constraint_rejection_reasons,
        rare_evaluated=rare_evaluated,
        rare_accepted=rare_accepted,
        rare_rejected=rare_rejected,
        rare_rejection_reasons=rare_rejection_reasons,
        rejected_proposals=rejected_proposals,
        strategies_used=strategies_used,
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
    """Persist observed support records with provenance without overwriting."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    config_summary = run.config.to_summary_dict() if run.config is not None else None
    config_digest = run.config_digest or (
        run.config.config_digest() if run.config is not None else None
    )
    with output.open("x", encoding="utf-8", newline="\n") as writer:
        for record in run.records:
            payload: dict[str, object] = {
                "graph_sha256": run.graph_sha256,
                "miner_revision": run.miner_revision,
                "pattern": record.pattern,
                "petta_revision": run.petta_revision,
                "support": record.support,
                "discovery_depth": record.discovery_depth,
                "generator_strategy": record.generator_strategy,
                "generator_history": list(record.generator_history),
                "discovery_mode": record.discovery_mode,
            }
            if record.exploration_reason is not None:
                payload["exploration_reason"] = record.exploration_reason
            if record.effective_min_support is not None:
                payload["effective_min_support"] = record.effective_min_support
            if config_digest is not None:
                payload["config_digest"] = config_digest
            if config_summary is not None:
                payload["discovery_config"] = config_summary
            writer.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
    return output


def add_discovery_cli_arguments(parser: argparse.ArgumentParser) -> None:
    """Register shared Stage 1 discovery configuration flags on a CLI parser."""

    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument(
        "--max-depth",
        type=int,
        default=0,
        help="conjunction-expansion depth (0 = 2 clauses, d = up to d+2 clauses)",
    )
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--time-budget-seconds", type=float)
    parser.add_argument("--max-memory-mb", type=int)
    parser.add_argument("--max-pattern-size", type=int)
    parser.add_argument(
        "--strategies",
        default="seed_extension",
        help=(
            "comma-separated strategies: seed_extension,motif_gluing,"
            "bundle_expansion,direct_proposal"
        ),
    )
    parser.add_argument(
        "--allowed-predicates",
        help="comma-separated predicate whitelist",
    )
    parser.add_argument(
        "--unknown-type-policy",
        choices=SUPPORTED_UNKNOWN_TYPE_POLICIES,
        default="allow",
    )
    parser.add_argument("--disallow-variable-reuse", action="store_true")
    parser.add_argument("--allow-disconnected", action="store_true")
    parser.add_argument("--allow-duplicate-clauses", action="store_true")
    parser.add_argument("--disallow-self-joins", action="store_true")
    parser.add_argument("--disallow-parallel-self-joins", action="store_true")
    parser.add_argument("--expansion-bundles-json", type=Path)
    parser.add_argument("--proposals-json", type=Path)
    parser.add_argument("--rare-explore", action="store_true")
    parser.add_argument("--rare-min-support", type=int, default=1)
    parser.add_argument(
        "--rare-policy",
        default="structural_novelty",
        help="rare exploration policy name",
    )
    parser.add_argument("--rare-target-predicates")
    parser.add_argument("--rare-min-clauses", type=int, default=3)
    parser.add_argument("--rare-min-distinct-predicates", type=int, default=2)
    parser.add_argument("--rare-max-candidates", type=int)
    parser.add_argument("--rare-time-budget-seconds", type=float)


def _load_bundles_file(path: Path | None) -> tuple[BundleSpec, ...]:
    if path is None:
        return ()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("bundles JSON must be a list of bundle objects")
    return tuple(
        BundleSpec(
            name=str(item["name"]),
            clauses=tuple(str(c) for c in item["clauses"]),
            depth_cost=int(item.get("depth_cost", 1)),
        )
        for item in raw
    )


def _load_proposals_file(path: Path | None) -> tuple[StructuredPatternProposal, ...]:
    if path is None:
        return ()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("proposals JSON must be a list of proposal objects")
    return tuple(
        StructuredPatternProposal(
            proposal_id=str(item["proposal_id"]),
            clauses=tuple(tuple(str(tok) for tok in c) for c in item["clauses"]),
            rationale=str(item.get("rationale", "direct_proposal")),
            discovery_mode=item.get("discovery_mode", "frequent"),
            exploration_reason=item.get("exploration_reason"),
        )
        for item in raw
    )


def discovery_config_from_cli_args(options: argparse.Namespace) -> DiscoveryConfig:
    """Build and validate a DiscoveryConfig from parsed CLI arguments."""

    strategies = tuple(
        part.strip() for part in str(options.strategies).split(",") if part.strip()
    )
    allowed_preds = (
        tuple(
            part.strip()
            for part in str(options.allowed_predicates).split(",")
            if part.strip()
        )
        if options.allowed_predicates is not None
        else None
    )
    rare_cfg: RareExplorationConfig | None = None
    if options.rare_explore:
        rare_targets = (
            tuple(
                part.strip()
                for part in str(options.rare_target_predicates).split(",")
                if part.strip()
            )
            if options.rare_target_predicates
            else ()
        )
        rare_cfg = RareExplorationConfig(
            enabled=True,
            min_rare_support=options.rare_min_support,
            policy=options.rare_policy,
            target_predicates=rare_targets,
            min_clauses=options.rare_min_clauses,
            min_distinct_predicates=options.rare_min_distinct_predicates,
            max_rare_candidates=options.rare_max_candidates,
            rare_time_budget_seconds=options.rare_time_budget_seconds,
        )
    return DiscoveryConfig(
        min_support=options.min_support,
        max_depth=options.max_depth,
        max_candidates=options.max_candidates,
        time_budget_seconds=options.time_budget_seconds,
        max_memory_mb=options.max_memory_mb,
        max_pattern_size=options.max_pattern_size,
        strategies=strategies,
        allowed_predicates=allowed_preds,
        allow_variable_reuse=not options.disallow_variable_reuse,
        require_shared_variable=not options.allow_disconnected,
        allow_duplicate_clauses=options.allow_duplicate_clauses,
        allow_self_joins=not options.disallow_self_joins,
        allow_parallel_self_joins=not options.disallow_parallel_self_joins,
        unknown_type_policy=options.unknown_type_policy,
        bundles=_load_bundles_file(options.expansion_bundles_json),
        proposals=_load_proposals_file(options.proposals_json),
        rare_exploration=rare_cfg,
    )

"""Pattern-growth configuration, structural constraints, strategies, and rare policy.

This module intentionally has no dependency on ``hybrid_miner.contracts``,
``hybrid_miner.ontology``, or ``hybrid_miner.ingestion`` so raw-graph mining
remains standalone while ontology-aware pipelines can supply ``PredicateSpec``
metadata derived from an ``OntologyBundle``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from hybrid_miner.mining.canonicalize_patterns import (
    Expression,
    canonicalize_clauses,
    canonicalize_pattern,
    parse_expression,
    render_expression,
)

SUPPORTED_STRATEGIES: tuple[str, ...] = (
    "seed_extension",
    "motif_gluing",
    "bundle_expansion",
    "direct_proposal",
)
SUPPORTED_UNKNOWN_TYPE_POLICIES: tuple[str, ...] = ("allow", "reject")
SUPPORTED_RARE_POLICIES: tuple[str, ...] = (
    "structural_novelty",
    "predicate_focus",
    "motif_uniqueness",
    "task_relevance",
    "combined",
    "support_band",
)


def _is_valid_variable(token: str) -> bool:
    return (
        len(token) >= 2
        and token.startswith("$")
        and not any(ch.isspace() or ch in "()" for ch in token)
    )


def _is_valid_symbol(token: str) -> bool:
    return bool(token) and not any(ch.isspace() or ch in "()" for ch in token)


def expression_variables(expression: Expression) -> tuple[str, ...]:
    """Return distinct ``$var`` tokens in left-to-right traversal order."""

    ordered: list[str] = []

    def visit(node: Expression) -> None:
        if isinstance(node, tuple):
            for item in node:
                visit(item)
        elif node.startswith("$") and node not in ordered:
            ordered.append(node)

    visit(expression)
    return tuple(ordered)


def substitute_variables(expression: Expression, mapping: dict[str, str]) -> Expression:
    """Substitute ``$var`` tokens according to ``mapping``."""

    if isinstance(expression, tuple):
        return tuple(substitute_variables(item, mapping) for item in expression)
    if expression.startswith("$"):
        return mapping.get(expression, expression)
    return expression


def split_conjunction_clauses(expression: Expression) -> tuple[Expression, ...]:
    """Split a parsed pattern expression into its top-level clause expressions."""

    if not isinstance(expression, tuple) or not expression:
        raise ValueError("pattern must be a non-empty expression")
    if expression[0] == ",":
        if len(expression) < 2:
            raise ValueError("conjunction pattern must contain at least one clause")
        return expression[1:]
    return (expression,)


def _predicate_base_name(head: str) -> str:
    """Return unversioned/unsigned predicate name for user-friendly matching."""

    base = head.split("@", 1)[0]
    for prefix in ("Obligation-", "Permission-", "Negated-"):
        if base.startswith(prefix):
            base = base[len(prefix) :]
    if base.startswith("Negated-"):
        base = base[len("Negated-") :]
    return base


@dataclass(frozen=True, slots=True)
class PredicateSpec:
    """Structural and type signature for one predicate head."""

    head: str
    argument_types: tuple[tuple[str, ...], ...] = ()
    arity: int | None = None
    allow_self_join: bool = True
    allow_parallel_self_join: bool = True
    max_occurrences: int | None = None
    provisional: bool = False
    is_rule: bool = False

    def __post_init__(self) -> None:
        if not self.head or not _is_valid_symbol(self.head):
            raise ValueError("PredicateSpec.head must be a non-empty symbol")
        if self.arity is not None and (
            isinstance(self.arity, bool)
            or not isinstance(self.arity, int)
            or self.arity < 1
        ):
            raise ValueError("PredicateSpec.arity must be a positive integer")
        if self.argument_types:
            if self.arity is not None and self.arity != len(self.argument_types):
                raise ValueError(
                    f"PredicateSpec {self.head!r} arity disagrees with argument_types"
                )
            for position in self.argument_types:
                if not position or any(not item.strip() for item in position):
                    raise ValueError(
                        f"PredicateSpec {self.head!r} has empty argument type slot"
                    )
        if self.max_occurrences is not None and (
            isinstance(self.max_occurrences, bool)
            or not isinstance(self.max_occurrences, int)
            or self.max_occurrences < 1
        ):
            raise ValueError("PredicateSpec.max_occurrences must be a positive integer")

    @property
    def effective_arity(self) -> int | None:
        if self.arity is not None:
            return self.arity
        if self.argument_types:
            return len(self.argument_types)
        return None


@dataclass(frozen=True, slots=True)
class BundleSpec:
    """A connected multi-clause bundle for atomic bundle expansion."""

    name: str
    clauses: tuple[str, ...]
    depth_cost: int = 1

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("BundleSpec.name cannot be empty")
        if len(self.clauses) < 2:
            raise ValueError("BundleSpec requires at least 2 clauses")
        if (
            isinstance(self.depth_cost, bool)
            or not isinstance(self.depth_cost, int)
            or self.depth_cost < 1
        ):
            raise ValueError("BundleSpec.depth_cost must be a positive integer")
        parsed: list[Expression] = []
        for raw in self.clauses:
            expr = parse_expression(raw)
            if not isinstance(expr, tuple) or len(expr) < 2 or expr[0] == ",":
                raise ValueError(
                    f"BundleSpec {self.name!r} clause must be a single predicate term"
                )
            parsed.append(expr)
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"BundleSpec {self.name!r} contains duplicate clauses")
        if not _clauses_are_connected(tuple(parsed)):
            raise ValueError(f"BundleSpec {self.name!r} clauses must be connected")


@dataclass(frozen=True, slots=True)
class StructuredPatternProposal:
    """Explicit structured candidate pattern submitted via direct proposal."""

    proposal_id: str
    clauses: tuple[tuple[str, ...], ...]
    rationale: str = "direct_proposal"
    discovery_mode: Literal["frequent", "rare"] = "frequent"
    exploration_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.proposal_id.strip():
            raise ValueError("StructuredPatternProposal.proposal_id cannot be empty")
        if not self.clauses:
            raise ValueError("StructuredPatternProposal requires at least one clause")
        if self.discovery_mode not in ("frequent", "rare"):
            raise ValueError("discovery_mode must be 'frequent' or 'rare'")
        if self.discovery_mode == "rare" and (
            self.exploration_reason is None or not self.exploration_reason.strip()
        ):
            raise ValueError(
                "rare StructuredPatternProposal requires an explicit exploration_reason"
            )
        for clause in self.clauses:
            if len(clause) < 2 or any(not isinstance(item, str) for item in clause):
                raise ValueError(
                    "StructuredPatternProposal clause must have predicate and arguments"
                )
            if not _is_valid_symbol(clause[0]) or clause[0] == ",":
                raise ValueError(
                    f"invalid predicate symbol in proposal {self.proposal_id!r}"
                )
            for arg in clause[1:]:
                if not _is_valid_symbol(arg):
                    raise ValueError(
                        f"invalid argument {arg!r} in proposal {self.proposal_id!r}"
                    )


@dataclass(frozen=True, slots=True)
class RareExplorationConfig:
    """Explicit opt-in policy for controlled low-support pattern exploration."""

    enabled: bool = False
    min_rare_support: int = 1
    policy: Literal[
        "structural_novelty",
        "predicate_focus",
        "motif_uniqueness",
        "task_relevance",
        "combined",
        "support_band",
    ] = "structural_novelty"
    target_predicates: tuple[str, ...] = ()
    min_clauses: int = 3
    min_distinct_predicates: int = 2
    max_rare_candidates: int | None = None
    rare_time_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("RareExplorationConfig.enabled must be a boolean")
        if (
            isinstance(self.min_rare_support, bool)
            or not isinstance(self.min_rare_support, int)
            or self.min_rare_support < 1
        ):
            raise ValueError("min_rare_support must be a positive integer")
        if self.policy not in SUPPORTED_RARE_POLICIES:
            raise ValueError(f"unsupported rare exploration policy: {self.policy!r}")
        if (
            isinstance(self.min_clauses, bool)
            or not isinstance(self.min_clauses, int)
            or self.min_clauses < 1
        ):
            raise ValueError("min_clauses must be a positive integer")
        if (
            isinstance(self.min_distinct_predicates, bool)
            or not isinstance(self.min_distinct_predicates, int)
            or self.min_distinct_predicates < 1
        ):
            raise ValueError("min_distinct_predicates must be a positive integer")
        if self.max_rare_candidates is not None and (
            isinstance(self.max_rare_candidates, bool)
            or not isinstance(self.max_rare_candidates, int)
            or self.max_rare_candidates < 1
        ):
            raise ValueError("max_rare_candidates must be a positive integer")
        if self.rare_time_budget_seconds is not None and (
            isinstance(self.rare_time_budget_seconds, bool)
            or not isinstance(self.rare_time_budget_seconds, (int, float))
            or not math.isfinite(self.rare_time_budget_seconds)
            or self.rare_time_budget_seconds <= 0.0
        ):
            raise ValueError(
                "rare_time_budget_seconds must be a positive finite number"
            )
        if self.enabled and self.policy in ("predicate_focus", "task_relevance"):
            if not self.target_predicates:
                raise ValueError(
                    f"rare policy {self.policy!r} requires non-empty target_predicates"
                )


def _clauses_are_connected(clauses: Sequence[Expression]) -> bool:
    """Return True if all clauses form a single connected component over variables."""

    if len(clauses) <= 1:
        return True
    clause_vars = [set(expression_variables(clause)) for clause in clauses]
    if any(not variables for variables in clause_vars):
        return False
    visited = {0}
    queue: deque[int] = deque([0])
    while queue:
        current = queue.popleft()
        for other in range(len(clauses)):
            if other in visited:
                continue
            if clause_vars[current] & clause_vars[other]:
                visited.add(other)
                queue.append(other)
    return len(visited) == len(clauses)


def _clause_predicate_matches(head: str, target: str) -> bool:
    return head == target or _predicate_base_name(head) == target


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of structural/type pre-evaluation validation for a candidate."""

    valid: bool
    reason: str | None = None


class GrowthSchema:
    """Compiled structural and type constraints for candidate pattern validation."""

    def __init__(
        self,
        *,
        predicate_specs: Sequence[PredicateSpec] = (),
        allowed_predicates: Sequence[str] | None = None,
        unknown_type_policy: Literal["allow", "reject"] = "allow",
        allow_variable_reuse: bool = True,
        require_shared_variable: bool = True,
        allow_duplicate_clauses: bool = False,
        allow_self_joins: bool = True,
        allow_parallel_self_joins: bool = True,
        max_pattern_size: int | None = None,
    ) -> None:
        if unknown_type_policy not in SUPPORTED_UNKNOWN_TYPE_POLICIES:
            raise ValueError(
                f"unknown_type_policy must be one of {SUPPORTED_UNKNOWN_TYPE_POLICIES}"
            )
        self.specs_by_head: dict[str, PredicateSpec] = {}
        self.specs_by_base: dict[str, list[PredicateSpec]] = {}
        for spec in predicate_specs:
            if spec.head in self.specs_by_head:
                raise ValueError(f"duplicate PredicateSpec for {spec.head!r}")
            self.specs_by_head[spec.head] = spec
            self.specs_by_base.setdefault(_predicate_base_name(spec.head), []).append(
                spec
            )
        self.allowed_predicates: tuple[str, ...] | None = (
            tuple(allowed_predicates) if allowed_predicates is not None else None
        )
        self.unknown_type_policy = unknown_type_policy
        self.allow_variable_reuse = allow_variable_reuse
        self.require_shared_variable = require_shared_variable
        self.allow_duplicate_clauses = allow_duplicate_clauses
        self.allow_self_joins = allow_self_joins
        self.allow_parallel_self_joins = allow_parallel_self_joins
        self.max_pattern_size = max_pattern_size

    def _resolve_spec(self, head: str) -> PredicateSpec | None:
        direct = self.specs_by_head.get(head)
        if direct is not None:
            return direct
        matches = self.specs_by_base.get(_predicate_base_name(head), ())
        if len(matches) == 1:
            return matches[0]
        return None

    def validate_clauses(self, clauses: Sequence[Expression]) -> ValidationResult:
        """Validate shape, arity, predicates, connectivity, types, and self-joins."""

        if not clauses:
            return ValidationResult(False, "empty_pattern")
        if self.max_pattern_size is not None and len(clauses) > self.max_pattern_size:
            return ValidationResult(False, "max_pattern_size_exceeded")

        flat_clauses: list[tuple[str, ...]] = []
        for clause in clauses:
            if not isinstance(clause, tuple) or len(clause) < 2:
                return ValidationResult(False, "invalid_clause_shape")
            if clause[0] == ",":
                return ValidationResult(False, "nested_conjunction_unsupported")
            if any(
                not isinstance(item, str) or not _is_valid_symbol(item)
                for item in clause
            ):
                return ValidationResult(False, "invalid_clause_token")
            flat_clauses.append(tuple(str(item) for item in clause))

        if not self.allow_duplicate_clauses and len(set(flat_clauses)) != len(
            flat_clauses
        ):
            return ValidationResult(False, "duplicate_clause")

        var_counts_across_clauses: dict[str, int] = {}
        predicate_counts: dict[str, int] = {}
        var_allowed_types: dict[str, set[str]] = {}
        clauses_by_head: dict[str, list[tuple[str, ...]]] = {}

        for clause in flat_clauses:
            head = clause[0]
            operands = clause[1:]
            if self.allowed_predicates is not None and not any(
                _clause_predicate_matches(head, allowed)
                for allowed in self.allowed_predicates
            ):
                return ValidationResult(False, f"predicate_not_allowed:{head}")

            spec = self._resolve_spec(head)
            if spec is None:
                if self.unknown_type_policy == "reject":
                    return ValidationResult(False, f"unknown_predicate:{head}")
            else:
                if spec.is_rule:
                    pass
                elif spec.provisional:
                    if len(operands) < 2:
                        return ValidationResult(False, f"invalid_arity:{head}")
                else:
                    expected_arity = spec.effective_arity
                    if expected_arity is not None and len(operands) != expected_arity:
                        return ValidationResult(False, f"invalid_arity:{head}")
                    if spec.argument_types:
                        for arg, allowed_types in zip(
                            operands, spec.argument_types, strict=True
                        ):
                            if not arg.startswith("$"):
                                continue
                            allowed_set = set(allowed_types)
                            current = var_allowed_types.get(arg)
                            if current is None:
                                var_allowed_types[arg] = allowed_set
                            else:
                                intersection = current & allowed_set
                                if not intersection:
                                    return ValidationResult(
                                        False, f"type_incompatible:{arg}"
                                    )
                                var_allowed_types[arg] = intersection

                predicate_counts[head] = predicate_counts.get(head, 0) + 1
                if (
                    spec.max_occurrences is not None
                    and predicate_counts[head] > spec.max_occurrences
                ):
                    return ValidationResult(False, f"predicate_occurrence_limit:{head}")
                if not spec.allow_self_join and predicate_counts[head] > 1:
                    return ValidationResult(False, f"disallowed_self_join:{head}")
            clauses_by_head.setdefault(head, []).append(clause)

            clause_var_set: set[str] = set()
            for arg in operands:
                if arg.startswith("$"):
                    if not _is_valid_variable(arg):
                        return ValidationResult(False, f"invalid_variable:{arg}")
                    clause_var_set.add(arg)
            if not self.allow_variable_reuse:
                # Within one clause a variable cannot repeat, and no variable can
                # participate in more than 2 clauses (star hub reuse forbidden).
                clause_vars_list = [arg for arg in operands if arg.startswith("$")]
                if len(clause_vars_list) != len(clause_var_set):
                    return ValidationResult(
                        False, "disallowed_intra_clause_variable_reuse"
                    )
            for var in clause_var_set:
                var_counts_across_clauses[var] = (
                    var_counts_across_clauses.get(var, 0) + 1
                )

        if not self.allow_variable_reuse and any(
            count > 2 for count in var_counts_across_clauses.values()
        ):
            return ValidationResult(False, "disallowed_variable_reuse")

        if self.require_shared_variable and not _clauses_are_connected(clauses):
            return ValidationResult(False, "disconnected_pattern")

        # Check repeated-predicate self-joins.
        for head, head_clauses in clauses_by_head.items():
            if len(head_clauses) <= 1:
                continue
            spec = self._resolve_spec(head)
            if not self.allow_self_joins:
                return ValidationResult(False, f"disallowed_self_join:{head}")
            allow_parallel = self.allow_parallel_self_joins and (
                spec.allow_parallel_self_join if spec is not None else True
            )
            if not allow_parallel:
                # Two clauses of the same predicate share an anchor variable and only
                # introduce leaf-only variables at the remaining positions.
                for idx_a in range(len(head_clauses)):
                    for idx_b in range(idx_a + 1, len(head_clauses)):
                        ca = head_clauses[idx_a][1:]
                        cb = head_clauses[idx_b][1:]
                        if len(ca) != len(cb):
                            continue
                        same_positions = [
                            pos
                            for pos, (xa, xb) in enumerate(zip(ca, cb, strict=True))
                            if xa == xb
                        ]
                        diff_vars = [
                            (xa, xb) for xa, xb in zip(ca, cb, strict=True) if xa != xb
                        ]
                        if (
                            same_positions
                            and diff_vars
                            and all(
                                xa.startswith("$")
                                and xb.startswith("$")
                                and var_counts_across_clauses.get(xa, 0) == 1
                                and var_counts_across_clauses.get(xb, 0) == 1
                                for xa, xb in diff_vars
                            )
                        ):
                            return ValidationResult(
                                False, f"invalid_parallel_self_join:{head}"
                            )

        return ValidationResult(True, None)


def evaluate_rare_policy(
    clauses: Sequence[Expression],
    *,
    support: int,
    min_support: int,
    rare_config: RareExplorationConfig,
    seen_predicate_signatures: set[tuple[str, ...]] | None = None,
) -> tuple[bool, str | None, str | None]:
    """Decide whether a low-support candidate satisfies the configured rare policy.

    Returns ``(admitted, exploration_reason, rejection_reason)``.
    """

    if not rare_config.enabled:
        return False, None, "rare_exploration_disabled"
    if support < rare_config.min_rare_support or support >= min_support:
        return False, None, "support_outside_rare_band"

    heads = [
        clause[0]
        for clause in clauses
        if isinstance(clause, tuple) and clause and isinstance(clause[0], str)
    ]
    distinct_preds = len(set(heads))
    clause_count = len(clauses)
    signature = tuple(sorted(heads))

    policy = rare_config.policy
    if policy == "support_band":
        return (
            True,
            f"support_band:support={support}<min_support={min_support}",
            None,
        )

    matched_targets = [
        target
        for target in rare_config.target_predicates
        if any(_clause_predicate_matches(head, target) for head in heads)
    ]

    if policy == "structural_novelty":
        if (
            clause_count >= rare_config.min_clauses
            and distinct_preds >= rare_config.min_distinct_predicates
        ):
            return (
                True,
                f"structural_novelty:clauses={clause_count},"
                f"distinct_predicates={distinct_preds}",
                None,
            )
        return (
            False,
            None,
            f"rare_policy_unmet:structural_novelty"
            f"(clauses={clause_count},distinct={distinct_preds})",
        )

    if policy in ("predicate_focus", "task_relevance"):
        if matched_targets:
            return (
                True,
                f"{policy}:{','.join(sorted(set(matched_targets)))}",
                None,
            )
        return False, None, f"rare_policy_unmet:{policy}"

    if policy == "motif_uniqueness":
        is_unique_sig = (
            seen_predicate_signatures is None
            or signature not in seen_predicate_signatures
        )
        if is_unique_sig and distinct_preds >= rare_config.min_distinct_predicates:
            return (
                True,
                f"motif_uniqueness:distinct_predicates={distinct_preds}",
                None,
            )
        return False, None, "rare_policy_unmet:motif_uniqueness"

    # policy == "combined"
    reasons: list[str] = []
    if (
        clause_count >= rare_config.min_clauses
        and distinct_preds >= rare_config.min_distinct_predicates
    ):
        reasons.append(
            f"structural_novelty(clauses={clause_count},distinct={distinct_preds})"
        )
    if matched_targets:
        reasons.append(f"target_predicates({','.join(sorted(set(matched_targets)))})")
    if reasons:
        return True, f"combined:{';'.join(reasons)}", None
    return False, None, "rare_policy_unmet:combined"


@dataclass(frozen=True, slots=True)
class CandidateOrigin:
    """Discovery metadata attached to one generated or evaluated candidate."""

    pattern: str
    discovery_depth: int
    generator_strategy: str
    generator_history: tuple[str, ...]
    discovery_mode: Literal["frequent", "rare"] = "frequent"
    exploration_reason: str | None = None


@dataclass(frozen=True, slots=True)
class StrategyExpansionResult:
    """Budgeted output of a growth strategy step."""

    candidates: tuple[CandidateOrigin, ...]
    generated: int
    skipped_duplicate: int
    skipped_constraint: int
    skipped_budget: int
    frontier_not_expanded: int
    rejection_counts: dict[str, int]
    stopped_reason: str | None


def _check_loop_interrupt(
    *,
    deadline: float | None,
    cancel_event: threading.Event | None,
    max_memory_mb: int | None,
    rss_fn: Callable[[], float | None] | None,
) -> str | None:
    if cancel_event is not None and cancel_event.is_set():
        return "cancelled"
    if deadline is not None and time.monotonic() >= deadline:
        return "time_budget_exceeded"
    if max_memory_mb is not None and rss_fn is not None:
        rss = rss_fn()
        if rss is not None and rss > max_memory_mb:
            return "memory_budget_exceeded"
    return None


def _fresh_var_map(
    variables: Sequence[str], occupied: set[str], prefix: str = "$__fresh_"
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    fresh_index = 0
    for var in variables:
        candidate = f"{prefix}{fresh_index}"
        while candidate in occupied or candidate in mapping.values():
            fresh_index += 1
            candidate = f"{prefix}{fresh_index}"
        mapping[var] = candidate
        fresh_index += 1
    return mapping


def expand_seed_extension(
    frontier: Sequence[CandidateOrigin],
    seeds: Sequence[str],
    *,
    depth: int,
    schema: GrowthSchema,
    seen_candidates: set[str],
    max_to_generate: int | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    max_memory_mb: int | None = None,
    rss_fn: Callable[[], float | None] | None = None,
) -> StrategyExpansionResult:
    """Strategy A: shared-variable-linked 1-clause seed extension."""

    ordered: list[CandidateOrigin] = []
    local_seen: set[str] = set()
    skipped_duplicate = 0
    skipped_constraint = 0
    skipped_budget = 0
    rejection_counts: dict[str, int] = {}

    parsed_seeds: list[tuple[Expression, tuple[str, ...]]] = []
    for seed in seeds:
        seed_expr = parse_expression(seed)
        seed_vars = expression_variables(seed_expr)
        if seed_vars or not schema.require_shared_variable:
            parsed_seeds.append((seed_expr, seed_vars))

    def record_rejection(reason: str) -> None:
        nonlocal skipped_constraint
        skipped_constraint += 1
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    checks = 0
    for frontier_index, item in enumerate(frontier):
        abort = _check_loop_interrupt(
            deadline=deadline,
            cancel_event=cancel_event,
            max_memory_mb=max_memory_mb,
            rss_fn=rss_fn,
        )
        if abort is not None:
            return StrategyExpansionResult(
                tuple(sorted(ordered, key=lambda c: c.pattern)),
                len(ordered),
                skipped_duplicate,
                skipped_constraint,
                skipped_budget,
                len(frontier) - frontier_index,
                rejection_counts,
                abort,
            )

        parsed = parse_expression(item.pattern)
        clauses = split_conjunction_clauses(parsed)
        frontier_vars = expression_variables(parsed)
        if not frontier_vars and schema.require_shared_variable:
            continue
        clause_set = set(clauses)
        link_choices: tuple[str | None, ...] = (*frontier_vars, None)

        for seed_expr, seed_vars in parsed_seeds:
            for assignment in itertools.product(link_choices, repeat=len(seed_vars)):
                checks += 1
                if checks % 256 == 0:
                    abort = _check_loop_interrupt(
                        deadline=deadline,
                        cancel_event=cancel_event,
                        max_memory_mb=max_memory_mb,
                        rss_fn=rss_fn,
                    )
                    if abort is not None:
                        return StrategyExpansionResult(
                            tuple(sorted(ordered, key=lambda c: c.pattern)),
                            len(ordered),
                            skipped_duplicate,
                            skipped_constraint,
                            skipped_budget,
                            len(frontier) - frontier_index,
                            rejection_counts,
                            abort,
                        )
                if schema.require_shared_variable and not any(
                    choice is not None for choice in assignment
                ):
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
                linked_clause = substitute_variables(seed_expr, mapping)
                if not schema.allow_duplicate_clauses and linked_clause in clause_set:
                    continue
                candidate_clauses = (*clauses, linked_clause)
                validation = schema.validate_clauses(candidate_clauses)
                if not validation.valid:
                    record_rejection(validation.reason or "constraint_rejected")
                    continue
                canonical = canonicalize_clauses(candidate_clauses)
                if canonical in seen_candidates or canonical in local_seen:
                    skipped_duplicate += 1
                    continue
                if max_to_generate is not None and len(ordered) >= max_to_generate:
                    skipped_budget += 1
                    return StrategyExpansionResult(
                        tuple(sorted(ordered, key=lambda c: c.pattern)),
                        len(ordered),
                        skipped_duplicate,
                        skipped_constraint,
                        skipped_budget,
                        len(frontier) - frontier_index,
                        rejection_counts,
                        "candidate_budget_exceeded",
                    )
                local_seen.add(canonical)
                ordered.append(
                    CandidateOrigin(
                        pattern=canonical,
                        discovery_depth=depth,
                        generator_strategy="seed_extension",
                        generator_history=(
                            *item.generator_history,
                            f"seed_extension:depth-{depth}",
                        ),
                        discovery_mode=item.discovery_mode,
                        exploration_reason=item.exploration_reason,
                    )
                )

    return StrategyExpansionResult(
        tuple(sorted(ordered, key=lambda c: c.pattern)),
        len(ordered),
        skipped_duplicate,
        skipped_constraint,
        skipped_budget,
        0,
        rejection_counts,
        None,
    )


def expand_motif_gluing(
    frontier: Sequence[CandidateOrigin],
    motifs: Sequence[str],
    *,
    depth: int,
    schema: GrowthSchema,
    seen_candidates: set[str],
    max_to_generate: int | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    max_memory_mb: int | None = None,
    rss_fn: Callable[[], float | None] | None = None,
) -> StrategyExpansionResult:
    """Strategy B: glue compatible connected motifs via shared variables.

    Unifies at least one variable of ``motif`` with a variable of a frontier
    pattern while renaming all other variables of ``motif`` to fresh names
    that cannot collide with the frontier's variables (preventing variable
    capture). Overlapping identical clauses after unification are merged only
    when doing so produces a strict superset of the frontier pattern.
    """

    ordered: list[CandidateOrigin] = []
    local_seen: set[str] = set()
    skipped_duplicate = 0
    skipped_constraint = 0
    skipped_budget = 0
    rejection_counts: dict[str, int] = {}

    parsed_motifs: list[tuple[tuple[Expression, ...], tuple[str, ...]]] = []
    for motif in motifs:
        expr = parse_expression(motif)
        m_clauses = split_conjunction_clauses(expr)
        m_vars = expression_variables(expr)
        if len(m_clauses) >= 2 and m_vars:
            parsed_motifs.append((m_clauses, m_vars))

    checks = 0
    for frontier_index, item in enumerate(frontier):
        abort = _check_loop_interrupt(
            deadline=deadline,
            cancel_event=cancel_event,
            max_memory_mb=max_memory_mb,
            rss_fn=rss_fn,
        )
        if abort is not None:
            return StrategyExpansionResult(
                tuple(sorted(ordered, key=lambda c: c.pattern)),
                len(ordered),
                skipped_duplicate,
                skipped_constraint,
                skipped_budget,
                len(frontier) - frontier_index,
                rejection_counts,
                abort,
            )

        parsed = parse_expression(item.pattern)
        f_clauses = split_conjunction_clauses(parsed)
        f_vars = expression_variables(parsed)
        if not f_vars:
            continue
        f_var_set = set(f_vars)
        f_clause_set = set(f_clauses)

        for m_clauses, m_vars in parsed_motifs:
            # Unify 1..min(2, len(m_vars)) motif variables with frontier variables
            # to stay scalable while supporting single-anchor and edge-gluing joins.
            max_glued = min(2, len(m_vars))
            for k_glue in range(1, max_glued + 1):
                for m_subset in itertools.combinations(m_vars, k_glue):
                    for f_targets in itertools.product(f_vars, repeat=k_glue):
                        checks += 1
                        if checks % 256 == 0:
                            abort = _check_loop_interrupt(
                                deadline=deadline,
                                cancel_event=cancel_event,
                                max_memory_mb=max_memory_mb,
                                rss_fn=rss_fn,
                            )
                            if abort is not None:
                                return StrategyExpansionResult(
                                    tuple(sorted(ordered, key=lambda c: c.pattern)),
                                    len(ordered),
                                    skipped_duplicate,
                                    skipped_constraint,
                                    skipped_budget,
                                    len(frontier) - frontier_index,
                                    rejection_counts,
                                    abort,
                                )
                        if len(set(f_targets)) != len(f_targets):
                            continue
                        mapping = dict(zip(m_subset, f_targets, strict=True))
                        unmapped = [v for v in m_vars if v not in mapping]
                        mapping.update(
                            _fresh_var_map(unmapped, f_var_set, prefix="$__glue_")
                        )
                        renamed_motif = tuple(
                            substitute_variables(clause, mapping)
                            for clause in m_clauses
                        )
                        # Merge overlapping identical clauses so gluing two motifs
                        # sharing e.g. (Event $v0) yields their connected union.
                        added = [c for c in renamed_motif if c not in f_clause_set]
                        if not added:
                            continue
                        combined = (*f_clauses, *added)
                        validation = schema.validate_clauses(combined)
                        if not validation.valid:
                            reason = validation.reason or "constraint_rejected"
                            skipped_constraint += 1
                            rejection_counts[reason] = (
                                rejection_counts.get(reason, 0) + 1
                            )
                            continue
                        canonical = canonicalize_clauses(combined)
                        if canonical in seen_candidates or canonical in local_seen:
                            skipped_duplicate += 1
                            continue
                        if (
                            max_to_generate is not None
                            and len(ordered) >= max_to_generate
                        ):
                            skipped_budget += 1
                            return StrategyExpansionResult(
                                tuple(sorted(ordered, key=lambda c: c.pattern)),
                                len(ordered),
                                skipped_duplicate,
                                skipped_constraint,
                                skipped_budget,
                                len(frontier) - frontier_index,
                                rejection_counts,
                                "candidate_budget_exceeded",
                            )
                        local_seen.add(canonical)
                        ordered.append(
                            CandidateOrigin(
                                pattern=canonical,
                                discovery_depth=depth,
                                generator_strategy="motif_gluing",
                                generator_history=(
                                    *item.generator_history,
                                    f"motif_gluing:depth-{depth}",
                                ),
                                discovery_mode=item.discovery_mode,
                                exploration_reason=item.exploration_reason,
                            )
                        )

    return StrategyExpansionResult(
        tuple(sorted(ordered, key=lambda c: c.pattern)),
        len(ordered),
        skipped_duplicate,
        skipped_constraint,
        skipped_budget,
        0,
        rejection_counts,
        None,
    )


def expand_bundles(
    frontier: Sequence[CandidateOrigin],
    bundles: Sequence[BundleSpec],
    *,
    depth: int,
    schema: GrowthSchema,
    seen_candidates: set[str],
    max_to_generate: int | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    max_memory_mb: int | None = None,
    rss_fn: Callable[[], float | None] | None = None,
) -> StrategyExpansionResult:
    """Strategy C: expand frontier patterns by attaching compatible clause bundles."""

    ordered: list[CandidateOrigin] = []
    local_seen: set[str] = set()
    skipped_duplicate = 0
    skipped_constraint = 0
    skipped_budget = 0
    rejection_counts: dict[str, int] = {}

    parsed_bundles: list[tuple[BundleSpec, tuple[Expression, ...], tuple[str, ...]]] = (
        []
    )
    for bundle_spec in bundles:
        b_clauses = tuple(parse_expression(raw) for raw in bundle_spec.clauses)
        b_vars = expression_variables((",", *b_clauses))
        if b_vars:
            parsed_bundles.append((bundle_spec, b_clauses, b_vars))

    checks = 0
    for frontier_index, item in enumerate(frontier):
        abort = _check_loop_interrupt(
            deadline=deadline,
            cancel_event=cancel_event,
            max_memory_mb=max_memory_mb,
            rss_fn=rss_fn,
        )
        if abort is not None:
            return StrategyExpansionResult(
                tuple(sorted(ordered, key=lambda c: c.pattern)),
                len(ordered),
                skipped_duplicate,
                skipped_constraint,
                skipped_budget,
                len(frontier) - frontier_index,
                rejection_counts,
                abort,
            )

        parsed = parse_expression(item.pattern)
        f_clauses = split_conjunction_clauses(parsed)
        f_vars = expression_variables(parsed)
        if not f_vars:
            continue
        f_var_set = set(f_vars)
        f_clause_set = set(f_clauses)

        for bundle_spec, b_clauses, b_vars in parsed_bundles:
            # Attach via one shared anchor variable from the bundle to a frontier var;
            # remaining bundle variables remain fresh so the bundle keeps its shape.
            for b_anchor in b_vars:
                for f_target in f_vars:
                    checks += 1
                    if checks % 256 == 0:
                        abort = _check_loop_interrupt(
                            deadline=deadline,
                            cancel_event=cancel_event,
                            max_memory_mb=max_memory_mb,
                            rss_fn=rss_fn,
                        )
                        if abort is not None:
                            return StrategyExpansionResult(
                                tuple(sorted(ordered, key=lambda c: c.pattern)),
                                len(ordered),
                                skipped_duplicate,
                                skipped_constraint,
                                skipped_budget,
                                len(frontier) - frontier_index,
                                rejection_counts,
                                abort,
                            )
                    mapping: dict[str, str] = {b_anchor: f_target}
                    unmapped = [v for v in b_vars if v != b_anchor]
                    mapping.update(
                        _fresh_var_map(unmapped, f_var_set, prefix="$__bundle_")
                    )
                    attached = tuple(
                        substitute_variables(clause, mapping) for clause in b_clauses
                    )
                    if not schema.allow_duplicate_clauses and any(
                        clause in f_clause_set for clause in attached
                    ):
                        skipped_constraint += 1
                        rejection_counts["duplicate_clause"] = (
                            rejection_counts.get("duplicate_clause", 0) + 1
                        )
                        continue
                    combined = (*f_clauses, *attached)
                    validation = schema.validate_clauses(combined)
                    if not validation.valid:
                        reason = validation.reason or "constraint_rejected"
                        skipped_constraint += 1
                        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                        continue
                    canonical = canonicalize_clauses(combined)
                    if canonical in seen_candidates or canonical in local_seen:
                        skipped_duplicate += 1
                        continue
                    if max_to_generate is not None and len(ordered) >= max_to_generate:
                        skipped_budget += 1
                        return StrategyExpansionResult(
                            tuple(sorted(ordered, key=lambda c: c.pattern)),
                            len(ordered),
                            skipped_duplicate,
                            skipped_constraint,
                            skipped_budget,
                            len(frontier) - frontier_index,
                            rejection_counts,
                            "candidate_budget_exceeded",
                        )
                    local_seen.add(canonical)
                    step_depth = item.discovery_depth + bundle_spec.depth_cost
                    ordered.append(
                        CandidateOrigin(
                            pattern=canonical,
                            discovery_depth=step_depth,
                            generator_strategy="bundle_expansion",
                            generator_history=(
                                *item.generator_history,
                                f"bundle_expansion:{bundle_spec.name}:depth-{step_depth}",
                            ),
                            discovery_mode=item.discovery_mode,
                            exploration_reason=item.exploration_reason,
                        )
                    )

    return StrategyExpansionResult(
        tuple(sorted(ordered, key=lambda c: c.pattern)),
        len(ordered),
        skipped_duplicate,
        skipped_constraint,
        skipped_budget,
        0,
        rejection_counts,
        None,
    )


def derive_auto_bundles(patterns: Sequence[str]) -> tuple[BundleSpec, ...]:
    """Derive deterministic 2-clause bundles from connected 2-clause motifs."""

    bundles: list[BundleSpec] = []
    for index, pattern in enumerate(sorted(set(patterns))):
        expr = parse_expression(pattern)
        clauses = split_conjunction_clauses(expr)
        if len(clauses) == 2 and _clauses_are_connected(clauses):
            bundles.append(
                BundleSpec(
                    name=f"auto-{index}",
                    clauses=tuple(render_expression(c) for c in clauses),
                    depth_cost=1,
                )
            )
    return tuple(bundles)


@dataclass(frozen=True, slots=True)
class ProposalValidationReport:
    """Result of validating structured direct proposals."""

    accepted: tuple[CandidateOrigin, ...]
    rejected: tuple[dict[str, str], ...]
    skipped_duplicate: int
    skipped_budget: int
    stopped_reason: str | None


def validate_direct_proposals(
    proposals: Sequence[StructuredPatternProposal],
    *,
    schema: GrowthSchema,
    seen_candidates: set[str],
    max_to_generate: int | None = None,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    max_memory_mb: int | None = None,
    rss_fn: Callable[[], float | None] | None = None,
) -> ProposalValidationReport:
    """Strategy D: validate and canonicalize explicit structured proposals."""

    accepted: list[CandidateOrigin] = []
    rejected: list[dict[str, str]] = []
    local_seen: set[str] = set()
    skipped_duplicate = 0
    skipped_budget = 0

    for proposal in proposals:
        abort = _check_loop_interrupt(
            deadline=deadline,
            cancel_event=cancel_event,
            max_memory_mb=max_memory_mb,
            rss_fn=rss_fn,
        )
        if abort is not None:
            return ProposalValidationReport(
                tuple(accepted),
                tuple(rejected),
                skipped_duplicate,
                skipped_budget,
                abort,
            )

        expr_clauses: tuple[Expression, ...] = tuple(
            tuple(clause) for clause in proposal.clauses
        )
        if not expression_variables((",", *expr_clauses)):
            rejected.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "reason": "no_pattern_variables",
                }
            )
            continue

        validation = schema.validate_clauses(expr_clauses)
        if not validation.valid:
            rejected.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "reason": validation.reason or "constraint_rejected",
                }
            )
            continue

        canonical = (
            canonicalize_pattern(render_expression(expr_clauses[0]))
            if len(expr_clauses) == 1
            else canonicalize_clauses(expr_clauses)
        )
        if canonical in seen_candidates or canonical in local_seen:
            skipped_duplicate += 1
            rejected.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "pattern": canonical,
                    "reason": "canonical_duplicate",
                }
            )
            continue

        if max_to_generate is not None and len(accepted) >= max_to_generate:
            skipped_budget += 1
            rejected.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "pattern": canonical,
                    "reason": "candidate_budget_exceeded",
                }
            )
            return ProposalValidationReport(
                tuple(accepted),
                tuple(rejected),
                skipped_duplicate,
                skipped_budget,
                "candidate_budget_exceeded",
            )

        local_seen.add(canonical)
        accepted.append(
            CandidateOrigin(
                pattern=canonical,
                discovery_depth=0,
                generator_strategy="direct_proposal",
                generator_history=(f"direct_proposal:{proposal.proposal_id}",),
                discovery_mode=proposal.discovery_mode,
                exploration_reason=proposal.exploration_reason,
            )
        )

    return ProposalValidationReport(
        tuple(accepted),
        tuple(rejected),
        skipped_duplicate,
        skipped_budget,
        None,
    )


def config_digest_payload(data: dict[str, object]) -> str:
    """Return a deterministic SHA-256 hex digest for a serialized config dict."""

    encoded = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda value: (
            asdict(value) if hasattr(value, "__dataclass_fields__") else str(value)
        ),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

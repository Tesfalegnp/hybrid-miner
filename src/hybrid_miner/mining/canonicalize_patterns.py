"""Deterministic candidate syntax for PeTTa support records."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypeAlias

_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[()]|[^\s()]+')
Expression: TypeAlias = str | tuple["Expression", ...]


def parse_expression(source: str) -> Expression:
    """Parse one complete PeTTa expression without evaluating it."""

    tokens = _TOKEN.findall(source)
    expression, end = _parse(tokens, 0)
    if end != len(tokens):
        raise ValueError("expected one complete PeTTa expression")
    return expression


def render_expression(expression: Expression) -> str:
    """Render a previously parsed expression deterministically."""

    return _render(expression)


def _parse(tokens: list[str], index: int) -> tuple[Expression, int]:
    if index >= len(tokens):
        raise ValueError("incomplete PeTTa expression")
    token = tokens[index]
    if token == ")":
        raise ValueError("unexpected closing parenthesis")
    if token != "(":
        return token, index + 1
    elements: list[Expression] = []
    index += 1
    while index < len(tokens) and tokens[index] != ")":
        element, index = _parse(tokens, index)
        elements.append(element)
    if index >= len(tokens) or not elements:
        raise ValueError("unclosed or empty PeTTa expression")
    return tuple(elements), index + 1


def _render(expression: Expression) -> str:
    if isinstance(expression, str):
        return expression
    return "(" + " ".join(_render(element) for element in expression) + ")"


def _alpha_normalize_with_map(
    expression: Expression, var_map: dict[str, str]
) -> tuple[str, dict[str, str]]:
    """Render ``expression`` while extending ``var_map`` deterministically."""
    local = dict(var_map)

    def visit(value: Expression) -> str:
        if isinstance(value, tuple):
            return "(" + " ".join(visit(element) for element in value) + ")"
        if value.startswith("$"):
            mapped = local.get(value)
            if mapped is None:
                mapped = f"$v{len(local)}"
                local[value] = mapped
            return mapped
        return value

    return visit(expression), local


def _collect_variables(expression: Expression, out: set[str]) -> None:
    if isinstance(expression, tuple):
        for element in expression:
            _collect_variables(element, out)
    elif expression.startswith("$"):
        out.add(expression)


def _flatten_conjunction(expression: Expression) -> tuple[Expression, ...]:
    """Flatten associative ``(, ...)`` conjunctions into atomic clauses."""

    if not isinstance(expression, tuple) or not expression:
        raise ValueError("pattern must contain a non-empty PeTTa expression")
    if expression[0] != ",":
        return (expression,)
    if len(expression) < 2:
        raise ValueError("conjunction pattern must contain at least one clause")
    clauses: list[Expression] = []
    for item in expression[1:]:
        clauses.extend(_flatten_conjunction(item))
    return tuple(clauses)


def canonicalize_clauses(clauses: Sequence[Expression]) -> str:
    """Return the exact lexicographically minimal canonical conjunction string.

    Scope and complexity:
    - Normalizes variable names (alpha-equivalence) and commutative clause order
      over flat or nested ``(, ...)`` conjunctions.
    - Uses prefix-monotonic branch-and-bound over alpha-normalized clause
      extensions with exact duplicate-clause and private-variable symmetry
      pruning.
    - Scales cleanly beyond 6 clauses on typical chains, stars, and sparse
      graphs; worst-case branching remains exponential on highly symmetric
      dense structures with many intertwined unmapped variables.
    """

    flattened: list[Expression] = []
    for clause in clauses:
        flattened.extend(_flatten_conjunction(clause))
    clauses = flattened

    count = len(clauses)
    if count == 0:
        raise ValueError("unsupported conjunction size")
    if count == 1:
        rendered, _ = _alpha_normalize_with_map(clauses[0], {})
        return f"(, {rendered})"

    clause_vars: list[frozenset[str]] = []
    for clause in clauses:
        found: set[str] = set()
        _collect_variables(clause, found)
        clause_vars.append(frozenset(found))

    best: list[str] | None = None

    def search(
        remaining: list[int],
        var_map: dict[str, str],
        chosen: list[str],
        tied_prefix: bool,
    ) -> None:
        nonlocal best
        step = len(chosen)
        if not remaining:
            if best is None or chosen < best:
                best = list(chosen)
            return

        candidates: list[tuple[str, int, dict[str, str]]] = []
        min_rendered: str | None = None
        for idx in remaining:
            rendered, next_map = _alpha_normalize_with_map(clauses[idx], var_map)
            if min_rendered is None or rendered < min_rendered:
                min_rendered = rendered
            candidates.append((rendered, idx, next_map))

        assert min_rendered is not None
        if tied_prefix and best is not None and min_rendered > best[step]:
            return

        tied = [
            (idx, next_map)
            for rendered, idx, next_map in candidates
            if rendered == min_rendered
        ]
        if len(tied) == 1:
            idx, next_map = tied[0]
            chosen.append(min_rendered)
            next_tied = tied_prefix and (
                best is not None and min_rendered == best[step]
            )
            search(
                [item for item in remaining if item != idx],
                next_map,
                chosen,
                next_tied,
            )
            chosen.pop()
            return

        remaining_var_counts: dict[str, int] = {}
        for idx in remaining:
            for variable in clause_vars[idx]:
                if variable not in var_map:
                    remaining_var_counts[variable] = (
                        remaining_var_counts.get(variable, 0) + 1
                    )

        seen_exact: set[Expression] = set()
        seen_private = False
        for idx, next_map in tied:
            if tied_prefix and best is not None and min_rendered > best[step]:
                return
            clause = clauses[idx]
            if clause in seen_exact:
                continue
            seen_exact.add(clause)
            unmapped = clause_vars[idx] - var_map.keys()
            if all(remaining_var_counts[variable] == 1 for variable in unmapped):
                if seen_private:
                    continue
                seen_private = True
            next_tied = tied_prefix and (
                best is not None and min_rendered == best[step]
            )
            chosen.append(min_rendered)
            search(
                [item for item in remaining if item != idx],
                next_map,
                chosen,
                next_tied,
            )
            chosen.pop()

    search(list(range(count)), {}, [], True)
    assert best is not None
    return "(, " + " ".join(best) + ")"


def canonicalize_pattern(pattern: str) -> str:
    """Normalize variable names and commutative (flat or nested) conjunction order."""

    tokens = _TOKEN.findall(pattern)
    expression, end = _parse(tokens, 0)
    if end != len(tokens) or not isinstance(expression, tuple):
        raise ValueError("pattern must contain one PeTTa expression")
    if expression[0] != ",":
        rendered, _ = _alpha_normalize_with_map(expression, {})
        return rendered
    return canonicalize_clauses(_flatten_conjunction(expression))

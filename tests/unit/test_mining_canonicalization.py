"""Canonical forms for candidate patterns returned by PeTTa."""

import random

import pytest

from hybrid_miner.mining.canonicalize_patterns import (
    canonicalize_clauses,
    canonicalize_pattern,
    parse_expression,
)


def test_alpha_normalizes_variables_and_conjunction_order() -> None:
    first = "(, (Event@upper-v1 $_123) (Agent@upper-v1 $_123 $_456))"
    reordered = "(, (Agent@upper-v1 $_77 $_88) (Event@upper-v1 $_77))"

    assert canonicalize_pattern(first) == canonicalize_pattern(reordered)
    assert canonicalize_pattern(first) == (
        "(, (Agent@upper-v1 $v0 $v1) (Event@upper-v1 $v0))"
    )


def test_preserves_distinct_variable_equalities() -> None:
    shared = "(, (Agent@upper-v1 $_1 $_2) (Agent@upper-v1 $_1 $_3))"
    separate = "(, (Agent@upper-v1 $_1 $_2) (Agent@upper-v1 $_3 $_2))"

    assert canonicalize_pattern(shared) != canonicalize_pattern(separate)


def test_preserves_repeated_variables_within_and_across_clauses() -> None:
    first = "(, (SelfLoop@v1 $a $a) (Edge@v1 $a $b) (Edge@v1 $b $b))"
    reordered = "(, (Edge@v1 $y $y) (SelfLoop@v1 $x $x) (Edge@v1 $x $y))"
    different = "(, (SelfLoop@v1 $a $b) (Edge@v1 $a $b) (Edge@v1 $b $b))"

    assert canonicalize_pattern(first) == canonicalize_pattern(reordered)
    assert canonicalize_pattern(first) != canonicalize_pattern(different)


def test_shared_variables_across_multiple_clauses() -> None:
    p1 = (
        "(, (Agent@v1 $e $a) (Theme@v1 $e $t) "
        "(Owner@v1 $a $t) (Event@v1 $e) (Item@v1 $t))"
    )
    p2 = (
        "(, (Item@v1 $z) (Event@v1 $x) "
        "(Owner@v1 $y $z) (Theme@v1 $x $z) (Agent@v1 $x $y))"
    )
    different = (
        "(, (Item@v1 $z) (Event@v1 $x) "
        "(Owner@v1 $z $y) (Theme@v1 $x $z) (Agent@v1 $x $y))"
    )

    assert canonicalize_pattern(p1) == canonicalize_pattern(p2)
    assert canonicalize_pattern(p1) != canonicalize_pattern(different)


def test_canonicalizes_more_than_six_clauses_deterministically() -> None:
    clauses = [
        "(Event@v1 $e)",
        "(Agent@v1 $e $a)",
        "(Person@v1 $a)",
        "(Theme@v1 $e $t)",
        "(Item@v1 $t)",
        "(Owner@v1 $a $t)",
        "(LocatedIn@v1 $e $loc)",
        "(Place@v1 $loc)",
        "(Time@v1 $e $day)",
    ]
    pattern = "(, " + " ".join(clauses) + ")"
    expected = canonicalize_pattern(pattern)

    rng = random.Random(2026)
    for _ in range(5):
        permuted = list(clauses)
        rng.shuffle(permuted)
        renamed = (
            "(, " + " ".join(permuted) + ")"
        ).replace("$e", "$x9").replace("$a", "$x3").replace("$loc", "$x11")
        assert canonicalize_pattern(renamed) == expected

    # Symmetric 10-clause chain and 12-clause star also scale and stay invariant.
    chain = [f"(Link@v1 $n{i} $n{i + 1})" for i in range(10)]
    chain_renamed = [f"(Link@v1 $m{10 - i} $m{9 - i})" for i in range(10)]
    chain_flipped = [*chain[:-1], "(Link@v1 $n10 $n9)"]
    chain_canon = canonicalize_pattern("(, " + " ".join(chain) + ")")
    assert chain_canon == canonicalize_pattern("(, " + " ".join(reversed(chain)) + ")")
    assert chain_canon == canonicalize_pattern("(, " + " ".join(chain_renamed) + ")")
    assert chain_canon != canonicalize_pattern("(, " + " ".join(chain_flipped) + ")")

    star = [f"(Rel@v1 $hub $leaf{i})" for i in range(12)]
    star_shuffled = list(star)
    rng.shuffle(star_shuffled)
    assert canonicalize_pattern("(, " + " ".join(star) + ")") == canonicalize_pattern(
        "(, " + " ".join(star_shuffled) + ")"
    )

    parsed_clauses = [parse_expression(c) for c in clauses]
    assert canonicalize_clauses(parsed_clauses) == expected


def test_preserves_ontology_version_in_pattern_identity() -> None:
    v1 = "(Agent@upper-v1 $event $entity)"
    v2 = "(Agent@upper-v2 $event $entity)"

    assert canonicalize_pattern(v1) != canonicalize_pattern(v2)


@pytest.mark.parametrize(
    "pattern", ["", "(Event@upper-v1 $x", "Event@upper-v1", "(, )"]
)
def test_rejects_incomplete_patterns(pattern: str) -> None:
    with pytest.raises(ValueError):
        canonicalize_pattern(pattern)

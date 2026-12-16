"""Unit tests for Stage 1 growth strategies, constraints, rare policy, and budgets."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from hybrid_miner.mining import petta_runner
from hybrid_miner.mining.__main__ import main as mining_cli_main
from hybrid_miner.mining.canonicalize_patterns import parse_expression
from hybrid_miner.mining.pattern_growth import (
    BundleSpec,
    CandidateOrigin,
    GrowthSchema,
    PredicateSpec,
    RareExplorationConfig,
    StructuredPatternProposal,
    evaluate_rare_policy,
    expand_bundles,
    expand_motif_gluing,
    validate_direct_proposals,
)
from hybrid_miner.mining.petta_runner import (
    DiscoveryConfig,
    _run_petta_script,
    mine_support,
    write_support_jsonl,
)


def _stub_runtime_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text("(Event e1)\n(Event e2)\n", encoding="utf-8")
    petta = tmp_path / "petta"
    (petta / "src").mkdir(parents=True)
    (petta / "src" / "main.pl").write_text("% stub\n", encoding="utf-8")
    miner = tmp_path / "miner"
    (miner / "experiments" / "pattern-miner").mkdir(parents=True)
    (miner / "experiments" / "pattern-miner" / "pattern-miner.metta").write_text(
        "; stub\n", encoding="utf-8"
    )
    return atoms, petta, miner


def test_discovery_config_rejects_invalid_growth_and_rare_settings() -> None:
    with pytest.raises(ValueError, match="strategies must contain"):
        DiscoveryConfig(strategies=())
    with pytest.raises(ValueError, match="strategies cannot contain duplicates"):
        DiscoveryConfig(strategies=("seed_extension", "seed_extension"))
    with pytest.raises(ValueError, match="unsupported growth strategies"):
        DiscoveryConfig(strategies=("unknown_strategy",))
    with pytest.raises(ValueError, match="max_pattern_size"):
        DiscoveryConfig(max_pattern_size=0)
    with pytest.raises(ValueError, match="allowed_predicates"):
        DiscoveryConfig(allowed_predicates=())
    with pytest.raises(ValueError, match="unknown_type_policy"):
        DiscoveryConfig(unknown_type_policy="guess")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_rare_support cannot exceed"):
        DiscoveryConfig(
            min_support=2,
            rare_exploration=RareExplorationConfig(enabled=True, min_rare_support=3),
        )
    with pytest.raises(ValueError, match="target_predicates"):
        RareExplorationConfig(enabled=True, policy="predicate_focus")


def test_growth_schema_validates_types_unknown_policy_and_self_joins() -> None:
    specs = (
        PredicateSpec("Event", (("Event",),)),
        PredicateSpec("Agent", (("Event",), ("Entity",))),
        PredicateSpec("Theme", (("Event",), ("Item",))),
        PredicateSpec("Link", (("Entity",), ("Entity",))),
        PredicateSpec("UniqueTag", (("Entity",),), allow_self_join=False),
    )
    schema_allow = GrowthSchema(predicate_specs=specs, unknown_type_policy="allow")
    schema_reject = GrowthSchema(predicate_specs=specs, unknown_type_policy="reject")
    schema_strict_sj = GrowthSchema(
        predicate_specs=specs,
        allow_parallel_self_joins=False,
    )

    # Valid typed join.
    assert schema_allow.validate_clauses(
        (parse_expression("(Agent $e $a)"), parse_expression("(Theme $e $i)"))
    ).valid

    # Invalid typed join: $x cannot be both Entity and Event.
    bad_join = schema_allow.validate_clauses(
        (parse_expression("(Agent $e $x)"), parse_expression("(Theme $x $i)"))
    )
    assert not bad_join.valid
    assert bad_join.reason == "type_incompatible:$x"

    # Unknown predicate behavior depends on unknown_type_policy.
    unknown_clauses = (parse_expression("(Custom $a)"),)
    assert schema_allow.validate_clauses(unknown_clauses).valid
    bad_unknown = schema_reject.validate_clauses(unknown_clauses)
    assert not bad_unknown.valid
    assert bad_unknown.reason == "unknown_predicate:Custom"

    # Valid repeated-predicate chain join (distinct-fact semantics).
    assert schema_strict_sj.validate_clauses(
        (parse_expression("(Link $a $b)"), parse_expression("(Link $b $c)"))
    ).valid

    # Invalid parallel self-join (shared anchor + dangling leaves) when disallowed.
    bad_parallel = schema_strict_sj.validate_clauses(
        (parse_expression("(Agent $e $a1)"), parse_expression("(Agent $e $a2)"))
    )
    assert not bad_parallel.valid
    assert bad_parallel.reason == "invalid_parallel_self_join:Agent"

    # Invalid type-incompatible self-join: $x cannot be Entity and Event.
    bad_self_type = schema_allow.validate_clauses(
        (parse_expression("(Agent $e $x)"), parse_expression("(Agent $x $y)"))
    )
    assert not bad_self_type.valid
    assert bad_self_type.reason == "type_incompatible:$x"

    # Predicate-level self-join ban.
    bad_unique = schema_allow.validate_clauses(
        (parse_expression("(UniqueTag $a)"), parse_expression("(UniqueTag $b)"))
    )
    assert not bad_unique.valid
    assert bad_unique.reason in {
        "disconnected_pattern",
        "disallowed_self_join:UniqueTag",
    }

    # Disconnected structure rejected.
    bad_disc = schema_allow.validate_clauses(
        (parse_expression("(Event $e)"), parse_expression("(Link $a $b)"))
    )
    assert not bad_disc.valid
    assert bad_disc.reason == "disconnected_pattern"


def test_motif_gluing_avoids_variable_capture_and_merges_overlap() -> None:
    specs = (
        PredicateSpec("Event", (("Event",),)),
        PredicateSpec("Agent", (("Event",), ("Entity",))),
        PredicateSpec("Theme", (("Event",), ("Item",))),
    )
    schema = GrowthSchema(predicate_specs=specs)
    frontier = [
        CandidateOrigin(
            pattern="(, (Agent $v0 $v1) (Event $v0))",
            discovery_depth=0,
            generator_strategy="seed_extension",
            generator_history=("hyperon-miner:depth-zero",),
        )
    ]
    motifs = [
        "(, (Event $v0) (Theme $v0 $v1))",
        "(, (Agent $v0 $v1) (Event $v0))",
    ]
    glued = expand_motif_gluing(
        frontier, motifs, depth=1, schema=schema, seen_candidates=set()
    )
    patterns = {c.pattern for c in glued.candidates}
    assert "(, (Agent $v0 $v1) (Event $v0) (Theme $v0 $v2))" in patterns
    # Gluing $v1 of Theme with $v0 of Agent/Event is blocked by type incompatibility!
    assert all(
        "(Theme $v2 $v0)" not in p and "(Theme $v2 $v1)" not in p for p in patterns
    )
    assert all(c.discovery_depth == 1 for c in glued.candidates)
    assert all(c.generator_strategy == "motif_gluing" for c in glued.candidates)


def test_bundle_expansion_respects_depth_cost_and_connectivity() -> None:
    specs = (
        PredicateSpec("Event", (("Event",),)),
        PredicateSpec("Agent", (("Event",), ("Entity",))),
        PredicateSpec("Theme", (("Event",), ("Item",))),
        PredicateSpec("Item", (("Item",),)),
    )
    schema = GrowthSchema(predicate_specs=specs)
    frontier = [
        CandidateOrigin(
            pattern="(, (Agent $v0 $v1) (Event $v0))",
            discovery_depth=0,
            generator_strategy="seed_extension",
            generator_history=("hyperon-miner:depth-zero",),
        )
    ]
    bundle = BundleSpec(
        name="theme-item",
        clauses=("(Theme $e $i)", "(Item $i)"),
        depth_cost=1,
    )
    expanded = expand_bundles(
        frontier, [bundle], depth=1, schema=schema, seen_candidates=set()
    )
    assert [c.pattern for c in expanded.candidates] == [
        "(, (Agent $v0 $v1) (Event $v0) (Item $v2) (Theme $v0 $v2))"
    ]
    origin = expanded.candidates[0]
    # 4-clause pattern discovered in 1 bundle step has discovery_depth=1, not 2.
    assert origin.discovery_depth == 1
    assert origin.generator_strategy == "bundle_expansion"
    assert origin.generator_history == (
        "hyperon-miner:depth-zero",
        "bundle_expansion:theme-item:depth-1",
    )


def test_direct_proposal_validation_records_explicit_rejections() -> None:
    specs = (
        PredicateSpec("Buyer", (("Buyer",),)),
        PredicateSpec("Product", (("Product",),)),
        PredicateSpec("Purchased", (("Buyer",), ("Product",))),
    )
    schema = GrowthSchema(
        predicate_specs=specs, unknown_type_policy="reject", max_pattern_size=3
    )
    proposals = (
        StructuredPatternProposal(
            proposal_id="valid-purchase",
            clauses=(
                ("Buyer", "$b"),
                ("Purchased", "$b", "$p"),
                ("Product", "$p"),
            ),
        ),
        StructuredPatternProposal(
            proposal_id="dup-equivalent",
            clauses=(
                ("Product", "$x"),
                ("Purchased", "$y", "$x"),
                ("Buyer", "$y"),
            ),
        ),
        StructuredPatternProposal(
            proposal_id="bad-arity",
            clauses=(("Buyer", "$b", "$extra"),),
        ),
        StructuredPatternProposal(
            proposal_id="bad-type",
            clauses=(("Buyer", "$x"), ("Product", "$x")),
        ),
        StructuredPatternProposal(
            proposal_id="disconnected",
            clauses=(("Buyer", "$x"), ("Product", "$y")),
        ),
        StructuredPatternProposal(
            proposal_id="unknown-pred",
            clauses=(("Mystery", "$x"),),
        ),
    )
    report = validate_direct_proposals(proposals, schema=schema, seen_candidates=set())
    assert [c.pattern for c in report.accepted] == [
        "(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))"
    ]
    assert report.accepted[0].discovery_depth == 0
    assert report.accepted[0].generator_history == ("direct_proposal:valid-purchase",)
    reasons = {row["proposal_id"]: row["reason"] for row in report.rejected}
    assert reasons["dup-equivalent"] == "canonical_duplicate"
    assert reasons["bad-arity"] == "invalid_arity:Buyer"
    assert reasons["bad-type"] == "type_incompatible:$x"
    assert reasons["disconnected"] == "disconnected_pattern"
    assert reasons["unknown-pred"] == "unknown_predicate:Mystery"


def test_rare_exploration_policy_and_disabled_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "pattern-miner &res" in script:
            is_rare = " 1 0 none" in script
            lines = [
                "(SeedPattern (A $_1) 2)",
                "(SeedPattern (B $_2) 2)",
                "(supportOf (, (A $_10) (B $_10)) 2)",
            ]
            if is_rare:
                lines.append("(SeedPattern (RareTag $_3) 1)")
                lines.append("(supportOf (, (A $_11) (RareTag $_11)) 1)")
            return 0, "\n".join(lines), "", None
        out = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            count = 1 if "RareTag" in pattern else 0
            out.append(f"(CandidateSupport {index} {count})")
        return 0, "\n".join(out), "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)

    ordinary = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        min_support=2,
        max_depth=1,
    )
    disabled = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        config=DiscoveryConfig(
            min_support=2,
            max_depth=1,
            rare_exploration=RareExplorationConfig(enabled=False, min_rare_support=1),
        ),
    )
    assert ordinary.records == disabled.records
    assert all("RareTag" not in r.pattern for r in ordinary.records)

    rare_run = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        config=DiscoveryConfig(
            min_support=2,
            max_depth=1,
            rare_exploration=RareExplorationConfig(
                enabled=True,
                min_rare_support=1,
                policy="structural_novelty",
                min_clauses=3,
                min_distinct_predicates=2,
                max_rare_candidates=4,
            ),
        ),
    )
    by_pat = {r.pattern: r for r in rare_run.records}
    assert "(, (A $v0) (B $v0))" in by_pat
    assert by_pat["(, (A $v0) (B $v0))"].discovery_mode == "frequent"
    assert "(, (A $v0) (B $v0) (RareTag $v0))" in by_pat
    rare_rec = by_pat["(, (A $v0) (B $v0) (RareTag $v0))"]
    assert rare_rec.discovery_mode == "rare"
    assert rare_rec.support == 1
    assert rare_rec.exploration_reason is not None
    assert "structural_novelty" in rare_rec.exploration_reason
    # 2-clause rare depth-0 pattern did not meet min_clauses=3 so was NOT accepted!
    assert "(, (A $v0) (RareTag $v0))" not in by_pat
    assert rare_run.summary is not None
    assert rare_run.summary.rare_candidates_accepted == 1
    assert rare_run.summary.rare_candidates_rejected >= 1

    support_file = tmp_path / "support.jsonl"
    write_support_jsonl(rare_run, support_file)
    rows = [
        json.loads(line)
        for line in support_file.read_text(encoding="utf-8").splitlines()
    ]
    rare_row = next(r for r in rows if r["discovery_mode"] == "rare")
    assert rare_row["effective_min_support"] == 1
    assert rare_row["config_digest"] == rare_run.config_digest


def test_evaluate_rare_policy_variants() -> None:
    clauses2 = (parse_expression("(A $v0)"), parse_expression("(Rare $v0)"))
    clauses3 = (
        parse_expression("(A $v0)"),
        parse_expression("(B $v0)"),
        parse_expression("(Rare $v0)"),
    )
    ok, reason, err = evaluate_rare_policy(
        clauses2,
        support=1,
        min_support=2,
        rare_config=RareExplorationConfig(
            enabled=True, policy="predicate_focus", target_predicates=("Rare",)
        ),
    )
    assert ok and reason == "predicate_focus:Rare" and err is None

    ok2, _, err2 = evaluate_rare_policy(
        clauses2,
        support=1,
        min_support=2,
        rare_config=RareExplorationConfig(
            enabled=True, policy="structural_novelty", min_clauses=3
        ),
    )
    assert not ok2 and err2 is not None and "structural_novelty" in err2

    ok3, reason3, _ = evaluate_rare_policy(
        clauses3,
        support=1,
        min_support=2,
        rare_config=RareExplorationConfig(
            enabled=True, policy="motif_uniqueness", min_distinct_predicates=2
        ),
        seen_predicate_signatures={("A", "B")},
    )
    assert ok3 and reason3 is not None and "motif_uniqueness" in reason3


def test_seed_extension_and_deduplication_across_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    evaluated_batches: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "pattern-miner &res" in script:
            return (
                0,
                "\n".join(
                    [
                        "(SeedPattern (Event $_1) 2)",
                        "(SeedPattern (Agent $_1 $_2) 2)",
                        "(SeedPattern (Theme $_1 $_2) 2)",
                        "(supportOf (, (Agent $_3 $_4) (Event $_3)) 2)",
                        "(supportOf (, (Event $_5) (Theme $_5 $_6)) 2)",
                    ]
                ),
                "",
                None,
            )
        batch: list[str] = []
        out: list[str] = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            batch.append(pattern)
            out.append(f"(CandidateSupport {index} 2)")
        evaluated_batches.append(batch)
        return 0, "\n".join(out), "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)

    run = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        config=DiscoveryConfig(
            min_support=2,
            max_depth=1,
            strategies=("seed_extension", "motif_gluing", "bundle_expansion"),
        ),
    )
    all_evals = [pat for batch in evaluated_batches for pat in batch]
    # No candidate evaluated twice even when multiple strategies produce it!
    assert len(all_evals) == len(set(all_evals))
    assert run.summary is not None
    assert run.summary.candidates_skipped_duplicate > 0
    assert set(run.summary.strategies_used) == {
        "seed_extension",
        "motif_gluing",
        "bundle_expansion",
    }


def test_process_tree_memory_and_child_cleanup(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "data = bytearray(48 * 1024 * 1024)\n"
        "time.sleep(60)\n"
    )
    terminated = [0]
    peak: list[float] = []
    t0 = time.monotonic()
    _, _, _, aborted = _run_petta_script(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        timeout_seconds=20,
        max_memory_mb=16,
        peak_rss_holder=peak,
        terminated_counter=terminated,
    )
    assert aborted == "memory_budget_exceeded"
    assert time.monotonic() - t0 < 5.0
    assert terminated[0] >= 1
    assert peak and peak[0] > 16.0
    if pid_file.is_file():
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        time.sleep(0.05)
        with pytest.raises(ProcessLookupError):
            os.kill(grandchild_pid, 0)


def test_cli_accepts_proposals_and_rare_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "CandidateSupport" in script:
            return 0, "(CandidateSupport 0 1)", "", None
        return 0, "", "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)
    proposals_file = tmp_path / "proposals.json"
    proposals_file.write_text(
        json.dumps(
            [
                {
                    "proposal_id": "p1",
                    "clauses": [["Event", "$e"], ["Theme", "$e", "$i"]],
                    "discovery_mode": "rare",
                    "exploration_reason": "task_relevance:Theme",
                }
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "support.jsonl"
    summary_out = tmp_path / "summary.json"
    code = mining_cli_main(
        [
            "--atoms",
            str(atoms),
            "--petta-root",
            str(petta),
            "--miner-root",
            str(miner),
            "--output",
            str(out),
            "--strategies",
            "direct_proposal",
            "--proposals-json",
            str(proposals_file),
            "--rare-explore",
            "--rare-min-support",
            "1",
            "--rare-policy",
            "task_relevance",
            "--rare-target-predicates",
            "Theme",
            "--summary-output",
            str(summary_out),
        ]
    )
    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["generator_strategy"] == "direct_proposal"
    assert rows[0]["discovery_mode"] == "rare"
    assert rows[0]["exploration_reason"] == "task_relevance:Theme"

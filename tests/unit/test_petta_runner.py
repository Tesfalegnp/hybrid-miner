"""The raw graph interface remains independent of extraction contracts."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hybrid_miner.mining import petta_runner
from hybrid_miner.mining.__main__ import main as mining_cli_main
from hybrid_miner.mining.petta_runner import (
    DiscoveryConfig,
    _expand_frontier,
    _run_petta_script,
    _runner_source,
    mine_support,
    write_discovery_summary,
)


def test_raw_graph_import_does_not_require_semantic_ingestion() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules['hybrid_miner.contracts'] = None; "
            "sys.modules['hybrid_miner.ontology'] = None; "
            "sys.modules['hybrid_miner.ingestion'] = None; "
            "from hybrid_miner.mining.__main__ import main; "
            "main(['--help'])",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "No ontology bundle" in " ".join(result.stdout.split())
    assert "--bundle" not in result.stdout


def test_raw_runner_preserves_pinned_expansion_baseline() -> None:
    source = _runner_source(Path("miner"), Path("graph.metta"), 2)
    assert "!(import! &db graph.metta)" in source
    assert "!(pattern-miner &res &db $x 2 0 none none none True)" in source
    assert "SeedPattern" not in source
    assert "!(get-atoms &res)" in source


def test_expand_frontier_links_variables_and_avoids_duplicate_clauses() -> None:
    frontier = ("(, (Agent@v1 $v0 $v1) (Event@v1 $v0))",)
    seeds = ("(Event@v1 $v0)", "(Theme@v1 $v0 $v1)", "(Constant@v1 c)")

    expanded = _expand_frontier(frontier, seeds)

    # Disconnected and duplicate-clause forms are excluded.
    assert "(, (Agent@v1 $v0 $v1) (Event@v1 $v0) (Event@v1 $v0))" not in expanded
    assert "(, (Agent@v1 $v0 $v1) (Constant@v1 c) (Event@v1 $v0))" not in expanded
    assert "(, (Agent@v1 $v0 $v1) (Event@v1 $v0) (Theme@v1 $v0 $v2))" in expanded
    assert "(, (Agent@v1 $v0 $v1) (Event@v1 $v0) (Theme@v1 $v2 $v0))" in expanded
    assert "(, (Agent@v1 $v0 $v1) (Event@v1 $v0) (Theme@v1 $v0 $v1))" in expanded
    assert expanded == tuple(sorted(expanded))


@pytest.mark.parametrize("invalid_depth", [-1, True])
def test_mine_support_rejects_invalid_max_depth(tmp_path: Path, invalid_depth) -> None:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text("(A x)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative integer"):
        mine_support(
            atoms_path=atoms,
            petta_root=tmp_path,
            miner_root=tmp_path,
            max_depth=invalid_depth,
        )


def test_mine_support_depths_zero_to_three_cumulative_and_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text("(A x1)\n(A x2)\n", encoding="utf-8")
    petta = tmp_path / "petta"
    (petta / "src").mkdir(parents=True)
    (petta / "src" / "main.pl").write_text("% stub\n", encoding="utf-8")
    miner = tmp_path / "miner"
    (miner / "experiments" / "pattern-miner").mkdir(parents=True)
    (miner / "experiments" / "pattern-miner" / "pattern-miner.metta").write_text(
        "; stub\n", encoding="utf-8"
    )
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    supported_patterns = {
        "(, (A $v0) (B $v0))": 2,
        "(, (A $v0) (B $v0) (C $v0))": 2,
        "(, (A $v0) (B $v0) (C $v0) (D $v0))": 2,
        "(, (A $v0) (B $v0) (C $v0) (D $v0) (E $v0))": 2,
    }
    calls: list[str] = []

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        calls.append(script)
        if "pattern-miner &res" in script:
            lines = [
                "(SeedPattern (A $_1) 2)",
                "(SeedPattern (B $_2) 2)",
                "(SeedPattern (C $_3) 2)",
                "(SeedPattern (D $_4) 2)",
                "(SeedPattern (E $_5) 2)",
                "(supportOf (, (A $_10) (B $_10)) 2)",
            ]
            return 0, "\n".join(lines), "", None
        out: list[str] = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            prefix, rest = line.split("(match &db ", 1)
            del prefix
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            count = supported_patterns.get(pattern, 0)
            out.append(f"(CandidateSupport {index} {count})")
        return 0, "\n".join(out), "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)

    run0 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=0
    )
    assert len(calls) == 1
    assert "SeedPattern" not in calls[0]
    assert {r.pattern for r in run0.records} == {"(, (A $v0) (B $v0))"}
    assert run0.summary is not None
    assert run0.summary.completed is True
    assert run0.summary.stopped_reason == "completed"

    run1 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=1
    )
    run2 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=2
    )
    run3 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=3
    )
    run3_repeat = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=3
    )

    p0 = {r.pattern for r in run0.records}
    p1 = {r.pattern for r in run1.records}
    p2 = {r.pattern for r in run2.records}
    p3 = {r.pattern for r in run3.records}
    assert p0 < p1 < p2 < p3
    assert p3 == set(supported_patterns)
    assert run3.records == run3_repeat.records


def test_mine_support_supports_more_than_six_clauses_without_duplicate_evals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text("(P0 x1)\n(P0 x2)\n", encoding="utf-8")
    petta = tmp_path / "petta"
    (petta / "src").mkdir(parents=True)
    (petta / "src" / "main.pl").write_text("% stub\n", encoding="utf-8")
    miner = tmp_path / "miner"
    (miner / "experiments" / "pattern-miner").mkdir(parents=True)
    (miner / "experiments" / "pattern-miner" / "pattern-miner.metta").write_text(
        "; stub\n", encoding="utf-8"
    )
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    target_chain = [
        "(, " + " ".join(f"(P{i} $v0)" for i in range(k)) + ")" for k in range(2, 8)
    ]
    supported = {p: 2 for p in target_chain}
    evaluated: list[str] = []

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "pattern-miner &res" in script:
            lines = [f"(SeedPattern (P{i} $_1) 2)" for i in range(7)]
            lines.append("(supportOf (, (P0 $_9) (P1 $_9)) 2)")
            return 0, "\n".join(lines), "", None
        out: list[str] = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            evaluated.append(pattern)
            out.append(f"(CandidateSupport {index} {supported.get(pattern, 0)})")
        return 0, "\n".join(out), "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)

    run5 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=5
    )
    assert len(evaluated) == len(set(evaluated))
    assert target_chain[-1] in {r.pattern for r in run5.records}


def _stub_runtime_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text("(A x1)\n(A x2)\n", encoding="utf-8")
    petta = tmp_path / "petta"
    (petta / "src").mkdir(parents=True)
    (petta / "src" / "main.pl").write_text("% stub\n", encoding="utf-8")
    miner = tmp_path / "miner"
    (miner / "experiments" / "pattern-miner").mkdir(parents=True)
    (miner / "experiments" / "pattern-miner" / "pattern-miner.metta").write_text(
        "; stub\n", encoding="utf-8"
    )
    return atoms, petta, miner


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_support": 0}, "min_support"),
        ({"min_support": True}, "min_support"),
        ({"max_depth": -1}, "max_depth"),
        ({"max_depth": True}, "max_depth"),
        ({"max_candidates": 0}, "max_candidates"),
        ({"max_candidates": True}, "max_candidates"),
        ({"time_budget_seconds": 0.0}, "time_budget_seconds"),
        ({"time_budget_seconds": float("nan")}, "time_budget_seconds"),
        ({"time_budget_seconds": float("inf")}, "time_budget_seconds"),
        ({"time_budget_seconds": True}, "time_budget_seconds"),
        ({"max_memory_mb": 0}, "max_memory_mb"),
        ({"max_memory_mb": True}, "max_memory_mb"),
    ],
)
def test_discovery_config_validation(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        DiscoveryConfig(**kwargs)


def test_mine_support_empty_input_records_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    atoms.write_text("; comment only\n\n", encoding="utf-8")
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    def unexpected_subprocess(*_args, **_kwargs):
        raise AssertionError("PeTTa subprocess must not start on empty input")

    monkeypatch.setattr(petta_runner, "_run_petta_script", unexpected_subprocess)
    run = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=3
    )
    assert run.records == ()
    assert run.summary is not None
    assert run.summary.completed is True
    assert run.summary.stopped_reason == "empty_input"


def test_mine_support_enforces_candidate_budget_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "pattern-miner &res" in script:
            lines = [f"(SeedPattern (P{i} $_1) 2)" for i in range(10)]
            lines.extend(
                [
                    "(supportOf (, (P0 $_2) (P1 $_2)) 2)",
                    "(supportOf (, (P0 $_3) (P2 $_3)) 2)",
                    "(supportOf (, (P1 $_4) (P2 $_4)) 2)",
                ]
            )
            return 0, "\n".join(lines), "", None
        out = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            _, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            out.append(f"(CandidateSupport {index} 2)")
        return 0, "\n".join(out), "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)

    # Budget smaller than depth-0 output truncates deterministically with a reason.
    capped0 = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=2,
        max_candidates=2,
    )
    assert len(capped0.records) == 2
    assert capped0.summary is not None
    assert capped0.summary.completed is False
    assert capped0.summary.stopped_reason == "candidate_budget_exceeded"
    assert capped0.summary.candidates_skipped_budget == 1
    assert capped0.summary.frontier_not_expanded == 2

    # Budget hit during deeper expansion bounds large expansion deterministically.
    run_a = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=3,
        max_candidates=12,
    )
    run_b = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=3,
        max_candidates=12,
    )
    assert run_a.records == run_b.records
    assert run_a.summary is not None
    assert run_a.summary.completed is False
    assert run_a.summary.stopped_reason == "candidate_budget_exceeded"
    assert run_a.summary.candidates_generated <= 12
    assert run_a.summary.frontier_not_expanded >= 1


def test_mine_support_time_budget_and_memory_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "pattern-miner &res" in script:
            return (
                0,
                "(SeedPattern (P0 $_1) 2)\n(SeedPattern (P1 $_1) 2)\n"
                "(SeedPattern (P2 $_1) 2)\n(supportOf (, (P0 $_2) (P1 $_2)) 2)",
                "",
                None,
            )
        time.sleep(0.05)
        return 0, "(CandidateSupport 0 2)", "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)

    # Time budget expires after depth 0 / 1, keeping already-verified patterns.
    timed = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=3,
        time_budget_seconds=0.02,
    )
    assert timed.summary is not None
    assert timed.summary.completed is False
    assert timed.summary.stopped_reason == "time_budget_exceeded"

    # Memory safeguard stops cleanly when RSS exceeds max_memory_mb.
    monkeypatch.setattr(petta_runner, "_current_rss_mb", lambda: 256.0)
    mem_capped = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=2,
        max_memory_mb=128,
    )
    assert mem_capped.summary is not None
    assert mem_capped.summary.completed is False
    assert mem_capped.summary.stopped_reason == "memory_budget_exceeded"


def test_run_petta_script_supports_mid_run_cancellation_and_time_budget(
    tmp_path: Path,
) -> None:
    cancel = threading.Event()

    def trigger() -> None:
        time.sleep(0.1)
        cancel.set()

    threading.Thread(target=trigger, daemon=True).start()
    t0 = time.monotonic()
    _, _, _, aborted = _run_petta_script(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=tmp_path,
        timeout_seconds=10,
        cancel_event=cancel,
    )
    assert aborted == "cancelled"
    assert time.monotonic() - t0 < 2.0

    _, _, _, timed_out = _run_petta_script(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=tmp_path,
        timeout_seconds=10,
        deadline=time.monotonic() + 0.1,
    )
    assert timed_out == "time_budget_exceeded"


def test_cli_writes_discovery_summary_and_passes_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _stub_runtime_dirs(tmp_path)
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-1")

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if "pattern-miner &res" in script:
            return (
                0,
                "(SeedPattern (A $_1) 2)\n(SeedPattern (B $_1) 2)\n"
                "(supportOf (, (A $_2) (B $_2)) 2)",
                "",
                None,
            )
        return 0, "", "", None

    monkeypatch.setattr(petta_runner, "_run_petta_script", fake_run)
    support_out = tmp_path / "support.jsonl"
    summary_out = tmp_path / "summary.json"
    exit_code = mining_cli_main(
        [
            "--atoms",
            str(atoms),
            "--petta-root",
            str(petta),
            "--miner-root",
            str(miner),
            "--output",
            str(support_out),
            "--min-support",
            "2",
            "--max-depth",
            "1",
            "--max-candidates",
            "10",
            "--time-budget-seconds",
            "30",
            "--max-memory-mb",
            "1024",
            "--summary-output",
            str(summary_out),
        ]
    )
    assert exit_code == 0
    payload = json.loads(summary_out.read_text(encoding="utf-8"))
    assert payload["max_depth_requested"] == 1
    assert payload["stopped_reason"] in {"completed", "frontier_exhausted"}
    with pytest.raises(FileExistsError):
        write_discovery_summary(
            mine_support(atoms_path=atoms, petta_root=petta, miner_root=miner),
            summary_out,
        )

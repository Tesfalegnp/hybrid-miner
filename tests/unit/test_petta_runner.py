"""The raw graph interface remains independent of extraction contracts."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hybrid_miner.mining import petta_runner
from hybrid_miner.mining.petta_runner import (
    _expand_frontier,
    _runner_source,
    mine_support,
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
    assert "No ontology bundle" in result.stdout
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
            return SimpleNamespace(returncode=0, stdout="\n".join(lines), stderr="")
        out: list[str] = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            count = supported_patterns.get(pattern, 0)
            out.append(f"(CandidateSupport {index} {count})")
        return SimpleNamespace(returncode=0, stdout="\n".join(out), stderr="")

    monkeypatch.setattr(petta_runner.subprocess, "run", fake_run)

    run0 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=0
    )
    assert len(calls) == 1
    assert "SeedPattern" not in calls[0]
    assert {r.pattern for r in run0.records} == {"(, (A $v0) (B $v0))"}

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
    assert run3 == run3_repeat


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
            return subprocess.CompletedProcess(cmd, 0, "\n".join(lines), "")
        out: list[str] = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            evaluated.append(pattern)
            out.append(f"(CandidateSupport {index} {supported.get(pattern, 0)})")
        return subprocess.CompletedProcess(cmd, 0, "\n".join(out), "")

    monkeypatch.setattr(petta_runner.subprocess, "run", fake_run)

    run5 = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=5
    )
    assert len(evaluated) == len(set(evaluated))
    assert target_chain[-1] in {r.pattern for r in run5.records}

"""BLOCKERS.md (what the user reads) and ``rhan.evaluation.blockers.BLOCKERS`` (what gates, the preflight and the readiness table read) are one list.

Two hand-maintained copies drift; these tests make the drift a failing test instead of a silent contradiction.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from rhan.core.errors import ConfigError
from rhan.evaluation.blockers import BLOCKERS, open_blockers
from rhan.evaluation.gates import default_gate_specs

ROOT = Path(__file__).resolve().parents[2]
ID = re.compile(r"\bB-\d{3}\b")
TEST_ONLY_IDS = {"B-999", "B-000"}                                  # deliberately-unknown ids used by negative tests


def _md() -> str:
    return (ROOT / "BLOCKERS.md").read_text(encoding="utf-8")


def _defined_in_markdown():
    """ids that BLOCKERS.md *defines*: a table row ``| B-00N |`` or a section heading ``## B-00N``.  -> list (duplicates kept)"""
    out = []
    for line in _md().splitlines():
        m = re.match(r"^\|\s*(B-\d{3})\s*\|", line) or re.match(r"^##\s+(B-\d{3})\b", line)
        if m:
            out.append(m.group(1))
    return out


def test_every_blocker_in_the_code_is_defined_exactly_once_in_the_markdown_and_vice_versa():
    defined = _defined_in_markdown()
    assert sorted(defined) == sorted(set(defined)), f"a blocker is defined twice in BLOCKERS.md: {sorted(d for d in set(defined) if defined.count(d) > 1)}"
    assert set(defined) == set(BLOCKERS), (f"only in BLOCKERS.md: {sorted(set(defined) - set(BLOCKERS))}; "
                                          f"only in rhan/evaluation/blockers.py: {sorted(set(BLOCKERS) - set(defined))}")


def test_blocker_ids_are_contiguous_and_well_formed():
    nums = sorted(int(k[2:]) for k in BLOCKERS)
    assert all(re.fullmatch(r"B-\d{3}", k) for k in BLOCKERS)
    assert nums == list(range(1, len(nums) + 1)), "ids are never reused or skipped: a closed blocker keeps its row, marked resolved by the person who resolved it"


def test_every_blocker_has_a_nonempty_one_line_summary_in_the_code():
    for k, v in BLOCKERS.items():
        assert isinstance(v, str) and len(v.strip()) > 20 and "\n" not in v, k


def test_the_markdown_does_not_declare_a_blocker_resolved_that_the_code_still_lists_as_open():
    """Nothing in the code resolves a blocker (blockers.py): a resolution is a declaration by the user (``--resolved``), never an edit of a table."""
    for m in re.finditer(r"^##\s+(B-\d{3})\b(.*)$", _md(), flags=re.M):
        assert "resolved" not in m.group(2).lower() or "open" in m.group(2).lower(), f"{m.group(1)} heading claims a resolution: {m.group(2)!r}"


def test_every_blocker_id_mentioned_anywhere_in_the_project_exists():
    """A gate that ``requires`` a typo'd id would never be blocked; a doc that cites a retired id misleads.  Scans code, configs, scripts, notebooks, docs."""
    bad = {}
    for pat in ("rhan/**/*.py", "scripts/**/*.py", "examples/**/*.py", "kaggle/**/*.py", "configs/**/*", "docs/**/*.md", "notebooks/**/*.ipynb", "*.md"):
        for f in ROOT.glob(pat):
            if not f.is_file() or f.suffix in {".pyc", ".sha256"}:
                continue
            for i in set(ID.findall(f.read_text(encoding="utf-8", errors="ignore"))) - set(BLOCKERS):
                bad.setdefault(str(f.relative_to(ROOT)), set()).add(i)
    assert not bad, {k: sorted(v) for k, v in bad.items()}


def test_every_blocker_a_gate_requires_exists_and_the_two_permanently_blocked_gates_say_why():
    specs = default_gate_specs()
    for gid, s in specs.items():
        assert set(s.requires) <= set(BLOCKERS), (gid, sorted(set(s.requires) - set(BLOCKERS)))
    assert set(specs["G1"].requires) == {"B-001", "B-005"}
    assert "B-001" in specs["G10"].requires and "B-009" in specs["G10"].requires    # Stage 1B conformance cannot be claimed without the spec


def test_open_blockers_lists_all_by_default_and_rejects_typos():
    assert open_blockers() == tuple(sorted(BLOCKERS))
    assert open_blockers(["B-003"]) == tuple(b for b in sorted(BLOCKERS) if b != "B-003")
    assert open_blockers([" B-003 ", ""]) == open_blockers(["B-003"])                # whitespace and empty entries are ignored
    for typo in ("B-0003", "b-003", "B-012", "B003"):
        with pytest.raises(ConfigError, match="unknown blocker"):
            open_blockers([typo])

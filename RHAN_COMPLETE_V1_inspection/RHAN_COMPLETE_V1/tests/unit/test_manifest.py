"""``IMPLEMENTATION_MANIFEST.md`` and ``MANIFEST.sha256`` are what ``scripts/make_manifest.py`` produces for the tree as it is *now*, and the readiness table cannot overclaim.

These tests fail whenever any file changes after the manifest was written; that is their job.  Regenerate with ``python scripts/make_manifest.py`` as the last step of an edit session.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rhan.evaluation.blockers import BLOCKERS
from rhan.evaluation.gates import default_gate_specs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_manifest as MM  # noqa: E402  (a script, not a package)


def test_the_manifest_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_manifest.py"), "--check"], capture_output=True, text=True, cwd="/", timeout=300)
    assert r.returncode == 0, r.stderr[-400:]


def test_manifest_sha256_matches_every_file_and_covers_the_whole_tree():
    lines = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    entries = {}
    for ln in lines:
        m = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", ln)
        assert m, f"malformed line: {ln!r}"
        assert m.group(2) not in entries, f"duplicate entry {m.group(2)}"
        entries[m.group(2)] = m.group(1)
    assert "MANIFEST.sha256" not in entries, "a file cannot contain its own hash"
    assert "IMPLEMENTATION_MANIFEST.md" in entries and "pyproject.toml" in entries and "README.md" in entries
    assert not [p for p in entries if "__pycache__" in p or p.endswith((".pyc", ".pyo"))]
    assert sorted(entries) == sorted(MM.files()), "the file list and the tree disagree"
    for rel, digest in entries.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, f"{rel} changed after the manifest was written"


def test_readiness_table_never_claims_training_or_validation():
    assert MM.COLUMNS == ("IMPLEMENTED", "TESTED", "TRAINING-READY", "TRAINED", "SCIENTIFICALLY VALIDATED")
    for name, impl, tested, ready, trained, valid, note in MM.READINESS:
        assert trained in ("no", "n/a"), (name, "TRAINED must be empty: no training campaign was run")
        assert valid in ("no", "n/a", "BLOCKED"), (name, "nothing is scientifically validated in this build")
        assert impl == "yes", name
        assert tested.startswith(("yes", "no")), name
        if ready.startswith("yes"):
            assert "conditional" in ready, (name, "readiness without a real dataset, weights and a first GPU run is always conditional")


def test_every_blocker_decision_and_gate_the_table_cites_exists():
    decisions = (ROOT / "IMPLEMENTATION_DECISIONS.md").read_text(encoding="utf-8")
    text = " ".join(" ".join(row) for row in MM.READINESS)
    for b in set(re.findall(r"\bB-\d{3}\b", text)):
        assert b in BLOCKERS, b
    for d in set(re.findall(r"\bD-\d{3}\b", text)):
        assert re.search(rf"(^|\n)(## )?{d}\b", decisions), d
    for g in set(re.findall(r"\bG\d{1,2}\b", text)):
        assert g in default_gate_specs(), g


def test_the_generated_file_says_nothing_is_trained_or_validated():
    md = (ROOT / "IMPLEMENTATION_MANIFEST.md").read_text(encoding="utf-8")
    assert "Nothing is TRAINED and nothing is SCIENTIFICALLY VALIDATED" in md
    assert md.count("| no | no |") + md.count("| no | BLOCKED |") + md.count("| n/a | n/a |") + md.count("| n/a | no |") >= len(MM.READINESS)


@pytest.mark.parametrize("path", ["rhan", "scripts", "tests", "docs", "notebooks", "configs", "examples", "kaggle", "requirements"])
def test_top_level_directories_are_in_the_manifest(path):
    listed = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8")
    assert re.search(rf"  {re.escape(path)}/", listed), f"nothing under {path}/ is in MANIFEST.sha256"

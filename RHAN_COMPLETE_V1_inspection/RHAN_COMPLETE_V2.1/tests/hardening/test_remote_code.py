"""WP05 area 7: ``trust_remote_code=True`` must not appear in ``rhan/`` except an explicit registry opt-in with a pinned 40-char revision."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RHAN = ROOT / "rhan"


def test_no_trust_remote_code_true_in_rhan():
    offenders = []
    for p in RHAN.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if "trust_remote_code=True" in line or 'trust_remote_code = True' in line:
                offenders.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not offenders, "trust_remote_code=True found:\n" + "\n".join(offenders)


def test_trust_remote_code_false_default_in_converse_models():
    p = RHAN / "converse" / "models.py"
    text = p.read_text(encoding="utf-8")
    assert "trust_remote_code: bool = False" in text
    assert "trust_remote_code=True" not in text
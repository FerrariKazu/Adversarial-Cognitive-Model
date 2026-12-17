from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhan.core.errors import ConfigError
from rhan.evidence import (STAGE1B_SCHEMA, run_conformance, validate_decision_output, validate_view_output)
from rhan.evidence.stage1b_compat import FIXTURES_DIR, records_from_view_outputs, decision_to_stage1b


def test_schema_version_is_stage1b_v1():
    assert STAGE1B_SCHEMA == "stage1b-v1"


def test_run_conformance_passes():
    assert run_conformance() is True


def test_valid_view_fixture_validates():
    d = json.loads((FIXTURES_DIR / "view_output_valid.json").read_text())
    validate_view_output(d, len(d["logits"]))
    assert len(d["logits"]) == 6


def test_invalid_view_fixtures_raise():
    for p in sorted(FIXTURES_DIR.glob("view_output_invalid_*.json")):
        d = json.loads(p.read_text())
        n = len(d.get("logits", [0] * 6))
        with pytest.raises(ConfigError):
            validate_view_output(d, 6)


def test_valid_decision_fixture_validates():
    d = json.loads((FIXTURES_DIR / "decision_output_valid.json").read_text())
    validate_decision_output(d)
    assert d["schema"] == STAGE1B_SCHEMA


def test_records_from_valid_fixture():
    import numpy as np
    from rhan.core.types import ClassSpace
    d = json.loads((FIXTURES_DIR / "view_output_valid.json").read_text())
    classes = ClassSpace(names=[f"cls{i}" for i in range(6)])
    recs = records_from_view_outputs([d], classes, "sp")
    assert len(recs) == 1
    assert recs[0].provenance.value == "OBSERVED"


def test_conformance_fixtures_dir_exists():
    assert FIXTURES_DIR.is_dir()
    assert (FIXTURES_DIR / "view_output_valid.json").is_file()

"""S2's executed negative control: ``oracle_refusal_control`` must be able to *fail*.

A control that returns True whatever the ledger does is worse than none (G2's invariant ``oracle_never_in_ledger`` would read PASS on a ledger that
accepts oracle-derived evidence).  These tests check the control against a ledger that refuses, a ledger that accepts, and a ledger that refuses everything.
"""
from __future__ import annotations

import pytest

from rhan.core.errors import LeakageError, ProvenanceError
from rhan.core.types import ClassSpace
from rhan.ledger import EvidenceLedger
from rhan.orchestration.stage_perception import oracle_refusal_control

CLASSES = ClassSpace(("cat", "dog", "fox"))


def test_the_production_ledger_refuses_oracle_evidence_and_the_control_says_so():
    assert oracle_refusal_control(CLASSES) is True


def test_a_ledger_that_accepts_oracle_evidence_makes_the_control_report_false(monkeypatch):
    real = EvidenceLedger.append_evidence

    def permissive(self, record, **kw):
        self.allow_oracle_masks = True                              # the production refusal switched off
        return real(self, record, **kw)

    monkeypatch.setattr(EvidenceLedger, "append_evidence", permissive)
    assert oracle_refusal_control(CLASSES) is False


def test_a_ledger_that_refuses_even_the_predicted_record_makes_the_control_raise_not_pass(monkeypatch):
    """The refusal of the oracle record only means something if the *predicted* record went in first; otherwise the control would pass on a dead ledger."""
    def refuse_all(self, record, **kw):
        raise LeakageError("refuses everything")

    monkeypatch.setattr(EvidenceLedger, "append_evidence", refuse_all)
    with pytest.raises(LeakageError, match="refuses everything"):
        oracle_refusal_control(CLASSES)


def test_the_control_only_accepts_the_leakage_refusal_not_any_exception(monkeypatch):
    """A ledger that fails on the oracle record for some *other* reason (here a provenance error) is not a leakage refusal."""
    real = EvidenceLedger.append_evidence
    seen = []

    def other_error(self, record, **kw):
        seen.append(record.meta.extra.get("mask_source"))
        if len(seen) == 2:
            raise ProvenanceError("some other refusal")
        return real(self, record, **kw)

    monkeypatch.setattr(EvidenceLedger, "append_evidence", other_error)
    with pytest.raises(ProvenanceError):
        oracle_refusal_control(CLASSES)
    assert seen == ["PREDICTED", "GROUND_TRUTH_ORACLE"]            # the predicted record first, then the oracle one


def test_the_control_uses_a_throwaway_in_memory_ledger(tmp_path, monkeypatch):
    """It must not write a ledger file anywhere (a stage validation is not allowed to leave evidence behind)."""
    monkeypatch.chdir(tmp_path)
    assert oracle_refusal_control(CLASSES) is True
    assert list(tmp_path.iterdir()) == []


def test_the_kept_smoke_stage_reports_the_invariant_true(smoke_run):
    """End to end: the S2 manifest of a real (smoke) run records the executed control's result."""
    import json
    m = json.loads((smoke_run.dir / "stages" / "S2_object_representation" / "manifest.json").read_text())
    inv = m.get("invariants", {})
    assert inv.get("oracle_never_in_ledger") is True and inv.get("gt_masks_absent_from_production") is True

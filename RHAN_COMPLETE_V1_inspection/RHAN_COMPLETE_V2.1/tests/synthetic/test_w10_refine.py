import json
from pathlib import Path

import pytest

from rhan.orchestration.context import RunLayout
from rhan.refinement import (
    plan_child, run_child, promote_child, rollback_child,
    control_root_for, parent_identity, tree_digest,
)
from rhan.refinement.lock import acquire_lock, LockBusy
from rhan.refinement.types import RightsTag
from rhan.refinement.registry import Registry


def _make_parent(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    RunLayout(d).write_run({"name": "t"}, "cfg", 1, "t")
    (d / "stages").mkdir(exist_ok=True)
    (d / "splits.json").write_text(json.dumps({"TRAIN": ["s1"], "DEV": ["s2"], "CALIB": ["s3"], "TEST": ["s4"]}))
    return d


def test_parent_never_written(tmp_path):
    d = _make_parent(tmp_path)
    before = tree_digest(d)
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None)
    assert tree_digest(d) == before


def test_sealed_test_refused(tmp_path):
    d = _make_parent(tmp_path)
    with pytest.raises(ValueError):
        plan_child(d, {"rows": [{"id": "r1", "sequence_id": "s4", "label": "a"}]}, margins=None)


def test_lock_busy(tmp_path):
    d = _make_parent(tmp_path)
    cr = control_root_for(d)
    cr.mkdir(parents=True, exist_ok=True)
    acquire_lock(cr)
    with pytest.raises(LockBusy):
        acquire_lock(cr)


def test_rights_inheritance_most_restricted(tmp_path):
    d = _make_parent(tmp_path)
    (d / "RUN.json").write_text(json.dumps({"config_hash": "cfg", "rights_tag": "cleared", "dataset_licence_id": "MIT"}))
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a", "rights_tag": "research_only"}]}, margins=None)
    assert child.inherited_rights == "research_only"


def test_margins_change_rejected(tmp_path):
    d = _make_parent(tmp_path)
    mfile = d / "margins.json"
    mfile.write_text('{"m": 1}')
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=mfile)
    cdp = Path(str(d) + ".refinements") / child.child_run_id
    (cdp / "prereg" / "margins.json").write_text('{"m": 2}')
    pd = promote_child(d, child.child_run_id)
    assert not pd.passed


def test_rollback_clears_active(tmp_path):
    d = _make_parent(tmp_path)
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None)
    cr = control_root_for(d)
    reg = Registry(cr)
    reg.set_active(parent_identity(d), child.child_run_id)
    rollback_child(d, child_id=child.child_run_id)
    assert reg.active_child(parent_identity(d)) is None


def test_determinism_of_child_id(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    d1 = _make_parent(tmp_path / "a")
    d2 = _make_parent(tmp_path / "b")
    c1 = plan_child(d1, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None, seed=7)
    c2 = plan_child(d2, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None, seed=7)
    assert c1.child_run_id == c2.child_run_id


def test_promotion_rejected_without_evidence(tmp_path):
    d = _make_parent(tmp_path)
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None)
    pd = promote_child(d, child.child_run_id)
    assert not pd.passed
    assert "no computed non-inferiority evidence" in " ".join(pd.reasons)


def test_run_child_not_implemented(tmp_path):
    d = _make_parent(tmp_path)
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None)
    with pytest.raises(NotImplementedError):
        run_child(d, child.child_run_id)


def test_use_refinement_default_loads_parent(tmp_path):
    d = _make_parent(tmp_path)
    from rhan.api.pipeline import RHANSystem
    # default use_refinement=False loads parent; no active child resolution
    sys = RHANSystem.from_run.__wrapped__ if hasattr(RHANSystem.from_run, "__wrapped__") else None
    # Just ensure from_run accepts the kwarg and defaults to parent
    import inspect
    sig = inspect.signature(RHANSystem.from_run)
    assert sig.parameters["use_refinement"].default is False


def test_use_refinement_fails_loudly_with_active_child(tmp_path):
    d = _make_parent(tmp_path)
    child = plan_child(d, {"rows": [{"id": "r1", "sequence_id": "newseq", "label": "a"}]}, margins=None)
    cr = control_root_for(d)
    reg = Registry(cr)
    reg.set_active(parent_identity(d), child.child_run_id)
    from rhan.core.errors import ConfigError
    from rhan.api.pipeline import RHANSystem
    with pytest.raises(ConfigError):
        RHANSystem.from_run(d, use_refinement=True)

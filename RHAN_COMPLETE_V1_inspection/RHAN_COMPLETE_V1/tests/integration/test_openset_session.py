"""The open-set check inside a live ``Session``: bit-identical decisions without a detector, ABSTAIN with ``unfamiliar_part`` when one flags, never evidence."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from rhan.core.provenance import Decision
from rhan.orchestration.evaluate import dev_replay
from rhan.reliability.openset import OpenSetDetector, OpenSetModel

CONCLUDED = (Decision.ACCEPT, Decision.RETAIN, Decision.REVISE)


@pytest.fixture(scope="module")
def dr(smoke_run):
    return dev_replay(smoke_run.dir, n_sequences=3)


def detector(dr, threshold):
    """A detector in the head's feature space whose combined rule flags every view (threshold < 0) or none (threshold huge); scorers: maha + max_logit on a random reference."""
    rng = np.random.default_rng(0)
    dim, C = dr.system.input_dim, dr.system.classes.n
    X, y = rng.normal(size=(200, dim)).astype(np.float32), rng.integers(0, C, 200)
    from rhan.reliability.openset import fit_openset_model
    from rhan.core.provenance import SplitRole
    m = fit_openset_model(X, y, SplitRole.TRAIN, X, dr.system.head_logits(X), SplitRole.CALIB, scorers=("maha", "max_logit"), seed=0)
    return OpenSetDetector(m, threshold, threshold, ("combined",))


def run_session(dr, sid):
    key = dr.keys[0]
    world = dr.world(key)
    s = dr.system.session(sid)
    r0 = world.initial()
    s.observe(r0.features, frame_id=r0.frame_id, camera=r0.camera, visibility=r0.visibility, quality=r0.quality, cid=-1, cost=0.0, budget_remaining=len(world.offered()))
    for o in list(world.offered())[:4]:
        r = world.acquire(o.cid)
        s.observe(r.features, frame_id=r.frame_id, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=o.cid, cost=o.cost, budget_remaining=len(world.offered()))
    return s


def test_without_a_detector_nothing_changes_and_a_never_flagging_detector_changes_nothing(dr):
    base = run_session(dr, "os/x")
    d0, trace0 = base.decide(), base.trace()
    assert base.open_set_audit == [] and not base.open_set_unfamiliar()
    try:
        dr.system.attach_open_set(detector(dr, 1e9))
        s = run_session(dr, "os/x")
        d1 = s.decide()
        assert len(s.open_set_audit) == s.n_observations and not s.open_set_unfamiliar()
        assert dataclasses.asdict(d0) == dataclasses.asdict(d1)
        assert s.snapshot.belief_hash == base.snapshot.belief_hash and s.ledger.head == base.ledger.head
    finally:
        dr.system.attach_open_set(None)
    assert trace0 == base.trace()


def test_a_flagging_detector_turns_a_standing_conclusion_into_abstain_without_touching_belief_or_ledger(dr):
    base = run_session(dr, "os/x")
    d0 = base.decide()
    try:
        dr.system.attach_open_set(detector(dr, -1e9))
        s = run_session(dr, "os/x")
        d1 = s.decide()
        assert s.open_set_unfamiliar() and s.snapshot.belief_hash == base.snapshot.belief_hash and s.ledger.head == base.ledger.head
        assert len(s.ledger.evidence_records()) == len(base.ledger.evidence_records()), "an UNFAMILIAR verdict is never evidence"
        if d0.decision in CONCLUDED:
            assert d1.decision == Decision.ABSTAIN and d1.accepted_class is None and any(r.startswith("unfamiliar_part") for r in d1.reasons)
            assert d1.evidence_ids == d0.evidence_ids and d1.belief_hash == d0.belief_hash
        else:
            assert d1.decision == d0.decision, "a decision that already withholds is left alone"
        assert s.finalize().decision != Decision.ACCEPT
    finally:
        dr.system.attach_open_set(None)


def test_attach_accepts_the_saved_directory(dr, tmp_path):
    det = detector(dr, 0.5)
    det.save(tmp_path / "det")
    try:
        dr.system.attach_open_set(tmp_path / "det")
        assert isinstance(dr.system.open_set, OpenSetDetector) and dr.system.open_set.combined_threshold == 0.5
    finally:
        dr.system.attach_open_set(None)

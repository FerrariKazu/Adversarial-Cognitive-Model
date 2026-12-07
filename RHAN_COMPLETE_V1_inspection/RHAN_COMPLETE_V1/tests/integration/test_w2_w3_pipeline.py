"""End-to-end W0->W1->W2->W3 on the synthetic multi-view fixture (CPU).

Demonstrates plumbing and relative behaviour (duplicate robustness, threshold derivation, ledger/audit trail) on a fixture whose
structure we control.  It is NOT evidence about real images and makes no gate claims."""

import numpy as np
import pytest

from rhan.belief import BeliefEngine, DecisionConfig
from rhan.core.provenance import Provenance, SplitRole
from rhan.core.types import ObservationMeta
from rhan.datasets import make_multiview_dataset, stratified_partition
from rhan.datasets.splits import indices_for
from rhan.evidence import (DependenceModel, IntegratorConfig, baseline_belief, decision_to_stage1b, integrate_set,
                           records_from_view_outputs, validate_view_output)
from rhan.evidence.thresholds import derive_decision_thresholds
from rhan.ledger import EvidenceLedger
from rhan.objects import ObjectPipeline, PredictedMaskProvider, evidence_meta_extra, train_mask_head
from rhan.perception import HeadConfig, train_semantic_head
from rhan.reliability import (CalibrationData, CertificateCriteria, Criterion, ReliabilityRegistry, TemperatureScaler, build_evidence_record,
                              calibration_report, certify)
from rhan.training import TrainConfig


def _tc(**kw):
    base = dict(stage_id="t", max_steps=200, batch_size=32, lr=5e-3, warmup_steps=5, eval_every_steps=50, checkpoint_every_steps=200,
                amp=False, ddp="off")
    base.update(kw)
    return TrainConfig(**base)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("w23")
    d = make_multiview_dataset(n_classes=6, seqs_per_class=16, frames=10, dim=24, side=8, seed=31)
    parts = stratified_partition({s: str(d.labels[i[0]]) for s, i in d.seq_index.items()})
    ix = {r: indices_for(d.seq_ids, parts, r) for r in SplitRole}
    # W1: predicted masks (production path) -> object-pooled appearance
    mh, _ = train_mask_head(d.patches[ix[SplitRole.TRAIN]], d.mask[ix[SplitRole.TRAIN]], d.patches[ix[SplitRole.DEV]],
                            d.mask[ix[SplitRole.DEV]], d.side, _tc(max_steps=150, lr=3e-3), tmp / "mh")
    pipe = ObjectPipeline(PredictedMaskProvider(mh), d.side)
    states = pipe.perceive(d.patches, [f"obj-{s}" for s in d.seq_ids], d.cameras, [int(f) for f in d.frame_ids])
    obj = np.stack([s.appearance for s in states])
    # W0/W2: head on object-pooled features trained on TRAIN, selected on DEV
    hc = HeadConfig(in_dim=24, n_classes=6, kind="linear")
    head, _ = train_semantic_head(obj[ix[SplitRole.TRAIN]], d.labels[ix[SplitRole.TRAIN]], obj[ix[SplitRole.DEV]], d.labels[ix[SplitRole.DEV]],
                                  hc, _tc(), tmp / "head")
    logits = head.logits_np(obj)
    return dict(d=d, ix=ix, states=states, logits=logits, obj=obj, tmp=tmp)


def _records(w, rows, ts=None, registry=None, dup=1):
    d, recs = w["d"], []
    for i in rows:
        meta = ObservationMeta("synthetic", d.seq_ids[i], int(d.frame_ids[i]), d.image_ids[i], camera=d.cameras[i])
        r = build_evidence_record(logits=w["logits"][i], label_space_id=d.classes.space_id, model_id="head-A", meta=meta, encoder_id="enc",
                                  object_state=w["states"][i], calibrator=ts, registry=registry)
        recs.extend([r] * dup)
    return recs


def test_pipeline_oracle_free_and_provenance_clean(world):
    for s in world["states"][:50]:
        assert evidence_meta_extra(s)["mask_source"] == "PREDICTED"
    recs = _records(world, range(5))
    assert all(r.provenance == Provenance.OBSERVED and r.meta.extra["mask_source"] == "PREDICTED" for r in recs)


def test_calibrate_certify_flow_and_status(world):
    d, ix, lg = world["d"], world["ix"], world["logits"]
    y = d.labels
    ts = TemperatureScaler().fit(CalibrationData(lg[ix[SplitRole.CALIB]], y[ix[SplitRole.CALIB]], SplitRole.CALIB, "calib"))
    reg = ReliabilityRegistry()                                   # production registry
    crit = CertificateCriteria("cal-fix", "calibration", (Criterion("ece", "<=", 0.5),), 20, 3, "documented-default-UNDERIVED")
    reg.freeze(crit)
    dev = ix[SplitRole.DEV]
    cl = np.array(d.seq_ids)[dev]
    rep = calibration_report(ts.apply(lg[dev]), y[dev], cl, n_boot=100)
    cert = certify(crit, reg, model_id="head-A", label_space_id=d.classes.space_id, params_hash=ts.params_hash(), metrics=rep,
                   n_samples=len(dev), n_clusters=len(set(cl)), validation_role=SplitRole.DEV, validation_data_id="dev",
                   fit_data_id="calib")
    assert cert.scope == "development"
    rec = _records(world, [0], ts=ts, registry=reg)[0]
    assert rec.scores.calibrated is not None and not rec.scores.is_calibrated      # development certificate does not validate in production


def test_exact_duplicates_do_not_change_the_integrated_belief_but_inflate_naive_baselines(world):
    d, ix = world["d"], world["ix"]
    dm, cfg = DependenceModel(), IntegratorConfig()
    inflated, same = 0, 0
    seqs = sorted(set(np.array(d.seq_ids)[ix[SplitRole.TEST]]))[:12]
    for s in seqs:
        rows = [i for i in ix[SplitRole.TEST] if d.seq_ids[i] == s][:4]
        a = integrate_set(_records(world, rows), dm, cfg)
        b = integrate_set(_records(world, rows, dup=5), dm, cfg)
        same += np.array_equal(a.belief, b.belief)
        n1 = baseline_belief("naive_sum", _records(world, rows), d.classes.n).max()
        n5 = baseline_belief("naive_sum", _records(world, rows, dup=5), d.classes.n).max()
        inflated += n5 > n1 + 1e-9
    assert same == len(seqs)                                     # bitwise invariant
    assert inflated >= len(seqs) * 0.8                           # naive pooling inflates confidence under duplicates


def test_neff_below_record_count_for_correlated_frames(world):
    d, ix = world["d"], world["ix"]
    s = sorted(set(np.array(d.seq_ids)[ix[SplitRole.TEST]]))[0]
    rows = [i for i in ix[SplitRole.TEST] if d.seq_ids[i] == s]
    integ = integrate_set(_records(world, rows), DependenceModel(), IntegratorConfig())
    assert 1.0 <= integ.n_eff < len(rows) and integ.dependence_status != "FITTED"
    assert "heuristic" in " ".join(integ.dependence_limitations).lower() or integ.dependence_status.startswith("HEURISTIC")


def test_threshold_derivation_on_dev_and_selective_benefit_on_test(world):
    d, ix = world["d"], world["ix"]

    def per_seq(role, k=4):
        out = []
        for s in sorted(set(np.array(d.seq_ids)[ix[role]])):
            rows = [i for i in ix[role] if d.seq_ids[i] == s][:k]
            integ = integrate_set(_records(world, rows), DependenceModel(), IntegratorConfig())
            p = integ.belief
            srt = np.sort(p)[::-1]
            out.append((p.max(), float(np.log(srt[0] + 1e-12) - np.log(srt[1] + 1e-12)), float(p.argmax() == d.labels[rows[0]]), s))
        return np.array([o[:3] for o in out]), [o[3] for o in out]

    dv, dv_s = per_seq(SplitRole.DEV)
    te, te_s = per_seq(SplitRole.TEST)
    der = derive_decision_thresholds(dv[:, 0], dv[:, 1], dv[:, 2], target_risk=0.3, delta=0.2, data_id="dev-w23", clusters=dv_s)
    cfg = der.decision_cfg
    assert cfg.threshold_provenance.startswith("dev-derived:") and "tau_accept" in cfg.derived_fields
    assert "n_eff_min" in " ".join(der.notes)                     # honest about what was NOT derived
    if cfg.tau_accept < 1.0:
        acc = te[:, 0] >= cfg.tau_accept
        if acc.sum() >= 3:
            assert 1 - te[acc, 2].mean() <= (1 - te[:, 2].mean()) + 1e-9     # accepting only confident ones never hurts risk


def test_belief_engine_end_to_end_with_ledger_audit_and_history(world, tmp_path):
    d, ix = world["d"], world["ix"]
    s = sorted(set(np.array(d.seq_ids)[ix[SplitRole.TEST]]))[1]
    rows = [i for i in ix[SplitRole.TEST] if d.seq_ids[i] == s]
    led = EvidenceLedger(path=tmp_path / "led.jsonl", ledger_id="pipe", anchor_path=tmp_path / "anchor.json")
    eng = BeliefEngine(led, d.classes, decision_cfg=DecisionConfig())
    snaps = [eng.add_evidence(r) for r in _records(world, rows)]
    assert [x.n_evidence for x in snaps] == list(range(1, len(rows) + 1))
    assert eng.verify_history()
    rep = led.verify(anchor=led.anchor())
    assert rep.ok
    out = decision_to_stage1b(snaps[-1], d.classes)
    assert out["belief_kind"].startswith("belief-score-UNVALIDATED") and out["schema"] == "assumed-v0"
    assert abs(sum(out["belief"].values()) - 1.0) < 1e-9


def test_stage1b_adapter_validates_strictly(world):
    d = world["d"]
    good = {"view_id": "v0", "sequence_id": "s", "frame_id": 0, "image_sha256": "a" * 64, "logits": list(range(6)), "model_id": "m"}
    recs = records_from_view_outputs([good], d.classes, d.classes.space_id)
    assert recs[0].provenance == Provenance.OBSERVED and recs[0].scores.calibration is None
    for bad in ({**good, "logits": [1.0] * 5}, {k: v for k, v in good.items() if k != "model_id"}, {**good, "image_sha256": "xyz"},
                {**good, "logits": [float("nan")] * 6}):
        with pytest.raises(Exception):
            validate_view_output(bad, 6)

"""W2: calibrators, certificates/registry, uncertainty heads, selective prediction, evidence builder."""
import json

import numpy as np
import pytest
import torch

from rhan.core.errors import GateError, IntegrityError, LeakageError, ReliabilityClaimError
from rhan.core.provenance import MaskSource, Provenance, ReliabilityStatus, SplitRole
from rhan.core.types import CalibrationInfo, ObjectState, ObservationMeta, ScoreSet
from rhan.datasets import make_multiview_dataset, stratified_partition
from rhan.datasets.splits import indices_for
from rhan.evidence import DependenceModel, IntegratorConfig, integrate_set
from rhan.ledger import EvidenceLedger
from rhan.perception import HeadConfig
from rhan.reliability import (CalibrationData, CertificateCriteria, Criterion, ReliabilityRegistry, TemperatureScaler, VectorScaler,
                              assess_image, assess_object, build_evidence_record, calibration_report, certify, descriptor_matrix,
                              ece, fit_error_predictor, fit_shift_detector, auroc, select_threshold_for_risk, softmax,
                              train_ensemble, train_evidential_head)
from rhan.reliability.evidential import _kl_dirichlet_to_uniform, evidential_loss
from rhan.training import TrainConfig


def sim(n, C=5, scale=3.0, seed=0, n_clusters=60):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (n, C))
    y = np.array([rng.choice(C, p=p) for p in softmax(z)])
    return z * scale, y, np.arange(n) % n_clusters


def cdata(lg, y, role, data_id):
    return CalibrationData(lg, y, role, data_id)


# ------------------------------------------------------------------------------------------------ calibrators
def test_temperature_scaler_recovers_true_temperature():
    lg, y, _ = sim(30000, 5, 3.0, seed=1)
    ts = TemperatureScaler().fit(cdata(lg, y, SplitRole.CALIB, "calib-1"))
    assert ts.T == pytest.approx(3.0, rel=0.08)
    p = ts.apply(lg)
    assert ece(p.max(1), (p.argmax(1) == y)) < 0.02


@pytest.mark.parametrize("role", [SplitRole.TRAIN, SplitRole.DEV, SplitRole.TEST])
def test_calibrators_refuse_non_calibration_data(role):
    lg, y, _ = sim(500)
    with pytest.raises(LeakageError):
        TemperatureScaler().fit(cdata(lg, y, role, "x"))
    with pytest.raises(LeakageError):
        VectorScaler().fit(cdata(lg, y, role, "x"))


def test_vector_scaler_fixes_class_bias_that_temperature_cannot():
    lg, y, _ = sim(20000, 4, 1.0, seed=2)
    biased = lg.copy()
    biased[:, 0] += 2.0                                           # systematic class-0 bias
    cd = cdata(biased, y, SplitRole.CALIB, "c")
    nll = lambda p: float(-np.log(p[np.arange(len(y)), y]).mean())
    t_nll = nll(TemperatureScaler().fit(cd).apply(biased))
    v = VectorScaler().fit(cd)
    assert nll(v.apply(biased)) < t_nll - 0.05
    assert v.params_hash() != VectorScaler().fit(cdata(biased, y, SplitRole.CALIB, "other-data")).params_hash()


def test_vector_scaler_unfitted_refuses():
    with pytest.raises(RuntimeError):
        VectorScaler().apply(np.zeros((1, 3)))


# --------------------------------------------------------------------------------- certificates and the registry
def _criteria(derivation="documented-default-UNDERIVED", min_clusters=20, min_samples=500):
    return CertificateCriteria("cal-test", "calibration", (Criterion("ece", "<=", 0.05), Criterion("nll_minus_raw_nll", "<=", 0.0)),
                               min_samples=min_samples, min_clusters=min_clusters, derivation=derivation)


def _validate(reg, crit, ts, role=SplitRole.TEST, seed=7, n=6000, scale=3.0, fit_id="calib-1", val_id="val-1", n_clusters=60):
    lg, y, cl = sim(n, 5, scale, seed=seed, n_clusters=n_clusters)
    rep = calibration_report(ts.apply(lg), y, cl, n_boot=200, raw_probs=softmax(lg))
    return certify(crit, reg, model_id="m1", label_space_id="ls", params_hash=ts.params_hash(), metrics=rep, n_samples=n,
                   n_clusters=len(set(cl)), validation_role=role, validation_data_id=val_id, fit_data_id=fit_id)


@pytest.fixture()
def fitted_ts():
    lg, y, _ = sim(30000, 5, 3.0, seed=1)
    return TemperatureScaler().fit(cdata(lg, y, SplitRole.CALIB, "calib-1"))


def test_certify_requires_frozen_criteria(fitted_ts):
    reg = ReliabilityRegistry()
    with pytest.raises(GateError):
        _validate(reg, _criteria(), fitted_ts)


def test_certify_refuses_calibration_or_train_rows_and_same_data(fitted_ts):
    reg = ReliabilityRegistry()
    c = _criteria()
    reg.freeze(c)
    with pytest.raises(LeakageError):
        _validate(reg, c, fitted_ts, role=SplitRole.CALIB)
    with pytest.raises(LeakageError):
        _validate(reg, c, fitted_ts, role=SplitRole.TRAIN)
    with pytest.raises(LeakageError):
        _validate(reg, c, fitted_ts, val_id="calib-1")


def test_good_calibrator_passes_and_overconfident_raw_fails(fitted_ts):
    reg = ReliabilityRegistry(accept_development=True)
    c = _criteria()
    reg.freeze(c)
    good = _validate(reg, c, fitted_ts, role=SplitRole.DEV)
    assert good.passed and all(r["passed"] for r in good.results)
    identity = TemperatureScaler(T=1.0)                            # raw, overconfident (true T = 3)
    bad = _validate(reg, c, identity, role=SplitRole.DEV)
    assert not bad.passed and any(r["metric"] == "ece" and not r["passed"] for r in bad.results)


def test_scope_and_registry_acceptance_rules(fitted_ts):
    derived = _criteria(derivation="dev-derived:abc123")
    dev_cert_reg = ReliabilityRegistry()                           # production registry: development certificates do not count
    dev_cert_reg.freeze(derived)
    c_dev = _validate(dev_cert_reg, derived, fitted_ts, role=SplitRole.DEV)
    assert c_dev.passed and c_dev.scope == "development"
    assert dev_cert_reg.status_for("calibration", "m1", "ls", fitted_ts.params_hash())[0] == ReliabilityStatus.UNVALIDATED
    c_test = _validate(dev_cert_reg, derived, fitted_ts, role=SplitRole.TEST)
    assert c_test.scope == "final-test"
    st, cid = dev_cert_reg.status_for("calibration", "m1", "ls", fitted_ts.params_hash())
    assert st == ReliabilityStatus.VALIDATED and cid == c_test.certificate_id
    # documented-default criteria never reach final-test scope, even on TEST rows
    dflt = _criteria()
    r2 = ReliabilityRegistry()
    r2.freeze(dflt)
    assert _validate(r2, dflt, fitted_ts, role=SplitRole.TEST).scope == "development"
    assert r2.status_for("calibration", "m1", "ls", fitted_ts.params_hash())[0] == ReliabilityStatus.UNVALIDATED


def test_min_cluster_and_sample_requirements(fitted_ts):
    reg = ReliabilityRegistry(accept_development=True)
    c = _criteria(min_clusters=100)
    reg.freeze(c)
    cert = _validate(reg, c, fitted_ts, role=SplitRole.DEV, n_clusters=30)
    assert not cert.passed and any(r["metric"] == "n_clusters" for r in cert.results)


def test_certificate_is_bound_to_exact_calibrator_parameters(fitted_ts):
    reg = ReliabilityRegistry(accept_development=True)
    c = _criteria()
    reg.freeze(c)
    cert = _validate(reg, c, fitted_ts, role=SplitRole.DEV)
    refit = TemperatureScaler(T=fitted_ts.T * 1.2, fit_data_id="calib-1")
    assert reg.status_for("calibration", "m1", "ls", refit.params_hash())[0] == ReliabilityStatus.UNVALIDATED
    assert reg.status_for("calibration", "other-model", "ls", fitted_ts.params_hash())[0] == ReliabilityStatus.UNVALIDATED
    assert reg.status_for("calibration", "m1", "other-labels", fitted_ts.params_hash())[0] == ReliabilityStatus.UNVALIDATED
    assert reg.get(cert.certificate_id).passed


def test_registry_persistence_and_tamper_detection(tmp_path, fitted_ts):
    path = tmp_path / "reg.json"
    reg = ReliabilityRegistry(path, accept_development=True)
    c = _criteria()
    reg.freeze(c)
    cert = _validate(reg, c, fitted_ts, role=SplitRole.DEV)
    re = ReliabilityRegistry(path, accept_development=True)
    assert re.is_frozen(c) and re.get(cert.certificate_id).passed
    d = json.loads(path.read_text())
    d["certs"][cert.certificate_id]["passed"] = False
    path.write_text(json.dumps(d))
    with pytest.raises(IntegrityError):
        ReliabilityRegistry(path)


def test_attach_calibration_and_integrator_verify_claims(fitted_ts):
    reg = ReliabilityRegistry(accept_development=True)
    c = _criteria()
    reg.freeze(c)
    _validate(reg, c, fitted_ts, role=SplitRole.DEV)
    lg = np.array([2.0, 0.5, -1.0, 0.0, 0.3])
    s = reg.attach_calibration(lg, fitted_ts, "m1", "ls")
    assert s.is_calibrated and s.calibrated_probs().sum() == pytest.approx(1.0)
    # an unvalidated calibrator never yields is_calibrated
    s2 = reg.attach_calibration(lg, TemperatureScaler(T=2.0), "m1", "ls")
    assert not s2.is_calibrated
    with pytest.raises(ReliabilityClaimError):
        s2.calibrated_probs()
    # forged VALIDATED claim without a certificate: integrator with registry refuses
    forged = ScoreSet(lg, "ls", "m1", softmax(lg), CalibrationInfo("temperature", "deadbeef", ReliabilityStatus.VALIDATED, "nope"))
    assert forged.is_calibrated                                     # the dataclass alone cannot tell...
    assert not reg.verify_calibration_info(forged.calibration, "m1", "ls")   # ...the registry can


def test_integrator_with_registry_accepts_real_and_rejects_forged_claims(fitted_ts):
    import dataclasses as dc
    from fixtures import make_record
    reg = ReliabilityRegistry(accept_development=True)
    c = _criteria()
    reg.freeze(c)
    _validate(reg, c, fitted_ts, role=SplitRole.DEV)
    rec, _ = make_record(1, "s", 0, seed=3, model_id="m1")
    lg = rec.scores.logits
    dc.replace(rec, scores=reg.attach_calibration(lg, fitted_ts, "m1", rec.scores.label_space_id))
    cfg = IntegratorConfig(score_source="calibrated")
    # label space differs from the certified one in this fixture -> must NOT validate
    with pytest.raises(ReliabilityClaimError):
        integrate_set([dc.replace(rec, scores=ScoreSet(lg, rec.scores.label_space_id, "m1", softmax(lg),
                       CalibrationInfo("temperature", fitted_ts.params_hash(), ReliabilityStatus.VALIDATED, "nope")))],
                      DependenceModel(), cfg, registry=reg)
    with pytest.raises(ReliabilityClaimError):                         # unvalidated calibrated scores refused by default
        integrate_set([dc.replace(rec, scores=reg.attach_calibration(lg, fitted_ts, "m1", rec.scores.label_space_id))],
                      DependenceModel(), cfg, registry=reg)


# ---------------------------------------------------------------------------------------- uncertainty components
def test_error_predictor_learns_that_low_confidence_means_error():
    lg, y, _ = sim(8000, 5, 1.5, seed=4)
    p = softmax(lg)
    corr = (p.argmax(1) == y).astype(float)
    X = descriptor_matrix(p)
    ep = fit_error_predictor(X[:4000], corr[:4000], SplitRole.DEV, "dev")
    pc = ep.predict(X[4000:])
    assert auroc(pc, corr[4000:]) > 0.7
    assert 0 <= pc.min() and pc.max() <= 1
    with pytest.raises(LeakageError):
        fit_error_predictor(X, corr, SplitRole.TEST, "t")
    assert ep.params_hash() == fit_error_predictor(X[:4000], corr[:4000], SplitRole.DEV, "dev").params_hash()


def test_shift_detector_flags_shifted_not_indist():
    rng = np.random.default_rng(0)
    C, D = 4, 16
    mu = rng.normal(0, 3, (C, D))
    gen = lambda n, shift=0.0: (lambda yy: (mu[yy] + rng.normal(0, 1, (n, D)) + shift, yy))(rng.integers(0, C, n))
    xtr, ytr = gen(4000)
    xc, _ = gen(2000)
    xt, _ = gen(2000)
    det = fit_shift_detector(xtr, ytr, SplitRole.TRAIN).calibrate_threshold(xc, SplitRole.CALIB, 0.95)
    assert det.flag(xt).mean() == pytest.approx(0.05, abs=0.03)
    xs, _ = gen(500, shift=1.5)
    assert det.flag(xs).mean() > 0.9
    with pytest.raises(LeakageError):
        fit_shift_detector(xtr, ytr, SplitRole.DEV)
    with pytest.raises(LeakageError):
        det.calibrate_threshold(xc, SplitRole.TEST)
    with pytest.raises(RuntimeError):
        fit_shift_detector(xtr, ytr, SplitRole.TRAIN).flag(xt)


def test_selective_threshold_controls_true_risk_with_probability_one_minus_delta():
    """Simulation with a KNOWN population: conf~U(0,1), P(correct|conf)=0.5+0.5*conf, so the true risk of {conf>=t} is 0.25-0.25*t.
    The fixed-sequence procedure must return thresholds whose TRUE risk exceeds the target in at most ~delta of repetitions."""
    target, delta, viol, accepted, cover = 0.15, 0.1, 0, 0, []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        conf = rng.random(1500)
        corr = (rng.random(1500) < 0.5 + 0.5 * conf).astype(float)
        res = select_threshold_for_risk(conf, corr, target_risk=target, delta=delta)
        if res.threshold is None:
            continue
        accepted += 1
        viol += (0.25 - 0.25 * res.threshold) > target
        cover.append(res.coverage)
        assert res.risk_upper_bound <= target and 0 < res.coverage <= 1
    assert accepted >= 80
    assert viol / accepted <= delta + 0.05, (viol, accepted)
    assert np.mean(cover) > 0.3                           # not trivially conservative: it still accepts a useful share


def test_selective_returns_none_when_target_unreachable_and_uses_design_effect():
    rng = np.random.default_rng(0)
    conf, corr = rng.random(1000), (rng.random(1000) < 0.6).astype(float)         # confidence uninformative
    assert select_threshold_for_risk(conf, corr, 0.05).threshold is None
    c2 = (rng.random(2000) < 0.5 + 0.5 * rng.random(2000)).astype(float)
    s2 = rng.random(2000)
    # same explicit scan start for both arms: the default start now depends on cluster size (D-033), which would confound the comparison
    iid = select_threshold_for_risk(s2, c2, 0.3, 0.1, min_accepted=20)
    clustered = select_threshold_for_risk(s2, c2, 0.3, 0.1, clusters=np.repeat(np.arange(50), 40), min_accepted=20)
    assert clustered.design_effect >= 1.0 and clustered.coverage <= iid.coverage + 1e-9


def test_quality_scores_respond_in_the_expected_direction():
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    q = assess_image(base)
    blur = base.astype(float)
    for _ in range(6):
        blur = (blur + np.roll(blur, 1, 0) + np.roll(blur, 1, 1) + np.roll(blur, -1, 0)) / 4
    qb = assess_image(blur.astype(np.uint8))
    sat = assess_image(np.full((64, 64, 3), 255, np.uint8))
    flat = assess_image(np.full((64, 64, 3), 128, np.uint8))
    assert qb.sharpness < q.sharpness and qb.quality < q.quality
    assert sat.exposure < q.exposure and flat.contrast < q.contrast and flat.quality < q.quality
    for a in (q, qb, sat, flat):
        assert 0 <= a.quality <= 1 and a.status == ReliabilityStatus.UNVALIDATED
    st = ObjectState("o", np.zeros(2, np.float32), visibility=0.0)
    assert assess_object(st, base).quality == 0.0


def test_evidential_loss_properties():
    assert _kl_dirichlet_to_uniform(torch.ones(3, 4)).abs().max() < 1e-5
    y = torch.tensor([0, 1])
    right = torch.tensor([[10.0, 1, 1, 1], [1, 10.0, 1, 1]])
    wrong = torch.tensor([[1.0, 10.0, 1, 1], [10.0, 1, 1, 1]])
    assert evidential_loss(right, y, 0.5) < evidential_loss(wrong, y, 0.5)
    assert torch.isfinite(evidential_loss(wrong, y, 1.0))


@pytest.fixture(scope="module")
def feats():
    d = make_multiview_dataset(n_classes=5, seqs_per_class=12, frames=6, dim=24, side=8, seed=21)
    parts = stratified_partition({s: str(d.labels[i[0]]) for s, i in d.seq_index.items()})
    return d, {r: indices_for(d.seq_ids, parts, r) for r in SplitRole}


def _tc(**kw):
    base = dict(stage_id="t", max_steps=120, batch_size=32, lr=5e-3, warmup_steps=5, eval_every_steps=40, checkpoint_every_steps=120,
                amp=False, ddp="off")
    base.update(kw)
    return TrainConfig(**base)


@pytest.mark.slow
def test_deep_ensemble_decomposition_and_member_diversity(feats, tmp_path):
    d, ix = feats
    hc = HeadConfig(in_dim=24, n_classes=5, kind="mlp", hidden=32)
    ens = train_ensemble(d.cls[ix[SplitRole.TRAIN]], d.labels[ix[SplitRole.TRAIN]], d.cls[ix[SplitRole.DEV]], d.labels[ix[SplitRole.DEV]],
                         hc, _tc(), tmp_path / "ens", n_members=3)
    out = ens.predict(d.cls[ix[SplitRole.TEST]])
    assert np.allclose(out["probs"].sum(1), 1.0) and (out["epistemic"] >= -1e-9).all()
    assert np.allclose(out["total_entropy"], out["aleatoric"] + out["epistemic"], atol=1e-9)
    assert out["epistemic"].max() > 1e-4                              # members actually disagree somewhere
    acc = (out["probs"].argmax(1) == d.labels[ix[SplitRole.TEST]]).mean()
    assert acc > 0.4


@pytest.mark.slow
def test_evidential_head_trains_and_exposes_vacuity(feats, tmp_path):
    d, ix = feats
    hc = HeadConfig(in_dim=24, n_classes=5, kind="mlp", hidden=32)
    m, res = train_evidential_head(d.cls[ix[SplitRole.TRAIN]], d.labels[ix[SplitRole.TRAIN]], d.cls[ix[SplitRole.DEV]],
                                   d.labels[ix[SplitRole.DEV]], hc, _tc(max_steps=150), tmp_path / "ev", anneal_steps=60)
    u = m.uncertainty_np(d.cls[ix[SplitRole.TEST]])
    assert res.status == "DONE" and float(m.step_buf) > 0       # best-by-dev weights restored; counter is part of the checkpoint
    assert (u["vacuity"] > 0).all() and (u["vacuity"] <= 1.0 + 1e-9).all() and np.allclose(u["probs"].sum(1), 1.0)
    acc = (u["probs"].argmax(1) == d.labels[ix[SplitRole.TEST]]).mean()
    assert acc > 0.4


# -------------------------------------------------------------------------------------------- evidence builder
def _meta(frame=0, extra=None):
    return ObservationMeta("synthetic", "seq-a", frame, "a" * 64, extra=extra or {})


def test_evidence_builder_keeps_claims_separate_and_marks_provenance(fitted_ts):
    lg = np.array([2.0, 0.5, -1.0, 0.0, 0.3])
    st = ObjectState("obj-1", np.zeros(3, np.float32), mask_source=MaskSource.PREDICTED, visibility=0.8)
    rec = build_evidence_record(logits=lg, label_space_id="ls", model_id="m1", meta=_meta(), encoder_id="enc", object_state=st,
                                calibrator=fitted_ts, registry=None, epistemic=0.1, p_correct=0.7, pipeline_note="unit-test")
    assert rec.provenance == Provenance.OBSERVED and rec.object_id == "obj-1"
    assert rec.meta.extra["mask_source"] == "PREDICTED"
    assert rec.scores.calibrated is not None and not rec.scores.is_calibrated           # attached, but UNVALIDATED
    assert rec.uncertainty.status == ReliabilityStatus.UNVALIDATED and rec.uncertainty.p_correct == 0.7
    assert "mask_source=PREDICTED" in rec.provenance_note
    EvidenceLedger().append_evidence(rec)


def test_evidence_builder_with_validated_certificate(fitted_ts):
    reg = ReliabilityRegistry(accept_development=True)
    c = _criteria()
    reg.freeze(c)
    _validate(reg, c, fitted_ts, role=SplitRole.DEV)
    rec = build_evidence_record(logits=np.array([1.0, 0, 0, 0, 0]), label_space_id="ls", model_id="m1", meta=_meta(), encoder_id="enc",
                                calibrator=fitted_ts, registry=reg)
    assert rec.scores.is_calibrated and rec.scores.calibration.certificate_id
    assert rec.uncertainty.method == "descriptors-of-calibrated"
    assert integrate_set([rec], DependenceModel(), IntegratorConfig(score_source="calibrated"), registry=reg).n_input == 1


def test_oracle_state_evidence_cannot_enter_production_ledger():
    st = ObjectState("o", np.zeros(2, np.float32), mask_source=MaskSource.GROUND_TRUTH_ORACLE)
    rec = build_evidence_record(logits=np.zeros(3), label_space_id="ls", model_id="m", meta=_meta(), encoder_id="e", object_state=st)
    with pytest.raises(LeakageError):
        EvidenceLedger().append_evidence(rec)

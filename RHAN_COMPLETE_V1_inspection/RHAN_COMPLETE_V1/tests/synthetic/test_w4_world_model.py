"""W4 predictive world model: window integrity, provenance separation, baselines, uncertainty, W4-Action, EIG.

Everything here runs on SIMULATED data from ``rhan.simulator`` (no real images); claims are about the CODE's behaviour, never about
real-data performance.  Honest notes recorded by these tests (see IMPLEMENTATION_DECISIONS D-011): a linear ridge baseline on the
pose change is competitive with the learned model on this fixture, and the predicted spread does not rank per-window error.
"""
import dataclasses

import numpy as np
import pytest
import torch

from rhan.core.errors import LeakageError, ProvenanceError
from rhan.core.provenance import Provenance, SplitRole
from rhan.evidence import DependenceModel, IntegratorConfig, integrate_set
from rhan.ledger import EvidenceLedger
from rhan.simulator import ControlledViewWorld, collect_action_dataset
from rhan.training import TrainConfig
from rhan.world_model import (Persistence, PredictedObservation, PredictorConfig, RidgePose, TemporalAverage, WorldModel, assert_no_future_leakage,
                              audit_action_dataset, evaluate_world_model, make_windows, train_world_model,
                              trajectory_from_arrays, Step, ObjectTrajectory)
from rhan.world_model.eig import eig_features, fit_eig_head
from rhan.world_model.rollout import (hypothetical_record, mc_expected_entropy_reduction, what_if_belief)
from rhan.world_model.uncertainty import ResidualScale, WorldEnsemble, train_world_ensemble, uncertainty_validity

from fixtures import CLASSES, make_record


# ----------------------------------------------------------------------------- shared data
def _tc(stage, steps=500, seed=0):
    return TrainConfig(stage_id=stage, max_steps=steps, batch_size=64, lr=1e-3, warmup_steps=20, eval_every_steps=125,
                       checkpoint_every_steps=steps, amp=False, ddp="off", seed=seed)


@pytest.fixture(scope="module")
def sim():
    w = ControlledViewWorld(world_seed=1)
    dat = collect_action_dataset(w, 240, 12, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    rows = lambda lo, hi: np.where((eps >= lo) & (eps < hi))[0]
    mk = lambda r, **kw: make_windows(dat["features"], dat["poses"], dat["visibility"], dat["seq_ids"], dat["frame_ids"], r,
                                      history=4, max_ahead=1, seed=2, actions=dat["actions"], **kw)
    parts = {"train": mk(rows(0, 150)), "val": mk(rows(150, 180)), "calib": mk(rows(180, 210)), "test": mk(rows(210, 240))}
    return dat, parts, mk, rows


@pytest.fixture(scope="module")
def passive(sim, tmp_path_factory):
    _, p, _, _ = sim
    m, res = train_world_model(p["train"], p["val"], PredictorConfig(feat_dim=24, d_model=48, d_latent=12), _tc("w4p"),
                               tmp_path_factory.mktemp("w4p"))
    assert res.status == "DONE"
    return m


# ----------------------------------------------------------------------------- windows (fast)
def _signature_dataset(n_seq=6, T=8, D=5):
    """features[:,0]=sequence index, features[:,1]=global row id, features[:,2]=frame id — lets tests detect any mix-up."""
    feats, poses, vis, seqs, frames = [], [], [], [], []
    r = 0
    for s in range(n_seq):
        for t in range(T):
            f = np.zeros(D, np.float32); f[0], f[1], f[2] = s, r, t
            feats.append(f); poses.append(np.full(7, t, np.float32)); vis.append(1.0); seqs.append(f"q{s}"); frames.append(t); r += 1
    return np.array(feats), np.array(poses), np.array(vis, np.float32), np.array(seqs), np.array(frames)


def test_windows_never_contain_future_or_cross_sequences():
    F, P, V, S, FR = _signature_dataset()
    w = make_windows(F, P, V, S, FR, np.arange(len(F)), history=4, max_ahead=3, drop_prob=0.3, seed=3)
    assert_no_future_leakage(w)
    for i in range(len(w)):
        valid = w.hmask[i]
        assert (w.hx[i][valid][:, 0] == w.tx[i, 0]).all(), "history from a different sequence"
        assert (w.hx[i][valid][:, 2] < w.tx[i, 2]).all(), "history frame not strictly before the target frame"
        assert w.tx[i, 2] not in w.hx[i][valid][:, 2]
        assert (w.hdt[i][valid] > 0).all()
        assert w.last_x[i, 2] < w.tx[i, 2]


def test_planted_future_frame_is_detected():
    F, P, V, S, FR = _signature_dataset()
    w = make_windows(F, P, V, S, FR, np.arange(len(F)), history=3, max_ahead=2, seed=0)
    assert_no_future_leakage(w)
    bad = dataclasses.replace(w, hist_frames=w.hist_frames.copy())
    bad.hist_frames[0, 0] = bad.query_frame[0] + 1
    with pytest.raises(AssertionError):
        assert_no_future_leakage(bad)
    bad2 = dataclasses.replace(w, hdt=w.hdt.copy())
    bad2.hdt[0, 0] = -0.1
    bad2.hmask[0, 0] = True
    with pytest.raises(AssertionError):
        assert_no_future_leakage(bad2)


def test_windows_use_only_the_rows_of_the_selected_role():
    F, P, V, S, FR = _signature_dataset()
    rows = np.where(np.isin(S, ["q0", "q3"]))[0]
    w = make_windows(F, P, V, S, FR, rows, history=4, max_ahead=2, seed=0)
    used = set(w.hx[w.hmask][:, 1].astype(int)) | set(w.tx[:, 1].astype(int)) | set(w.last_x[:, 1].astype(int))
    assert used <= set(rows.tolist())
    assert set(np.unique(w.seq)) == {"q0", "q3"}


def test_windows_deterministic_and_dropout_keeps_min_history():
    F, P, V, S, FR = _signature_dataset()
    a = make_windows(F, P, V, S, FR, np.arange(len(F)), history=4, max_ahead=2, drop_prob=0.6, min_history=1, seed=5)
    b = make_windows(F, P, V, S, FR, np.arange(len(F)), history=4, max_ahead=2, drop_prob=0.6, min_history=1, seed=5)
    c = make_windows(F, P, V, S, FR, np.arange(len(F)), history=4, max_ahead=2, drop_prob=0.6, min_history=1, seed=6)
    for k in ("hx", "hmask", "tx", "qdt"):
        assert np.array_equal(getattr(a, k), getattr(b, k))
    assert not np.array_equal(a.hmask, c.hmask)
    assert (a.hmask.sum(1) >= 1).all()
    assert a.hmask.sum(1).min() < 4                    # dropout actually dropped something
    assert (a.qdt >= 1 / 10 - 1e-6).all()              # query gap measured from the last KEPT observation (missing frames widen it)


def test_actions_in_windows_are_the_sum_between_anchor_and_query(sim):
    dat, _, _, _ = sim
    rows = np.where(dat["seq_ids"] == "ep3")[0]
    w = make_windows(dat["features"], dat["poses"], dat["visibility"], dat["seq_ids"], dat["frame_ids"], rows, history=3, max_ahead=3,
                     actions=dat["actions"], seed=0)
    A = dat["actions"][rows]
    for i in range(len(w)):
        q_pos = int(np.where(dat["frame_ids"][rows] == w.query_frame[i])[0][0])
        a_pos = int(np.where(dat["frame_ids"][rows] == w.hist_frames[i][w.hmask[i]][-1])[0][0])
        assert np.allclose(w.act[i], A[a_pos + 1:q_pos + 1].sum(0), atol=1e-6)


def test_simulator_action_alignment_with_pose_change():
    """The action recorded before observation t is exactly what moved the camera between t-1 and t."""
    w = ControlledViewWorld(world_seed=2)
    o0 = w.reset(11, az0=1.0)
    a = np.array([0.5, 0.1])
    o1 = w.step(a)
    assert np.isclose(w.az, (1.0 + 0.5) % (2 * np.pi))
    assert not np.allclose(o0.pose, o1.pose)
    dat = collect_action_dataset(ControlledViewWorld(world_seed=2), 3, 5, "random", seed=0)
    first = np.where(np.char.endswith(dat["seq_ids"], "ep0"))[0][0]
    assert np.allclose(dat["actions"][first], 0)       # no action precedes the first frame of an episode
    assert (np.abs(dat["actions"][first + 1:first + 5]).sum(1) > 0).all()


# ----------------------------------------------------------------------------- provenance separation (fast)
def test_trajectory_provenance_and_ordering():
    with pytest.raises(ProvenanceError):
        ObjectTrajectory("o", Provenance.PREDICTED)
    t = ObjectTrajectory("o")
    s = Step(0, np.zeros(3, np.float32), np.zeros(7, np.float32))
    t.append(s)
    with pytest.raises(ValueError):
        t.append(dataclasses.replace(s, frame_id=0))
    with pytest.raises(ProvenanceError):
        t.append(dataclasses.replace(s, frame_id=1, provenance=Provenance.SIMULATED))
    with pytest.raises(ProvenanceError):
        t.append(dataclasses.replace(s, frame_id=1, provenance=Provenance.PREDICTED))
    sim_t = trajectory_from_arrays("o2", np.zeros((3, 3)), np.zeros((3, 7)), [0, 1, 2], provenance=Provenance.SIMULATED)
    assert len(sim_t) == 3


def _pred(D=24):
    return PredictedObservation("obj0", 7, np.zeros(D, np.float32), np.ones(D, np.float32), 0.8, model_id="wm")


def test_predicted_observation_can_never_become_evidence():
    p = _pred()
    assert p.provenance == Provenance.PREDICTED and p.reliability == "UNVALIDATED"
    with pytest.raises(ProvenanceError):
        p.as_evidence_record()


def test_hypothetical_record_refused_by_ledger_and_production_integrator_but_usable_for_what_if():
    p = _pred()
    h = hypothetical_record(p, p.mean, np.zeros(5), CLASSES.space_id, "head0", "s0", "t0")
    assert h.provenance == Provenance.PREDICTED
    with pytest.raises(ProvenanceError):
        EvidenceLedger().append_evidence(h)
    real, _ = make_record(1, "s0", 0, seed=1)
    with pytest.raises(ProvenanceError):
        integrate_set([real, h], DependenceModel(), IntegratorConfig())
    out = what_if_belief([real], [h], DependenceModel())
    assert np.isclose(out.belief.sum(), 1.0)
    # the production default is unchanged by calling what_if_belief
    assert IntegratorConfig().allowed_provenance == ("OBSERVED",)


def test_world_model_outputs_are_not_ledger_material(sim, passive):
    _, p, _, _ = sim
    mean, std, vis, z = passive.predict_np(p["test"])
    assert isinstance(mean, np.ndarray)                # plain arrays: nothing here is an EvidenceRecord
    with pytest.raises(ProvenanceError):
        PredictedObservation("o", 1, mean[0], std[0], float(vis[0])).as_evidence_record()


# ----------------------------------------------------------------------------- learned model vs baselines
@pytest.mark.slow
def test_learned_model_beats_persistence_and_is_compared_honestly_with_ridge(sim, passive):
    _, p, _, _ = sim
    te = p["test"]
    base = {"persistence": Persistence().fit(p["train"]), "temporal_average": TemporalAverage().fit(p["train"]),
            "ridge_pose": RidgePose().fit(p["train"])}
    preds = {k: v.predict(te) for k, v in base.items()}
    m, s, _, _ = passive.predict_np(te)
    preds["learned"] = (m, s)
    res = evaluate_world_model(preds, te, n_boot=300)
    d = res["learned"]["mse_diff_vs_persistence"]
    assert d["hi"] < 0, f"learned must beat persistence with the CI excluding zero: {d}"
    assert res["learned"]["mse"]["estimate"] < res["temporal_average"]["mse"]["estimate"]
    # honesty check, not a victory claim: the learned model is in the neighbourhood of the linear viewpoint model
    assert res["learned"]["mse"]["estimate"] < 1.15 * res["ridge_pose"]["mse"]["estimate"]


@pytest.mark.slow
def test_gru_variant_trains_and_beats_persistence(sim, tmp_path):
    _, p, _, _ = sim
    m, res = train_world_model(p["train"], p["val"], PredictorConfig(feat_dim=24, d_model=48, d_latent=12, kind="gru"), _tc("w4g", 400),
                               tmp_path)
    mean, std, vis, z = m.predict_np(p["test"])
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    assert ((mean - p["test"].tx) ** 2).mean() < ((p["test"].last_x - p["test"].tx) ** 2).mean()


def test_untrained_model_starts_at_persistence(sim):
    _, p, _, _ = sim
    m = WorldModel(PredictorConfig(feat_dim=24, d_model=16, d_latent=4))
    with pytest.raises(RuntimeError):
        m.predict_np(p["test"])                         # normaliser not fitted yet
    m.norm.fit(torch.from_numpy(p["train"].last_x), torch.from_numpy(p["train"].tx))
    mean, std, _, _ = m.predict_np(p["test"])
    assert np.allclose(mean, p["test"].last_x, atol=1e-5)


def test_padding_invariance_and_min_history_one(sim):
    _, p, mk, rows = sim
    m = WorldModel(PredictorConfig(feat_dim=24, d_model=16, d_latent=4, dropout=0.0))
    m.norm.fit(torch.from_numpy(p["train"].last_x), torch.from_numpy(p["train"].tx))
    for prm in list(m.mu.parameters()) + list(m.lv.parameters()):
        torch.nn.init.normal_(prm, std=0.1)             # make outputs depend on the encoder
    w = mk(rows(0, 20), drop_prob=0.5)
    base = m.predict_np(w)
    pad = ~w.hmask
    assert pad.any()
    w2 = dataclasses.replace(w, hx=w.hx.copy(), hpose=w.hpose.copy())
    w2.hx[pad] = 123.0
    w2.hpose[pad] = -9.0
    alt = m.predict_np(w2)
    assert np.allclose(base[0], alt[0], atol=1e-5) and np.allclose(base[1], alt[1], atol=1e-5)
    one = mk(rows(0, 20), drop_prob=0.0)
    one = one.subset(np.where(one.hmask.sum(1) == 1)[0])
    assert len(one) > 0 and np.isfinite(m.predict_np(one)[0]).all()


def test_passive_prediction_depends_on_the_query_pose(sim, passive):
    _, p, _, _ = sim
    te = p["test"]
    a = passive.predict_np(te)[0]
    shifted = dataclasses.replace(te, qpose=te.qpose[np.random.default_rng(0).permutation(len(te))])
    b = passive.predict_np(shifted)[0]
    assert np.abs(a - b).mean() > 1e-3


# ----------------------------------------------------------------------------- uncertainty
def test_residual_scale_requires_calib_role():
    mean, std, tgt = np.zeros((10, 3)), np.ones((10, 3)), np.random.default_rng(0).normal(0, 2, (10, 3))
    for role in (SplitRole.TRAIN, SplitRole.DEV, SplitRole.TEST):
        with pytest.raises(LeakageError):
            ResidualScale().fit(mean, std, tgt, role, "x")
    rs = ResidualScale().fit(mean, std, tgt, SplitRole.CALIB, "calib-v1")
    assert rs.scale > 1.0 and rs.fit_data_id == "calib-v1"
    assert np.allclose(rs.apply(std), std * rs.scale)


@pytest.mark.slow
def test_calibrated_intervals_are_near_nominal_on_heldout_windows(sim, passive):
    _, p, _, _ = sim
    mc, sc, _, _ = passive.predict_np(p["calib"])
    rs = ResidualScale().fit(mc, sc, p["calib"].tx, SplitRole.CALIB, "calib")
    mt, st, _, _ = passive.predict_np(p["test"])
    v = uncertainty_validity(mt, rs.apply(st), p["test"].tx)
    assert abs(v["coverage"] - 0.95) < 0.04, v
    assert 0.7 < v["z2_mean"] < 1.4, v


@pytest.mark.slow
def test_ensemble_decomposes_uncertainty(sim, tmp_path):
    _, p, _, _ = sim
    ens = train_world_ensemble(p["train"], p["val"], PredictorConfig(feat_dim=24, d_model=32, d_latent=8), _tc("w4e", 250), tmp_path,
                               n_members=2)
    out = ens.predict(p["test"])
    assert np.allclose(out["std"] ** 2, out["aleatoric_std"] ** 2 + out["epistemic_std"] ** 2, rtol=1e-4, atol=1e-8)
    assert out["epistemic_std"].mean() > 0 and out["member_means"].shape[0] == 2
    with pytest.raises(ValueError):
        WorldEnsemble([ens.members[0]])


# ----------------------------------------------------------------------------- W4-Action
def test_action_audit_accepts_random_and_rejects_confounded_data():
    w = ControlledViewWorld(world_seed=3)
    rnd = collect_action_dataset(w, 60, 10, "random", seed=0)
    ok = audit_action_dataset(rnd["actions"][rnd["actions"].any(1)], rnd["prev_state"][rnd["actions"].any(1)], w.action_spec)
    assert ok.identifiable, ok.reasons
    conf = collect_action_dataset(ControlledViewWorld(world_seed=3), 60, 10, "confounded", seed=0)
    msk = conf["actions"].any(1)
    bad = audit_action_dataset(conf["actions"][msk], conf["prev_state"][msk], w.action_spec)
    assert not bad.identifiable and bad.nonlinear_cv_r2 > 0.5
    assert bad.linear_r2 < 0.2, "this confounding is invisible to a linear audit — the nonlinear held-out check is what catches it"
    assert abs(ok.nonlinear_cv_r2) < 0.2 and abs(ok.linear_r2) < 0.2
    const = audit_action_dataset(np.zeros((50, 2)), rnd["prev_state"][:50], w.action_spec)
    assert not const.identifiable and any("constant" in r for r in const.reasons)


def test_action_model_requires_actions_and_reports_mode(sim):
    _, p, _, _ = sim
    cfg = PredictorConfig(feat_dim=24, d_model=16, d_latent=4, action_dim=2, use_query_pose=False)
    assert cfg.mode == "action" and PredictorConfig(feat_dim=24).mode == "passive"
    m = WorldModel(cfg)
    m.norm.fit(torch.from_numpy(p["train"].last_x), torch.from_numpy(p["train"].tx))
    no_act = dataclasses.replace(p["test"], act=None)
    with pytest.raises(ValueError):
        m.predict_np(no_act)


@pytest.mark.slow
def test_action_conditioning_is_used_and_helps(sim, tmp_path):
    _, p, _, _ = sim
    cfg = PredictorConfig(feat_dim=24, d_model=48, d_latent=12, action_dim=2, use_query_pose=False)
    m, res = train_world_model(p["train"], p["val"], cfg, _tc("w4a", 600), tmp_path)
    te = p["test"]
    mean = m.predict_np(te)[0]
    mse = ((mean - te.tx) ** 2).mean()
    persist = ((te.last_x - te.tx) ** 2).mean()
    assert mse < persist, (mse, persist)
    shuf = dataclasses.replace(te, act=te.act[np.random.default_rng(0).permutation(len(te))])
    mse_shuf = ((m.predict_np(shuf)[0] - te.tx) ** 2).mean()
    assert mse_shuf > 1.05 * mse, "shuffling the actions must hurt: the model has to be using them"


# ----------------------------------------------------------------------------- expected information (model-based)
def _logits_fn(rng, C=5, D=24, scale=1.0):
    Wc = rng.normal(0, 1, (D, C)) * scale
    return lambda x: np.atleast_2d(x) @ Wc if np.ndim(x) > 1 else x @ Wc


def test_mc_expected_entropy_reduction_is_deterministic_and_rewards_agreement():
    """MODEL-BASED quantity (documented limitation, D-011): it rewards forecasts that CONFIRM the current belief and penalises ones that
    contradict it; a flat forecast slightly dilutes the pooled score.  It is therefore not a Bayesian information gain."""
    rng = np.random.default_rng(0)
    real = [make_record(2, "s0", t, strength=3.0, noise=0.5, seed=t)[0] for t in range(3)]
    p = PredictedObservation("obj0", 5, rng.normal(0, 1, 24), np.full(24, 0.1), 0.9, model_id="wm")
    run = lambda fn, **k: mc_expected_entropy_reduction(real, p, fn, CLASSES.space_id, "head0", DependenceModel(), "s0", seed=3, **k)
    agree = lambda x: np.eye(5)[2] * 4.0
    contra = lambda x: np.eye(5)[4] * 4.0
    flat = lambda x: np.zeros(5)
    a, a2 = run(agree, n_samples=4), run(agree, n_samples=4)
    assert a == a2 and a["kind"] == "model-based-expected-entropy-reduction"
    e_agree, e_flat, e_contra = a["eig"], run(flat, n_samples=4)["eig"], run(contra, n_samples=4)["eig"]
    assert e_agree > 0.2 > e_flat > e_contra                       # confirm > dilute > contradict
    assert abs(e_flat) < 0.15


def test_what_if_never_writes_to_a_ledger_and_leaves_real_belief_unchanged():
    rng = np.random.default_rng(1)
    led = EvidenceLedger()
    recs = [make_record(1, "s0", t, seed=t)[0] for t in range(3)]
    for r in recs:
        led.append_evidence(r)
    n_before = len(led.entries) if hasattr(led, "entries") else None
    before = integrate_set(recs, DependenceModel(), IntegratorConfig()).belief
    p = PredictedObservation("obj0", 5, rng.normal(0, 1, 24), np.full(24, 0.1), 0.9, model_id="wm")
    mc_expected_entropy_reduction(recs, p, lambda x: np.eye(5)[1] * 3.0, CLASSES.space_id, "head0", DependenceModel(), "s0", n_samples=3)
    after = integrate_set(recs, DependenceModel(), IntegratorConfig()).belief
    assert np.array_equal(before, after)
    if n_before is not None:
        assert len(led.entries) == n_before


def test_eig_head_role_guard_and_recovers_a_planted_relation():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (400, 9))
    y = 0.5 * X[:, 0] - 0.3 * X[:, 3] + 0.1 * rng.normal(size=400)
    for role in (SplitRole.DEV, SplitRole.CALIB, SplitRole.TEST):
        with pytest.raises(LeakageError):
            fit_eig_head(X, y, role)
    head = fit_eig_head(X[:300], y[:300], SplitRole.TRAIN)
    pred = head.predict(X[300:])
    assert np.corrcoef(pred, y[300:])[0, 1] > 0.9
    f = eig_features(np.array([0.5, 0.3, 0.2]), 2.0, 0.8, 0.3, 0.1, np.zeros(7), np.ones((3, 7)), 0.2)
    assert f.shape == (9,) and np.isfinite(f).all()

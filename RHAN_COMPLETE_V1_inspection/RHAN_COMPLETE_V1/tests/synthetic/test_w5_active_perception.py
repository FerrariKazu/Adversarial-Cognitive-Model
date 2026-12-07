"""W5 active perception: hidden-information guarantees, budgets, equal conditions, gain consistency, policies, trust gate, provenance,
and (slow) policy comparisons on SIMULATED data.

What is and is not claimed: the comparisons below run on a designed simulator in which WHERE the camera looks changes how informative a
view is.  They test that the machinery exploits such structure when it exists and refuses to exploit forecast error; they say nothing about
real images.  Numbers from the probe runs are recorded in IMPLEMENTATION_DECISIONS.md (D-012).
"""
import dataclasses
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from rhan.core.errors import BudgetExceeded, LeakageError, ProvenanceError
from rhan.core.provenance import Decision, Provenance, SplitRole
from rhan.core.types import ClassSpace
from rhan.evaluation.stats import paired_cluster_bootstrap_diff
from rhan.evidence import DependenceModel, IntegratorConfig, integrate_set
from rhan.perception import fit_linear_probe
from rhan.simulator import ControlledViewWorld, collect_action_dataset
from rhan.training import TrainConfig
from rhan.active_perception import (Action, Budget, ClassConditionalObsModel, ConfidenceStop, ControlledCameraEnvironment,
                                    FixedScriptPolicy, FixedSweepPolicy, ForecastConfidencePolicy, GainEstimator, GreedyIGPolicy,
                                    MaxUncertaintyPolicy, OfflineReplayEnvironment, PolicyView, RandomPolicy, TrustGate, WorldModelAnnotator,
                                    WorldModelPolicy, assert_equal_conditions, compare_policies, fit_trust_prior, pool_from_dataset,
                                    run_episode, terminal_decision)
from rhan.active_perception.policies import Policy
from rhan.world_model import PredictorConfig, WorldModel, make_windows, train_world_model
from rhan.world_model.rollout import hypothetical_score_record, what_if_belief

C = 6
CS = ClassSpace(tuple(f"c{i}" for i in range(C)))
ACTIONS = [(da, de) for da in (-1.0, -0.6, 0.6, 1.0) for de in (-0.2, 0.0, 0.2)] + [(0.0, 0.0)]
STAY = len(ACTIONS) - 1


def world(**kw):
    return ControlledViewWorld(world_seed=1, n_classes=C, noise_sigma=1.0, vis_floor=0.05, vis_gain=0.95, **kw)


def ctrl_env(ctx, budget=4.0, **kw):
    return ControlledCameraEnvironment(world(), ACTIONS, ctx.score_fn, CS.space_id, C, Budget(budget, **kw))


def replay_env(ctx, seq="ep190", budget=6.0):
    return OfflineReplayEnvironment(pool_from_dataset(ctx.dat, seq), ctx.score_fn, CS.space_id, C, Budget(budget))


class FakeAnnotator:
    """Deterministic pseudo-signals (no model): enough to exercise signal-consuming policies."""

    def annotate(self, view):
        out = {}
        for c in view.candidates:
            r = np.random.default_rng(abs(hash((view.episode_key, view.step, c.cid))) % (2 ** 31))
            out[c.cid] = {"pred_vis": float(r.uniform(0.2, 1)), "pred_feat_std": float(r.uniform()), "pred_conf": float(r.uniform()),
                          "pred_epi": 0.0}
        return out


@pytest.fixture(scope="module")
def ctx():
    dat = collect_action_dataset(world(), 230, 10, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    tr = np.where(eps < 160)[0]
    probe = fit_linear_probe(dat["features"][tr], dat["labels"][tr], C, l2=1e-1)
    score_fn = lambda x: probe.logits(x)
    obs = ClassConditionalObsModel(4).fit(score_fn(dat["features"][tr]), dat["labels"][tr], dat["visibility"][tr], SplitRole.TRAIN, "tr")
    return SimpleNamespace(dat=dat, eps=eps, score_fn=score_fn, obs=obs, tr=tr, probe=probe)


# ----------------------------------------------------------------------------- hidden information
def _run_random_replay(ctx, pool, seed=3):
    env = OfflineReplayEnvironment(pool, ctx.score_fn, CS.space_id, C, Budget(6.0))
    pol = RandomPolicy(seed)
    view = env.reset(1, "k")
    pol.start_episode("k")
    hashes, cids = [view.content_hash()], []
    while not env.done:
        a = pol.act(view)
        cids.append(a.cid)
        view = env.step(a)
        hashes.append(view.content_hash())
    initial = (env._acquired - set(cids)).pop()
    return hashes, cids, initial


def test_policy_view_is_independent_of_unacquired_views_and_of_the_label(ctx):
    pool = pool_from_dataset(ctx.dat, "ep200")
    h1, cids, initial = _run_random_replay(ctx, pool)
    hidden = [j for j in range(len(pool.features)) if j not in set(cids) and j != initial]
    assert hidden, "fixture must leave some views unacquired"
    f2, v2, q2 = pool.features.copy(), pool.visibility.copy(), pool.quality.copy()
    f2[hidden] += 7.0
    v2[hidden], q2[hidden] = 0.01, 0.05
    pool2 = dataclasses.replace(pool, features=f2, visibility=v2, quality=q2, label=(pool.label + 1) % C)
    h2, cids2, _ = _run_random_replay(ctx, pool2)
    assert cids2 == cids and h2 == h1, "a policy view changed when only hidden views / the label changed"
    # power check: changing an ACQUIRED view must change what the policy sees
    f3 = pool.features.copy()
    f3[cids[0]] += 7.0
    h3, _, _ = _run_random_replay(ctx, dataclasses.replace(pool, features=f3))
    assert h3 != h1


def test_policy_interface_cannot_reach_labels_or_environment():
    fields = {f.name for f in dataclasses.fields(PolicyView)}
    assert not ({"label", "truth", "env", "world", "pool", "hidden"} & fields)
    assert list(inspect.signature(Policy.act).parameters) == ["self", "view"]
    assert not hasattr(PolicyView, "evaluator_truth")


def test_annotator_reads_only_acquired_history(ctx):
    d = ctx.dat
    mk = lambda r: make_windows(d["features"], d["poses"], d["visibility"], d["seq_ids"], d["frame_ids"], r, history=4, max_ahead=1, seed=2)
    w = mk(ctx.tr)
    import torch
    m = WorldModel(PredictorConfig(feat_dim=24, d_model=16, d_latent=4, dropout=0.0))
    m.norm.fit(torch.from_numpy(w.last_x), torch.from_numpy(w.tx))
    for prm in list(m.mu.parameters()) + list(m.lv.parameters()) + list(m.vis.parameters()):
        torch.nn.init.normal_(prm, std=0.2)
    ann = WorldModelAnnotator(m, ctx.score_fn)
    pool = pool_from_dataset(d, "ep201")
    _, cids, initial = _run_random_replay(ctx, pool)
    first = cids[0]
    hidden = [j for j in range(len(pool.features)) if j not in (first, initial)]
    f2, v2 = pool.features.copy(), pool.visibility.copy()
    f2[hidden] += 9.0
    v2[hidden] = 0.01                                        # everything NOT acquired is corrupted; acquired views are untouched
    sig = []
    for p in (pool, dataclasses.replace(pool, features=f2, visibility=v2, label=0)):
        env = OfflineReplayEnvironment(p, ctx.score_fn, CS.space_id, C, Budget(6.0))
        view = env.reset(1, "k")
        view = env.step(Action.observe(first))
        sig.append(ann.annotate(view))
    assert sig[0] == sig[1], "world-model signals depended on unacquired data"


# ----------------------------------------------------------------------------- budgets and equal conditions
def test_budget_enforced_before_any_state_change(ctx):
    env = ctrl_env(ctx, budget=2.2)
    view = env.reset(1, "b")
    costs = {c.cid: c.cost for c in view.candidates}
    assert costs[STAY] == pytest.approx(1.0) and max(costs.values()) > 1.4
    view = env.step(Action.observe(STAY))
    assert env.spent == pytest.approx(1.0)
    assert {c.cid for c in view.candidates} == {STAY}, "only affordable candidates are offered"
    n_rec, n_led, spent, steps = len(env.records), len(env.ledger), env.spent, env.steps
    with pytest.raises(BudgetExceeded):
        env.step(Action.observe(0))                                 # d_az=-1: cost 1.5 > remaining 1.2
    assert (len(env.records), len(env.ledger), env.spent, env.steps) == (n_rec, n_led, spent, steps)
    env.step(Action.observe(STAY))
    assert env.done and env.stop_reason == "budget-exhausted" and env.spent <= 2.2 + 1e-9
    with pytest.raises(RuntimeError):
        env.step(Action.observe(STAY))


def test_max_steps_unknown_and_duplicate_candidates(ctx):
    env = ctrl_env(ctx, budget=100.0, max_steps=2)
    env.reset(1, "s")
    env.step(Action.observe(STAY)); env.step(Action.observe(STAY))
    assert env.done and env.steps == 2
    with pytest.raises(ValueError):
        ctrl_env(ctx).reset(1, "x") and None
        e = ctrl_env(ctx); e.reset(1, "x"); e.step(Action.observe(999))
    r = replay_env(ctx)
    v = r.reset(1, "r")
    cid = v.candidates[0].cid
    r.step(Action.observe(cid))
    with pytest.raises(ValueError):
        r.step(Action.observe(cid))                                 # a recorded view can be acquired once


def test_equal_conditions_hash_and_guard(ctx):
    a, b = ctrl_env(ctx, 4.0), ctrl_env(ctx, 4.0)
    a.reset(7, "k"); b.reset(7, "k")
    assert a.condition_hash == b.condition_hash
    c, d = ctrl_env(ctx, 5.0), ctrl_env(ctx, 4.0)
    c.reset(7, "k"); d.reset(8, "k")
    assert c.condition_hash != a.condition_hash and d.condition_hash != a.condition_hash
    r1 = run_episode(ctrl_env(ctx), RandomPolicy(0), 3, "k")
    r2 = run_episode(ctrl_env(ctx), RandomPolicy(1), 3, "k")
    assert_equal_conditions({"a": [r1], "b": [r2]})
    r3 = run_episode(ctrl_env(ctx, 5.0), RandomPolicy(0), 3, "k")
    with pytest.raises(LeakageError):
        assert_equal_conditions({"a": [r1], "b": [r3]})


def test_initial_view_is_identical_across_policies_and_costs_nothing(ctx):
    res = [run_episode(ctrl_env(ctx), p, 11, "k", annotator=FakeAnnotator()) for p in (RandomPolicy(0), FixedSweepPolicy(), MaxUncertaintyPolicy())]
    assert len({r.belief_trace[0].round(12).tobytes() for r in res}) == 1
    assert all(r.spent <= 4.0 + 1e-9 for r in res)


# ----------------------------------------------------------------------------- gain estimation
def test_fast_gain_matches_the_integrator_exactly(ctx):
    env = ctrl_env(ctx, 8.0)
    view = env.reset(5, "g")
    for cid in (3, 7):
        view = env.step(Action.observe(cid))
    dep, cfg = DependenceModel(), IntegratorConfig()
    est = GainEstimator(view, dep, cfg, ctx.obs, n_samples=16, seed=1)
    rng = np.random.default_rng(0)
    for cand in view.candidates[:5]:
        for _ in range(3):
            logits = rng.normal(0, 2, C)
            fast = est.belief_for(cand, logits)
            hyp = hypothetical_score_record(logits, view.label_space_id, "gain-template", view.records[0].meta.sequence_id, cand.frame_id,
                                            cand.camera, est.q_mean, view.records[0].object_id, digest=f"x|{cand.cid}")
            slow = what_if_belief(list(view.records), [hyp], dep, dataclasses.replace(cfg, allowed_provenance=("SIMULATED",)), n_classes=C).belief
            assert np.allclose(fast, slow, atol=1e-10), (cand.cid, fast, slow)
    # the expectation equals the brute-force average over the SAME common random numbers
    cand = view.candidates[2]
    S = ctx.obs.sample(est.y, 0.7, est.u)
    brute = np.mean([-(np.clip(est.belief_for(cand, s), 1e-12, 1) * np.log(np.clip(est.belief_for(cand, s), 1e-12, 1))).sum() for s in S])
    assert est.expected_entropy(cand, 0.7) == pytest.approx(brute, abs=1e-9)


def test_gain_is_redundancy_aware(ctx):
    """Re-observing from the same pose adds less expected information than a distant viewpoint (dependence model, no features)."""
    env = ctrl_env(ctx, 8.0)
    view = env.reset(2, "d")
    est = GainEstimator(view, DependenceModel(), IntegratorConfig(), ctx.obs, n_samples=64, seed=0)
    by = {c.cid: c for c in view.candidates}
    g_stay = est.gain(by[STAY])
    g_far = np.mean([est.gain(by[k]) for k in (0, 9, 10, 11)])     # |d_az| >= 0.6 moves
    assert g_far > g_stay, (g_far, g_stay)


def test_observation_model_is_train_only_and_deterministic(ctx):
    d = ctx.dat
    m = ClassConditionalObsModel(4)
    for role in (SplitRole.DEV, SplitRole.CALIB, SplitRole.TEST):
        with pytest.raises(LeakageError):
            m.fit(ctx.score_fn(d["features"][ctx.tr]), d["labels"][ctx.tr], d["visibility"][ctx.tr], role, "x")
    a = ctx.obs.sample(np.arange(C), 0.8, np.full(C, 0.3))
    b = ctx.obs.sample(np.arange(C), 0.8, np.full(C, 0.3))
    assert np.array_equal(a, b) and a.shape == (C, C)
    assert np.allclose(a.mean(1), 0, atol=1e-9)                       # centred log-scores


# ----------------------------------------------------------------------------- policies
def test_random_policy_is_deterministic_per_episode_and_varies_across_episodes(ctx):
    seq = lambda seed, key: [s.cid for s in run_episode(ctrl_env(ctx, 8.0), RandomPolicy(seed), 4, key).steps]
    assert seq(0, "k") == seq(0, "k")
    assert seq(0, "k") != seq(0, "other") or seq(1, "k") != seq(0, "k")


def test_fixed_policies_ignore_beliefs_and_follow_their_rule(ctx):
    r = replay_env(ctx, "ep191", budget=5.0)
    view = r.reset(2, "k")
    sweep = FixedSweepPolicy()
    a = sweep.act(view)
    nov = [c.novelty for c in view.candidates]
    assert a.cid == view.candidates[int(np.argmax(nov))].cid
    script = FixedScriptPolicy([5, 2, 9], reusable=False)
    avail = {c.cid for c in view.candidates}
    first = next(c for c in [5, 2, 9] if c in avail)
    assert script.act(view).cid == first
    cyc = FixedScriptPolicy([STAY, 0], reusable=True)
    cv = ctrl_env(ctx, 8.0).reset(1, "k")
    assert cyc.act(cv).cid == STAY
    assert cyc.act(dataclasses.replace(cv, step=1)).cid == 0


def test_signal_policies_need_signals_and_pick_the_argmax(ctx):
    view = ctrl_env(ctx).reset(3, "s")
    for pol in (MaxUncertaintyPolicy(), ForecastConfidencePolicy()):
        with pytest.raises(ValueError):
            pol.act(view)
    v2 = view.with_signals({c.cid: {"pred_feat_std": float(c.cid == 4), "pred_conf": float(c.cid == 6)} for c in view.candidates})
    assert MaxUncertaintyPolicy().act(v2).cid == 4 and ForecastConfidencePolicy().act(v2).cid == 6


def test_world_model_policy_with_zero_trust_is_exactly_the_model_free_policy(ctx):
    ann = FakeAnnotator()
    for s in range(6):
        g = run_episode(ctrl_env(ctx, 6.0), GreedyIGPolicy(ctx.obs, n_samples=16), s, f"e{s}", annotator=ann)
        w = run_episode(ctrl_env(ctx, 6.0), WorldModelPolicy(ctx.obs, n_samples=16, trust=TrustGate(0.0)), s, f"e{s}", annotator=ann)
        assert [x.cid for x in g.steps] == [x.cid for x in w.steps]
        assert np.array_equal(g.belief, w.belief)
    diffs = 0
    for s in range(6):
        g = run_episode(ctrl_env(ctx, 6.0), GreedyIGPolicy(ctx.obs, n_samples=16), s, f"e{s}", annotator=ann)
        w = run_episode(ctrl_env(ctx, 6.0), WorldModelPolicy(ctx.obs, n_samples=16, trust=TrustGate(1.0, prior_weight=1e9)), s, f"e{s}", annotator=ann)
        diffs += [x.cid for x in g.steps] != [x.cid for x in w.steps]
    assert diffs > 0, "with full trust the signal must change decisions (otherwise the equality above proves nothing)"


def test_trust_gate_dynamics_and_prior_fitting():
    g = TrustGate(prior_tau=0.8)
    assert g.tau() == pytest.approx(0.8)
    for _ in range(9):
        g.update(predicted=0.9, realised=0.1, marginal=0.5)           # model worse than the marginal predictor
    assert g.tau() == pytest.approx(0.8 * 3 / 12)
    g2 = TrustGate(prior_tau=0.2)
    for _ in range(30):
        g2.update(predicted=0.5, realised=0.5, marginal=0.3)           # model exact in this episode ...
    assert g2.tau() == pytest.approx(0.2)                              # ... but online evidence never raises trust above the CALIB prior
    g3 = TrustGate(prior_tau=0.9)
    for _ in range(30):
        g3.update(predicted=0.5, realised=0.5, marginal=0.3)
    assert g3.tau() == pytest.approx(0.9)
    g2.reset()
    assert g2.tau() == pytest.approx(0.2)
    truth = np.array([0.2, 0.25, 0.3, 0.35, 0.8, 0.85, 0.9, 0.95])
    pred = np.array([0.35, 0.3, 0.25, 0.2, 0.95, 0.9, 0.85, 0.8])      # right group level, REVERSED within groups
    groups = np.array([0] * 4 + [1] * 4)
    marg = np.full(8, 0.55)
    assert fit_trust_prior(pred, truth, marg, SplitRole.CALIB) > 0.4   # average error alone would trust it
    assert fit_trust_prior(pred, truth, marg, SplitRole.CALIB, groups=groups) == 0.0   # ranking skill catches it
    assert fit_trust_prior(truth, truth, marg, SplitRole.CALIB, groups=groups) == pytest.approx(1.0)
    for role in (SplitRole.TRAIN, SplitRole.DEV, SplitRole.TEST):
        with pytest.raises(LeakageError):
            fit_trust_prior(pred, truth, marg, role)


# ----------------------------------------------------------------------------- stop / abstain
def test_terminal_decision_thresholds():
    from rhan.belief.engine import DecisionConfig
    cfg = DecisionConfig()
    assert terminal_decision(np.array([0.95, 0.03, 0.02]), 3.0, cfg)[0] == Decision.ACCEPT
    assert terminal_decision(np.array([0.95, 0.03, 0.02]), 1.0, cfg)[0] == Decision.ABSTAIN          # n_eff too small
    assert terminal_decision(np.array([0.6, 0.3, 0.1]), 3.0, cfg)[0] == Decision.ABSTAIN             # not confident
    assert terminal_decision(np.array([0.5, 0.49, 0.01]), 3.0, cfg)[0] == Decision.ABSTAIN
    assert terminal_decision(np.array([0.2, 0.7, 0.1]), 3.0, DecisionConfig(tau_accept=0.6, margin_min=0.5))[1] == 1


def test_confidence_stop_ends_episodes_early_without_exceeding_budget(ctx):
    from rhan.belief.engine import DecisionConfig
    easy = DecisionConfig(tau_accept=0.5, margin_min=0.3, n_eff_min=1.0)
    full = run_episode(ctrl_env(ctx, 9.0), RandomPolicy(0), 3, "k")
    early = run_episode(ctrl_env(ctx, 9.0), RandomPolicy(0), 3, "k", stop_rule=ConfidenceStop(easy), decision_cfg=easy)
    assert early.n_acq <= full.n_acq and early.spent <= full.spent
    assert early.stop_reason.startswith("stop-rule") or early.n_acq == full.n_acq
    ns = [run_episode(ctrl_env(ctx, 9.0), RandomPolicy(0), s, f"k{s}", stop_rule=ConfidenceStop(easy), decision_cfg=easy).n_acq for s in range(12)]
    assert min(ns) < max(run_episode(ctrl_env(ctx, 9.0), RandomPolicy(0), s, f"k{s}").n_acq for s in range(12)), "early stopping never fired"


# ----------------------------------------------------------------------------- provenance
def test_env_evidence_keeps_its_provenance_and_predictions_never_enter(ctx):
    env = ctrl_env(ctx, 6.0)
    run_episode(env, RandomPolicy(0), 2, "p")
    assert {r.provenance for r in env.records} == {Provenance.SIMULATED}
    assert len(env.ledger) == len(env.records) == env.steps + 1 and env.verify()
    hyp = hypothetical_score_record(np.zeros(C), CS.space_id, "m", "p", 99, None, 0.7, None, digest="h")
    with pytest.raises(ProvenanceError):
        env.ledger.append_evidence(hyp)
    with pytest.raises(ProvenanceError):
        integrate_set([hyp], DependenceModel(), env.integ_cfg, n_classes=C)
    rep = replay_env(ctx)
    run_episode(rep, RandomPolicy(0), 2, "q")
    assert {r.provenance for r in rep.records} == {Provenance.OBSERVED} and rep.verify()
    with pytest.raises(ProvenanceError):
        rep.ledger.append_evidence(dataclasses.replace(env.records[0]))        # SIMULATED record into an OBSERVED ledger


def test_same_policies_run_on_replay_and_controlled_environments(ctx):
    for make in (lambda: ctrl_env(ctx, 5.0), lambda: replay_env(ctx, "ep192", 5.0)):
        for pol in (RandomPolicy(0), FixedSweepPolicy(), GreedyIGPolicy(ctx.obs, n_samples=8), MaxUncertaintyPolicy()):
            env = make()
            r = run_episode(env, pol, 4, "k", annotator=FakeAnnotator())
            assert r.n_acq >= 1 and r.spent <= 5.0 + 1e-9 and np.isclose(r.belief.sum(), 1.0) and env.verify()
            assert len(r.steps) == r.n_acq and all(s.cost > 0 for s in r.steps)


def test_run_episode_is_reproducible(ctx):
    a = run_episode(ctrl_env(ctx, 6.0), GreedyIGPolicy(ctx.obs, n_samples=16), 9, "k")
    b = run_episode(ctrl_env(ctx, 6.0), GreedyIGPolicy(ctx.obs, n_samples=16), 9, "k")
    assert a.trace_hash == b.trace_hash and a.belief.tobytes() == b.belief.tobytes()


# ----------------------------------------------------------------------------- slow: comparisons on simulated data
@pytest.fixture(scope="module")
def big(tmp_path_factory):
    w = world()
    dat = collect_action_dataset(w, 1000, 12, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    rows = lambda lo, hi: np.where((eps >= lo) & (eps < hi))[0]
    tr, va, ca = rows(0, 720), rows(720, 800), rows(800, 900)
    probe = fit_linear_probe(dat["features"][tr], dat["labels"][tr], C, l2=1e-1)
    score_fn = lambda x: probe.logits(x)
    obs = ClassConditionalObsModel(4).fit(score_fn(dat["features"][tr]), dat["labels"][tr], dat["visibility"][tr], SplitRole.TRAIN, "tr")
    mk = lambda r, ahead=1, seed=2: make_windows(dat["features"], dat["poses"], dat["visibility"], dat["seq_ids"], dat["frame_ids"], r,
                                                 history=4, max_ahead=ahead, seed=seed)
    wtr, wva = mk(tr), mk(va)
    tc = TrainConfig(stage_id="w5t", max_steps=1500, batch_size=64, lr=1e-3, warmup_steps=20, eval_every_steps=375,
                     checkpoint_every_steps=1500, amp=False, ddp="off")
    wm, res = train_world_model(wtr, wva, PredictorConfig(feat_dim=24, d_model=64, d_latent=12), tc, tmp_path_factory.mktemp("w5wm"),
                                vis_weight=1.0)
    assert res.status == "DONE"
    wc = mk(ca, ahead=4, seed=3)
    _, _, vc, _ = wm.predict_np(wc)
    grp = np.array([f"{s}|{hf[hf >= 0].max()}" for s, hf in zip(wc.seq, wc.hist_frames)])
    prior = fit_trust_prior(vc, wc.tvis, np.full(len(wc), wtr.tvis.mean()), SplitRole.CALIB, groups=grp)
    return SimpleNamespace(dat=dat, score_fn=score_fn, obs=obs, wm=wm, prior=prior, ann=WorldModelAnnotator(wm, score_fn))


class OracleVisAnnotator:
    """TEST-ONLY: reports the simulator's hidden visibility as the 'prediction' (the headroom a perfect world model would give)."""

    def __init__(self, env_ref):
        self.env_ref = env_ref

    def annotate(self, view):
        env = self.env_ref[0]
        w = env._ControlledCameraEnvironment__world
        return {c.cid: {"pred_vis": w._visibility(*env._after(env.actions[c.cid])), "pred_feat_std": 0.0, "pred_conf": 0.0, "pred_epi": 0.0}
                for c in view.candidates}


class AdversarialAnnotator(OracleVisAnnotator):
    """TEST-ONLY: forecasts that are confidently WRONG — the worst views look best."""

    def annotate(self, view):
        out = super().annotate(view)
        return {k: {"pred_vis": 1.0 - v["pred_vis"] + 0.05, "pred_feat_std": 0.0, "pred_conf": 1.0 - v["pred_vis"], "pred_epi": 0.0}
                for k, v in out.items()}


def _paired(results_a, results_b, f):
    keys = np.array([r.episode_key for r in results_a])
    return paired_cluster_bootstrap_diff(np.array([f(r) for r in results_a], float), np.array([f(r) for r in results_b], float), keys,
                                         n_boot=400, seed=0)


def _compare(big, ann, policies, n=80, budget=8.0, seed0=11000):
    mk = lambda s, k: ControlledCameraEnvironment(world(), ACTIONS, big.score_fn, CS.space_id, C, Budget(budget))
    return compare_policies(mk, policies, list(range(seed0, seed0 + n)), annotator=ann, n_boot=300)


@pytest.mark.slow
def test_world_model_policy_direction_and_noninferiority_with_a_trained_world_model(big):
    """Sanity, NOT a significance claim: with n=80 episodes the effect of a trained W4 on view selection is of the order of the sampling
    error (see D-012 for the larger-n probe).  The mechanism is tested with oracle signals below, where the effect is large."""
    pols = {"random": lambda: RandomPolicy(0), "greedy_ig": lambda: GreedyIGPolicy(big.obs, n_samples=24),
            "world_model": lambda: WorldModelPolicy(big.obs, n_samples=24, trust=TrustGate(big.prior))}
    rep = _compare(big, big.ann, pols)
    print("\n" + rep.table())
    R = rep.results
    vis = _paired(R["world_model"], R["random"], lambda r: r.acq_visibility)
    nll = _paired(R["world_model"], R["random"], lambda r: r.nll)
    nll_g = _paired(R["world_model"], R["greedy_ig"], lambda r: r.nll)
    print(f"acquired visibility WM-random {vis.estimate:+.3f} [{vis.lo:+.3f},{vis.hi:+.3f}] | NLL WM-random {nll.estimate:+.3f} "
          f"[{nll.lo:+.3f},{nll.hi:+.3f}] | NLL WM-greedy_ig {nll_g.estimate:+.3f} [{nll_g.lo:+.3f},{nll_g.hi:+.3f}]")
    assert vis.estimate > 0, f"the world-model policy should acquire higher-visibility views than random on average: {vis}"
    assert nll.estimate < 0 and nll.hi < 0.05, f"belief NLL vs random: {nll}"
    assert nll_g.hi < 0.05, f"the world-model policy must not be worse than its model-free counterpart: {nll_g}"
    assert all(r.spent <= 8.0 + 1e-9 for rs in R.values() for r in rs)
    assert_equal_conditions(R)


@pytest.mark.slow
def test_headroom_with_oracle_visibility_and_gate_prevents_exploiting_wrong_forecasts(big):
    ref = [None]

    class Bind(Policy):                 # lets the test annotators see the environment (TEST-ONLY) without giving it to a policy
        pass

    def run(policy_factory, annotator_cls, n=50, budget=8.0, seed0=12000):
        res = []
        for s in range(seed0, seed0 + n):
            env = ControlledCameraEnvironment(world(), ACTIONS, big.score_fn, CS.space_id, C, Budget(budget))
            ref[0] = env
            ann = annotator_cls(ref) if annotator_cls else None
            res.append(run_episode(env, policy_factory(), s, f"e{s}", annotator=ann))
        return res

    rand = run(lambda: RandomPolicy(0), None)
    oracle_ig = run(lambda: WorldModelPolicy(big.obs, n_samples=24, trust=TrustGate(1.0, prior_weight=1e9)), OracleVisAnnotator)
    d = _paired(oracle_ig, rand, lambda r: r.nll)
    assert d.hi < 0, f"with oracle visibility the gain machinery must beat random on NLL: {d}"
    # confidently wrong forecasts: the exploitable foil is hurt, the gated planner is not
    foil = run(lambda: ForecastConfidencePolicy(), AdversarialAnnotator)
    assert _paired(foil, rand, lambda r: r.acq_visibility).hi < 0, "the forecast-confidence foil should be led to bad views"
    ungated = run(lambda: WorldModelPolicy(big.obs, n_samples=24, trust=TrustGate(1.0, prior_weight=1e9), use_gate=False), AdversarialAnnotator)
    gated0 = run(lambda: WorldModelPolicy(big.obs, n_samples=24, trust=TrustGate(0.0)), AdversarialAnnotator)
    free = run(lambda: GreedyIGPolicy(big.obs, n_samples=24), None)
    assert [[s.cid for s in a.steps] for a in gated0] == [[s.cid for s in b.steps] for b in free], "zero trust must reduce to the model-free policy"
    assert _paired(ungated, rand, lambda r: r.acq_visibility).hi < 0, "ungated planner follows the wrong forecasts into bad views"
    online = run(lambda: WorldModelPolicy(big.obs, n_samples=24, trust=TrustGate(1.0, prior_weight=1.0)), AdversarialAnnotator)
    assert _paired(online, ungated, lambda r: r.acq_visibility).estimate > 0, "the online guard must recover part of the loss under a shifted model"


@pytest.mark.slow
def test_offline_replay_comparison_runs_all_policies_under_equal_conditions(big):
    d = big.dat
    seqs = [f"ep{i}" for i in range(900, 940)]
    mk = lambda s, k: OfflineReplayEnvironment(pool_from_dataset(d, k), big.score_fn, CS.space_id, C, Budget(6.0))
    pols = {"random": lambda: RandomPolicy(0), "fixed_script": lambda: FixedScriptPolicy(), "fixed_sweep": lambda: FixedSweepPolicy(),
            "max_uncertainty": lambda: MaxUncertaintyPolicy(), "forecast_conf": lambda: ForecastConfidencePolicy(),
            "greedy_ig": lambda: GreedyIGPolicy(big.obs, n_samples=16),
            "world_model": lambda: WorldModelPolicy(big.obs, n_samples=16, trust=TrustGate(big.prior))}
    rep = compare_policies(mk, pols, list(range(len(seqs))), keys=seqs, annotator=big.ann, n_boot=200)
    print("\n" + rep.table())
    assert_equal_conditions(rep.results)
    for n, rs in rep.results.items():
        assert all(r.spent <= 6.0 + 1e-9 and r.provenance == "OBSERVED" for r in rs), n
    assert set(rep.summary) == set(pols) and "random" not in rep.paired
    accs = [rep.summary[n]["accuracy"]["estimate"] for n in pols]
    assert all(0.2 < a <= 1.0 for a in accs)

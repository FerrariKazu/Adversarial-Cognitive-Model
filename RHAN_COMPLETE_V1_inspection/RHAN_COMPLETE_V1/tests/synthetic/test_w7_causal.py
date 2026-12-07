"""W7 Causal Experimental Engine, tested on SIMULATED structural causal models only.

What these tests establish: exact do-semantics, exact information gain, that observation cannot separate observationally equivalent
hypotheses while interventions can, calibration of the posterior inside the closed space, an out-of-space guard, the authority boundary
(provenance, approval, budget, controller), and replayable / tamper-evident auditing.  They establish nothing about real systems.
"""
import dataclasses
import itertools
import math

import numpy as np
import pytest

from rhan.causal import (SCM, Approval, Budget, CausalLog, CEEEngine, ConclusionRule, ExecutorInterface, Experiment, Outcome,
                         RealWorldExecutor, SimulatorExecutor, do, equivalence_classes, expected_information_gain, gof_pvalue,
                         identifiability_report, noisy_copy, observe, root, see, separation_matrix, three_variable_family, two_variable_family,
                         verify_claim)
from rhan.causal.evaluate import calibration_study, compare_strategies, conditions_hash
from rhan.causal.inference import accumulate, check_space, eig_exact, eig_mc, posterior_from, prob_matrix
from rhan.core.errors import ApprovalRequired, BudgetExceeded, ConfigError, IntegrityError, ProvenanceError
from rhan.core.provenance import Provenance, ReliabilityStatus
from rhan.ledger import EventLog
from rhan.ledger.ledger import _entry_hash
from rhan.simulator.causal_sandbox import CausalSandbox
from fixtures import make_record

CANDS2 = [observe(10, 1), do("X", 1, 10, 2), do("Y", 1, 10, 2)]
CANDS3 = [observe(10, 1), do("X", 1, 10, 2), do("Y", 1, 10, 2), do("Z", 1, 10, 2)]
D = 0.15


def sim_engine(truth, hyps, seed=0, budget=Budget(), prior=None, rule=ConclusionRule(), log=None):
    # NB: ``log or ...`` would be wrong: an EMPTY ledger is falsy (it defines __len__), which silently swapped a file-backed log for a memory one
    return CEEEngine(hyps, SimulatorExecutor(CausalSandbox(truth), seed=seed, executor_id="sb"), prior,
                     log=log if log is not None else CausalLog(log_id="t"), budget=budget, rule=rule)


def make_outcome(index, do_, n, counts, prov=Provenance.SIMULATED, eid=None):
    return Outcome(eid or ("obs" if not do_ else "do" + str(do_)), tuple(sorted(do_)), n, tuple(int(c) for c in counts), prov, "t", 0, index)


class FakeRealExecutor(ExecutorInterface):
    """TEST DOUBLE ONLY.  Pretends to be an executor on a real system (provenance OBSERVED) so the approval path can be exercised."""
    provenance = Provenance.OBSERVED

    def __init__(self, truth, seed=0):
        self.id, self._truth, self.seed = "fake-real", truth, seed

    def run(self, experiment, index):
        counts = self._truth.sample_counts(experiment.do_dict(), experiment.n, np.random.default_rng(1000 + index + self.seed))
        return Outcome(experiment.eid, experiment.do, experiment.n, tuple(int(c) for c in counts), self.provenance, self.id, 0, index)

    def observed(self):
        return self._truth.observed


# =============================================================================================== SCM semantics (exact)
def named_two_var(h, do_):
    """Independent, hand-derived P(x, y | do) for the three hypotheses (delta = 0.15, uniform roots)."""
    def p(x, y):
        if h == "X->Y":
            if do_ == {}: return 0.5 * (1 - D if x == y else D)
            if do_ == {"X": 1}: return float(x == 1) * (1 - D if y == 1 else D)
            if do_ == {"Y": 1}: return 0.5 * float(y == 1)
        if h == "Y->X":
            if do_ == {}: return 0.5 * (1 - D if x == y else D)
            if do_ == {"X": 1}: return float(x == 1) * 0.5
            if do_ == {"Y": 1}: return float(y == 1) * (1 - D if x == 1 else D)
        if h == "X<-U->Y":
            if do_ == {}: return 0.5 * (1 - D if x == y else D)
            if do_ == {"X": 1}: return float(x == 1) * 0.5
            if do_ == {"Y": 1}: return float(y == 1) * 0.5
        raise AssertionError((h, do_))
    return p


@pytest.mark.parametrize("do_", [{}, {"X": 1}, {"Y": 1}])
def test_every_hypothesis_indexes_outcome_cells_in_the_same_canonical_order(do_):
    """Regression for a real bug: a hypothesis whose topological order is (Y, X) used to index cells as (Y, X) while others used (X, Y)."""
    for h in two_variable_family(D):
        assert h.observed == ("X", "Y") and h.outcome_space() == [(0, 0), (0, 1), (1, 0), (1, 1)]
        f = named_two_var(h.hid, do_)
        expected = np.array([f(x, y) for x, y in h.outcome_space()])
        np.testing.assert_allclose(h.dist(do_ or None), expected, atol=1e-12, err_msg=h.hid)


def _ancestral_sample(scm, do_, n, rng):
    """Independent sampler: ancestral sampling with graph surgery; returns frequencies over the observed cells."""
    vals = {}
    for v in scm.vars:
        if v.name in do_:
            vals[v.name] = np.full(n, do_[v.name])
            continue
        key = np.zeros(n, dtype=int)
        for k, p in enumerate(v.parents):
            key += vals[p] * (2 ** k)
        p1 = np.array([v.cpt[tuple((i >> k) & 1 for k in range(len(v.parents)))][1] for i in range(2 ** len(v.parents))])
        vals[v.name] = (rng.random(n) < p1[key]).astype(int)
    cell = np.zeros(n, dtype=int)
    for name in scm.observed:
        cell = cell * 2 + vals[name]
    return np.bincount(cell, minlength=2 ** len(scm.observed)) / n


def _random_scm(rng, k=4, latent_idx=1):
    from rhan.causal.scm import SCM, Var
    vs = []
    for i in range(k):
        cand = [vs[j].name for j in range(i)]
        pa = tuple(p for p in cand if rng.random() < 0.6)[:2]
        cpt = {}
        for pv in itertools.product((0, 1), repeat=len(pa)):
            q = float(rng.uniform(0.05, 0.95))
            cpt[pv] = (1 - q, q)
        vs.append(Var(f"V{i}", pa, cpt, latent=(i == latent_idx)))
    return SCM("rand", vs)


@pytest.mark.parametrize("seed", range(6))
def test_exact_do_distribution_matches_an_independent_ancestral_sampler(seed):
    rng = np.random.default_rng(seed)
    s = _random_scm(rng)
    n = 400_000
    for do_ in [{}, {"V0": 1}, {"V2": 0}, {"V3": 1}]:
        d = s.dist(do_ or None)
        np.testing.assert_allclose(d.sum(), 1.0, atol=1e-12)
        emp = _ancestral_sample(s, do_, n, np.random.default_rng(100 + seed))
        sd = np.sqrt(np.maximum(d * (1 - d), 1e-12) / n)
        assert np.all(np.abs(emp - d) <= 5 * sd + 1e-4), (do_, d, emp)


def test_equivalence_classes_by_construction_and_collider_is_distinguishable():
    assert equivalence_classes(two_variable_family()) == [["X->Y", "Y->X", "X<-U->Y"]]
    assert equivalence_classes(three_variable_family()) == [["X->Y->Z", "Z->Y->X", "X<-Y->Z"]]
    cl = equivalence_classes(three_variable_family(with_collider=True))
    assert ["X->Y<-Z"] in cl and len(cl) == 2
    # and interventions split the classes
    assert equivalence_classes(two_variable_family(), {"X": 1}) == [["X->Y"], ["Y->X", "X<-U->Y"]]
    assert equivalence_classes(two_variable_family(), {"Y": 1}) == [["X->Y", "X<-U->Y"], ["Y->X"]]


def test_seeing_is_not_doing():
    hs = two_variable_family()
    idx = {a: i for i, a in enumerate(hs[0].outcome_space())}
    for h in hs:                                           # conditioning gives the SAME answer for all three (they are observationally equivalent)
        c = see(h, {"X": 1})
        assert c[idx[(1, 1)]] == pytest.approx(1 - D) and c[idx[(1, 0)]] == pytest.approx(D)
    p_y1_do = [float(h.dist({"X": 1})[[idx[(1, 1)]]].sum()) for h in hs]
    assert p_y1_do == pytest.approx([1 - D, 0.5, 0.5])     # intervening differs: only X->Y keeps the dependence
    with pytest.raises(ConfigError):                                       # conditioning on an impossible event is refused, not silently renormalised
        see(SCM("z", [root("X", 0.0)]), {"X": 1})


def test_interventions_on_latent_unknown_or_out_of_range_variables_are_refused():
    h = two_variable_family()[2]
    for bad in ({"U": 1}, {"Q": 1}, {"X": 2}, {"X": -1}):
        with pytest.raises(ConfigError):
            h.dist(bad)
    eng = CEEEngine(two_variable_family(), None)
    with pytest.raises(ConfigError):
        eng.plan([do("U", 1)])


def test_scm_validation_and_canonical_roundtrip():
    from rhan.causal.scm import Var
    with pytest.raises(ConfigError):
        SCM("dup", [root("X"), root("X")])
    with pytest.raises(ConfigError):
        SCM("order", [noisy_copy("Y", "X", 0.1), root("X")])
    with pytest.raises(ConfigError):
        SCM("cpt", [Var("X", (), {(): (0.7, 0.7)})])
    h = three_variable_family()[2]
    h2 = SCM.from_canonical(h.canonical())
    assert h2.digest() == h.digest() and np.array_equal(h2.dist({"Y": 1}), h.dist({"Y": 1}))
    other = SCM("X<-Y->Z", [root("Y"), noisy_copy("X", "Y", 0.16), noisy_copy("Z", "Y", 0.15)])
    assert other.digest() != h.digest()


def test_space_must_share_observed_variables_and_ids():
    with pytest.raises(ConfigError):
        check_space([SCM("a", [root("X")]), SCM("b", [root("Z")])])
    with pytest.raises(ConfigError):
        check_space([SCM("a", [root("X")]), SCM("a", [root("X", 0.3)])])
    with pytest.raises(ConfigError):
        check_space([SCM("a", [root("X")])])


# =============================================================================================== posterior and EIG (exact checks)
def test_posterior_matches_closed_form_bayes():
    A, B = SCM("A", [root("X", 0.2)]), SCM("B", [root("X", 0.7)])
    eng = CEEEngine([A, B], None, prior=[0.3, 0.7])
    eng.ingest(make_outcome(0, (), 10, (4, 6)))
    la, lb = 0.3 * 0.2 ** 6 * 0.8 ** 4, 0.7 * 0.7 ** 6 * 0.3 ** 4
    assert eng.posterior[0] == pytest.approx(la / (la + lb), abs=1e-12)
    eng.ingest(make_outcome(1, (), 5, (5, 0)))
    la2, lb2 = la * 0.8 ** 5, lb * 0.3 ** 5
    assert eng.posterior[0] == pytest.approx(la2 / (la2 + lb2), abs=1e-12)


def test_eig_exact_closed_forms_and_bounds():
    sep = prob_matrix([SCM("A", [root("X", 0.0)]), SCM("B", [root("X", 1.0)])])
    assert eig_exact(sep, np.array([0.5, 0.5]), 1).eig == pytest.approx(math.log(2), abs=1e-12)         # perfectly separable
    p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    m = 0.5 * p + 0.5 * q
    kl = lambda a, b: float((a * np.log(a / b)).sum())
    P = prob_matrix([SCM("A", [root("X", 0.5)]), SCM("B", [root("X", 0.1)])])
    assert eig_exact(P, np.array([0.5, 0.5]), 1).eig == pytest.approx(0.5 * kl(p, m) + 0.5 * kl(q, m), abs=1e-12)
    same = prob_matrix([SCM("A", [root("X", 0.3)]), SCM("B", [root("X", 0.3)])])
    assert eig_exact(same, np.array([0.5, 0.5]), 7).eig < 1e-12                                          # identical predictions: zero information
    # bounds and monotonicity in n (sufficiency: more i.i.d. samples can never carry less information)
    hs = three_variable_family()
    pr = np.array([0.5, 0.3, 0.2])
    H = -float((pr * np.log(pr)).sum())
    vals = [eig_exact(prob_matrix(hs, {"Y": 1}), pr, n).eig for n in (1, 2, 5, 10)]
    assert all(0 <= v <= H + 1e-12 for v in vals) and all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
    two = two_variable_family()[:2]                                                                         # X->Y vs Y->X under do(X=1)
    pr2 = np.array([0.7, 0.3])
    H2 = -float((pr2 * np.log(pr2)).sum())
    v2 = [eig_exact(prob_matrix(two, {"X": 1}), pr2, n).eig for n in (1, 3, 10, 30, 100)]
    assert all(b >= a - 1e-12 for a, b in zip(v2, v2[1:])) and v2[-1] <= H2 + 1e-12 and v2[-1] > 0.97 * H2


def test_eig_monte_carlo_agrees_with_exact():
    hs = two_variable_family()
    P = prob_matrix(hs, {"X": 1})
    post = np.array([0.5, 0.3, 0.2])
    ex = eig_exact(P, post, 10).eig
    mc = eig_mc(P, post, 10, n_mc=60000, seed=5)
    assert abs(mc.eig - ex) < 4 * mc.se + 1e-3 and mc.method == "mc"
    r = expected_information_gain(hs, post, do("X", 1, 10), max_enum=10)          # force the fallback path and make sure it is reported
    assert r.method == "mc"
    assert expected_information_gain(hs, post, do("X", 1, 10)).method == "exact"


def test_observation_cannot_separate_equivalent_hypotheses_but_interventions_do():
    for hs, cands in [(two_variable_family(), CANDS2), (three_variable_family(), CANDS3)]:
        post = np.ones(len(hs)) / len(hs)
        e_obs = expected_information_gain(hs, post, observe(50)).eig
        assert e_obs < 1e-12
        # feed thousands of observational samples from each truth: the posterior must not move AT ALL
        for truth in hs:
            eng = CEEEngine(hs, None)
            rng = np.random.default_rng(0)
            for i in range(30):
                eng.ingest(make_outcome(i, (), 200, truth.sample_counts(None, 200, rng)))
            np.testing.assert_allclose(eng.posterior, post, atol=1e-12)
            assert eng.conclude(record=False).kind == "unresolved"
        pe = {c.eid: expected_information_gain(hs, post, c).eig for c in cands}
        assert max(pe.values()) > 0.3 and min(pe.values()) < 1e-12 and pe["obs"] < 1e-12


def test_which_interventions_separate_which_hypotheses():
    hs = three_variable_family()
    e = {c.eid: expected_information_gain(hs, np.ones(3) / 3, c).eig for c in CANDS3}
    assert e["do(Y=1)"] > e["do(X=1)"] + 0.1 and e["do(X=1)"] == pytest.approx(e["do(Z=1)"], abs=1e-9) and e["obs"] < 1e-12
    tv = separation_matrix(hs, {"Y": 1})
    assert all(tv[a, b] > 0.2 for a, b in itertools.combinations(range(3), 2))          # do(Y) separates every pair
    rep = identifiability_report(hs, [observe(), do("X", 1)])
    assert rep["unseparable_pairs"] == [("Z->Y->X", "X<-Y->Z")]                         # do(X) cannot tell reverse chain from fork
    assert all(p["observationally_equivalent"] for p in rep["pairs"])
    assert identifiability_report(hs, CANDS3)["unseparable_pairs"] == []
    rep2 = identifiability_report(three_variable_family(with_collider=True), [observe()])
    assert any(not p["observationally_equivalent"] and p["separable_by_candidates"] for p in rep2["pairs"])    # collider: observation suffices


def test_posterior_is_order_invariant_and_replay_is_bit_identical():
    hs = three_variable_family()
    rng = np.random.default_rng(1)
    outs = [(do_, 20, hs[1].sample_counts(dict(do_), 20, rng)) for do_ in [(), (("Y", 1),), (("X", 1),), (("Y", 0),), (), (("Z", 1),)]]
    base = None
    for perm in itertools.islice(itertools.permutations(range(len(outs))), 0, 720, 37):
        eng = CEEEngine(hs, None)
        for i, k in enumerate(perm):
            do_, n, c = outs[k]
            eng.ingest(make_outcome(i, do_, n, c))
        base = eng.posterior if base is None else base
        np.testing.assert_allclose(eng.posterior, base, atol=1e-12)


def test_refuted_hypotheses_and_exhausted_space():
    hs = two_variable_family()
    eng = CEEEngine(hs, None)
    # under do(X=1) every hypothesis gives P(X=0)=0, so a count in a cell with X=0 is impossible for ALL of them
    eng.ingest(make_outcome(0, (("X", 1),), 5, (1, 0, 2, 2)))
    assert eng.exhausted and eng.posterior_dict() == {} and eng.plan(CANDS2) == []
    c = eng.conclude(record=False)
    assert c.kind == "out_of_space" and "outside the space" in c.reason
    live = sim_engine(hs[0], hs)
    live.ingest(make_outcome(0, (("X", 1),), 5, (1, 0, 2, 2)))
    with pytest.raises(ConfigError, match="exhausted"):                                   # a dead space refuses to run further experiments
        live.execute(CANDS2[1])
    assert len(live.outcomes) == 1
    # a single refuting observation removes one hypothesis only
    e2 = CEEEngine([SCM("A", [root("X", 0.0)]), SCM("B", [root("X", 0.5)])], None)
    e2.ingest(make_outcome(0, (), 3, (2, 1)))
    assert e2.posterior_dict() == {"A": 0.0, "B": 1.0}


def test_prior_must_be_strictly_positive_and_normalised():
    hs = two_variable_family()
    for bad in ([1.0, 0.0, 0.0], [0.5, 0.5], [0.5, 0.4, 0.2]):
        with pytest.raises(ConfigError):
            CEEEngine(hs, None, prior=bad)


# =============================================================================================== out-of-space guard
def _dataset(truth, design, rng):
    return [make_outcome(i, do_, n, truth.sample_counts(dict(do_), n, rng)) for i, (do_, n) in enumerate(design)]


def test_gof_type_one_error_is_controlled_inside_the_space():
    hs = three_variable_family()
    design = [((), 30), ((("Y", 1),), 30), ((("X", 1),), 30), ((("Z", 1),), 30), ((("Y", 0),), 30)]
    rej, tot = 0, 0
    for ti, truth in enumerate(hs):
        rng = np.random.default_rng(10 + ti)
        for r in range(100):
            ps = gof_pvalue(hs, _dataset(truth, design, rng), n_boot=149, seed=r).p
            rej += ps < 0.05
            tot += 1
    assert rej / tot <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / tot)


def test_gof_detects_a_truth_outside_the_space_while_the_naive_posterior_is_confidently_wrong():
    hs = two_variable_family()
    space, truth = hs[:2], hs[2]                      # latent confounder is NOT in the space
    flagged, naive_confident = 0, 0
    for seed in range(20):
        eng = CEEEngine(space, SimulatorExecutor(CausalSandbox(truth), seed=seed), log=CausalLog(log_id=f"o{seed}"))
        for e in [observe(200), do("X", 1, 200), do("Y", 1, 200)]:
            eng.execute(e)
        naive_confident += float(eng.posterior.max()) >= 0.95
        c = eng.conclude()
        flagged += c.kind == "out_of_space"
        assert c.kind != "identified"
    assert flagged >= 18
    assert naive_confident >= 5, "the hazard being guarded against (a confident posterior on a wrong space) did not occur: test would prove nothing"


# =============================================================================================== engine behaviour
@pytest.mark.parametrize("hyps,cands", [(two_variable_family(), CANDS2), (three_variable_family(), CANDS3)])
def test_engine_identifies_each_truth_by_interventions_and_scopes_the_claim(hyps, cands):
    for ti, truth in enumerate(hyps):
        eng = sim_engine(truth, hyps, seed=ti)
        c = eng.run(cands)
        assert c.kind == "identified" and c.top == truth.hid, (truth.hid, c.reason)
        (claim,) = c.claims
        assert claim.support_regime == "interventional"                       # observation gave exactly zero separation inside the class
        assert all(abs(v["observational"]) < 1e-9 for v in claim.log_bayes_factor.values())
        assert claim.provenance == Provenance.INFERRED and claim.reliability == ReliabilityStatus.UNVALIDATED
        assert claim.executor_provenance == ("SIMULATED",) and not claim.about_real_world
        assert "CLOSED" in claim.scope and "not a general causal-discovery claim" in claim.scope
        assert c.rule.status == "UNVALIDATED_DEFAULTS" and c.n_interventional >= 1
        assert verify_claim(claim, eng.log, hyps)


def test_observation_only_never_identifies_and_leaves_the_prior_untouched():
    hs = two_variable_family()
    eng = sim_engine(hs[0], hs, budget=Budget(max_cost=40))
    c = eng.run(CANDS2, chooser=lambda e, ent: next((p.experiment for p in ent if p.affordable and not p.experiment.do), None))
    assert c.kind == "unresolved" and c.n_interventional == 0 and len(eng.outcomes) == 40
    np.testing.assert_allclose(eng.posterior, np.ones(3) / 3, atol=1e-12)
    assert set(c.credible_set) == {h.hid for h in hs}


def test_a_confident_prior_is_reported_as_prior_dominated_not_identified():
    hs = two_variable_family()
    eng = CEEEngine(hs, None, prior=[0.97, 0.015, 0.015])
    rng = np.random.default_rng(0)
    for i in range(8):
        eng.ingest(make_outcome(i, (), 50, hs[0].sample_counts(None, 50, rng)))
    c = eng.conclude(record=False)
    assert c.kind == "prior_dominated" and not c.claims and c.min_log_bf == pytest.approx(0.0, abs=1e-9)
    # interventional evidence for the same hypothesis turns it into a data-supported identification
    for i in range(3):
        eng.ingest(make_outcome(8 + i, (("X", 1),), 30, hs[0].sample_counts({"X": 1}, 30, rng)))
    for i in range(3):
        eng.ingest(make_outcome(11 + i, (("Y", 1),), 30, hs[0].sample_counts({"Y": 1}, 30, rng)))
    c2 = eng.conclude(record=False)
    assert c2.kind == "identified" and c2.claims[0].support_regime == "interventional"


def test_planner_prefers_informative_and_cost_aware_experiments():
    hs = three_variable_family()
    eng = CEEEngine(hs, None)
    top = eng.plan([observe(10, 1), do("X", 1, 10, 2), do("Y", 1, 10, 2), do("Z", 1, 10, 2)])
    assert [p.experiment.eid for p in top][0] == "do(Y=1)" and top[-1].experiment.eid == "obs" and not top[-1].informative
    assert eng.best(top).experiment.eid == "do(Y=1)"
    pricey = eng.plan([observe(10, 1), do("X", 1, 10, 1), do("Y", 1, 10, 10), do("Z", 1, 10, 1)])
    assert eng.best(pricey).experiment.eid == "do(X=1)"                                  # cheaper experiment wins on EIG per cost
    assert {tuple(sorted(p)) for p in top[0].separates} == {tuple(sorted(p)) for p in itertools.combinations([h.hid for h in hs], 2)}
    tiny = CEEEngine(hs, None, budget=Budget(max_cost=1.5))
    ranked = tiny.plan([observe(10, 1), do("Y", 1, 10, 2)])
    assert [p.affordable for p in ranked] == [True, False] and tiny.best(ranked) is None      # nothing informative is affordable -> no proposal


def test_budget_is_checked_before_any_state_change():
    hs = two_variable_family()

    class Counting(SimulatorExecutor):
        calls = 0
        def run(self, experiment, index):
            Counting.calls += 1
            return super().run(experiment, index)

    eng = CEEEngine(hs, Counting(CausalSandbox(hs[0]), seed=1), budget=Budget(max_cost=3.0, max_experiments=5))
    eng.execute(do("X", 1, 10, 2))
    n_log = len(eng.log)
    with pytest.raises(BudgetExceeded):
        eng.execute(do("Y", 1, 10, 2))
    assert Counting.calls == 1 and len(eng.log) == n_log and eng.spent == 2.0 and len(eng.outcomes) == 1
    cap = CEEEngine(hs, SimulatorExecutor(CausalSandbox(hs[0])), budget=Budget(max_experiments=1))
    cap.execute(observe(5, 0.1))
    with pytest.raises(BudgetExceeded):
        cap.execute(observe(5, 0.1))


def test_unseparable_candidate_set_ends_unresolved_and_says_who_is_left():
    hs = three_variable_family()
    cands = [observe(10, 1), do("X", 1, 10, 2)]
    for truth in hs[1:]:                                                                  # reverse chain and fork look identical under do(X)
        eng = sim_engine(truth, hs, seed=4, budget=Budget(max_cost=60))
        c = eng.run(cands)
        assert c.kind == "unresolved" and set(c.credible_set) == {"Z->Y->X", "X<-Y->Z"}, (truth.hid, c.kind, c.credible_set)
        assert eng.propose(cands) is None                                                 # nothing left that can separate the plausible pair
    eng = sim_engine(hs[0], hs, seed=4, budget=Budget(max_cost=60))
    c = eng.run(cands)                                                                     # ... but the chain IS separable from both by do(X)
    assert c.kind == "identified" and c.top == "X->Y->Z"


def test_executor_outcomes_are_validated():
    hs = two_variable_family()

    class Bad(ExecutorInterface):
        id = "bad"
        provenance = Provenance.SIMULATED
        def __init__(self, mode): self.mode = mode
        def run(self, e, index):
            counts = {"len": (1, 2, 3), "sum": (1, 1, 1, 1), "neg": (-1, 6, 3, 2), "ok": (2, 3, 2, 3)}.get(self.mode, (2, 3, 2, 3))
            prov = Provenance.PREDICTED if self.mode == "pred" else Provenance.SIMULATED
            idx = index + 1 if self.mode == "index" else index
            eid = "other" if self.mode == "eid" else e.eid
            return Outcome(eid, e.do, e.n, counts, prov, "bad", 0, idx)

    for mode, exc in [("len", IntegrityError), ("sum", IntegrityError), ("neg", IntegrityError), ("pred", IntegrityError),
                      ("index", IntegrityError), ("eid", IntegrityError)]:
        eng = CEEEngine(hs, Bad(mode))
        with pytest.raises(exc):
            eng.execute(observe(10))
        assert len(eng.outcomes) == 0 and len(eng.log.outcome_records()) == 0 and eng.spent == 0.0
    with pytest.raises(ConfigError):                                                      # executor over different variables
        CEEEngine(hs, SimulatorExecutor(CausalSandbox(SCM("w", [root("A"), noisy_copy("B", "A", 0.1)]))))


def test_predicted_and_inferred_outcomes_can_never_update_the_posterior():
    hs = two_variable_family()
    eng = CEEEngine(hs, None)
    for prov in (Provenance.PREDICTED, Provenance.INFERRED):
        o = make_outcome(0, (("X", 1),), 10, (0, 0, 3, 7), prov)
        with pytest.raises(ProvenanceError):
            eng.ingest(o)
        with pytest.raises(ProvenanceError):
            CausalLog().append_outcome(o, 1.0)
    assert len(eng.outcomes) == 0
    rec, _ = make_record(0)
    with pytest.raises(ProvenanceError):                                                  # the log is not an evidence ledger either
        CausalLog().append_evidence(rec)


def test_real_system_executors_need_a_permissive_log_and_logged_human_approval():
    hs = two_variable_family()
    truth = hs[0]
    # 1) default log refuses OBSERVED outcomes outright
    eng = CEEEngine(hs, FakeRealExecutor(truth))
    with pytest.raises(ProvenanceError):
        eng.execute(do("X", 1, 10))
    # 2) permissive log but no approver / denying approver -> nothing runs, and the refusal is logged
    for approver in (None, lambda e, ctx: Approval(False, "alice", "not now")):
        eng = CEEEngine(hs, FakeRealExecutor(truth), log=CausalLog(admit_observed=True))
        with pytest.raises(ApprovalRequired):
            eng.execute(do("X", 1, 10), approver)
        assert not eng.outcomes and eng.log.events("cee_approval")[-1]["approved"] is False
    # 3) approved -> runs, logged with the approver, outcome is OBSERVED; claim is flagged real-world but reliability stays UNVALIDATED
    eng = CEEEngine(hs, FakeRealExecutor(truth), log=CausalLog(admit_observed=True))
    seen = {}
    def approver(e, ctx):
        seen.update(ctx)
        return Approval(True, "bob", "reviewed protocol")
    for e in [do("X", 1, 40), do("Y", 1, 40), do("X", 1, 40), do("Y", 1, 40)]:
        eng.execute(e, approver)
    ap = eng.log.events("cee_approval")
    assert len(ap) == 4 and all(a["approved"] and a["approver_id"] == "bob" for a in ap) and "posterior" in seen
    c = eng.conclude()
    assert c.kind == "identified" and c.claims[0].about_real_world and c.claims[0].reliability == ReliabilityStatus.UNVALIDATED
    # 4) the shipped real-world executor is an interface stub: even when approved it intervenes on nothing and records nothing
    stub = CEEEngine(hs, RealWorldExecutor(), log=CausalLog(admit_observed=True))
    with pytest.raises(NotImplementedError):
        stub.execute(do("X", 1, 10), lambda e, ctx: Approval(True, "carol"))
    assert not stub.outcomes and stub.spent == 0.0 and stub.log.events("cee_approval")[-1]["approved"] is True


def test_simulator_is_deterministic_and_the_truth_is_not_reachable_from_the_engine():
    hs = two_variable_family()
    ex1, ex2 = SimulatorExecutor(CausalSandbox(hs[0]), seed=7), SimulatorExecutor(CausalSandbox(hs[0]), seed=7)
    e = do("X", 1, 25)
    assert ex1.run(e, 3).counts == ex2.run(e, 3).counts and ex1.run(e, 3).counts != ex1.run(e, 4).counts
    public = {n for n in dir(CausalSandbox(hs[0])) if not n.startswith("_")}
    assert public == {"sample", "outcome_space", "observed", "truth_id"}
    import pathlib
    root_ = pathlib.Path(__file__).resolve().parents[2] / "rhan" / "causal"
    for f in ("engine.py", "inference.py", "experiments.py"):
        txt = (root_ / f).read_text()
        assert "truth_id" not in txt and "__truth" not in txt, f


def test_regime_is_derived_from_do_and_cannot_be_declared():
    assert observe().regime == "observational" and do("X", 1).regime == "interventional"
    with pytest.raises(TypeError):
        Experiment("x", (), 10, 1.0, regime="interventional")                              # type: ignore[call-arg]
    with pytest.raises(ValueError):
        Experiment("x", (), 0, 1.0)
    assert make_outcome(0, (("X", 1),), 3, (0, 0, 1, 2)).regime == "interventional" and make_outcome(0, (), 3, (1, 1, 0, 1)).regime == "observational"


# =============================================================================================== audit, replay, resume
def _run_log(seed=0, hyps=None, truth_i=0, max_steps=None, log=None):
    hyps = hyps or three_variable_family()
    eng = sim_engine(hyps[truth_i], hyps, seed=seed, log=log)
    eng.run(CANDS3, max_steps=max_steps)
    return eng, hyps


def test_audit_log_is_complete_chained_and_cannot_hold_evidence():
    eng, hyps = _run_log()
    ev = eng.log.events()
    kinds = [e["event"] for e in ev]
    assert kinds[0] == "cee_header" and kinds[-1] == "cee_conclusion"
    assert {"cee_plan", "cee_outcome", "cee_update"} <= set(kinds) and kinds.count("cee_outcome") == len(eng.outcomes)
    hdr = ev[0]
    assert [h["hid"] for h in hdr["hypotheses"]] == [h.hid for h in hyps] and hdr["rule"]["status"] == "UNVALIDATED_DEFAULTS"
    out = eng.log.outcome_records()[0]
    assert {"executor_id", "seed", "regime", "provenance", "counts", "do", "cost", "outcome_digest"} <= set(out)
    assert eng.log.verify().ok and eng.log.evidence_count() == 0
    with pytest.raises(ProvenanceError):
        eng.log.append_evidence(make_record(0)[0])


def _rechain(log):
    prev = log.genesis
    for e in log.entries:
        e["prev"] = prev
        e["hash"] = _entry_hash(prev, e["kind"], e["i"], e["body"])
        prev = e["hash"]


def test_tampering_is_detected_by_chain_replay_and_anchor():
    for edit in ("counts", "posterior"):
        eng, hyps = _run_log()
        anchor = eng.log.anchor()
        i = next(k for k, e in enumerate(eng.log.entries) if e["body"].get("event") == ("cee_outcome" if edit == "counts" else "cee_update"))
        body = eng.log.entries[i]["body"]
        if edit == "counts":
            c = list(body["counts"]); a, b = int(np.argmax(c)), int(np.argmin(c)); c[a] -= 1; c[b] += 1; body["counts"] = c
        else:
            body["posterior"] = [0.9, 0.05, 0.05]
        assert not eng.log.verify().ok                                                    # 1) hash chain notices an in-place edit
        _rechain(eng.log)
        assert eng.log.verify().ok                                                        # attacker recomputed the chain ...
        assert not eng.log.verify(anchor=anchor).ok                                       # 2) ... an external anchor still catches it
        with pytest.raises(IntegrityError):                                               # 3) replay notices that the story no longer adds up
            CEEEngine(hyps, None, log=eng.log)


def test_resume_from_a_persisted_log_is_bit_identical_to_an_uninterrupted_run(tmp_path):
    hyps = three_variable_family()
    full, _ = _run_log(seed=11, hyps=hyps, truth_i=2)
    path = tmp_path / "cee.jsonl"
    part = sim_engine(hyps[2], hyps, seed=11, log=CausalLog(path=path))
    part.run(CANDS3, max_steps=1)
    assert len(part.outcomes) == 1
    del part                                                                              # "crash": only the file survives
    log2 = CausalLog(path=path)
    resumed = CEEEngine(hyps, SimulatorExecutor(CausalSandbox(hyps[2]), seed=11, executor_id="sb"), log=log2)
    assert len(resumed.outcomes) == 1 and resumed.spent == 2.0
    c2 = resumed.run(CANDS3)
    assert [o.digest() for o in resumed.outcomes] == [o.digest() for o in full.outcomes]
    assert np.array_equal(resumed.posterior, full.posterior)
    c1 = full.conclude(record=False)
    assert (c2.kind, c2.top, c2.gof_p, c2.posterior) == (c1.kind, c1.top, c1.gof_p, c1.posterior)
    assert CausalLog(path=path).verify().ok


def test_resume_refuses_a_different_space_prior_or_rule():
    eng, hyps = _run_log(seed=2)
    with pytest.raises(IntegrityError):
        CEEEngine(hyps, None, prior=[0.5, 0.3, 0.2], log=eng.log)
    changed = [hyps[0], hyps[1], SCM("X<-Y->Z", [root("Y"), noisy_copy("X", "Y", 0.2), noisy_copy("Z", "Y", 0.15)])]
    with pytest.raises(IntegrityError):
        CEEEngine(changed, None, log=eng.log)
    with pytest.raises(ConfigError):
        CEEEngine(hyps, None, log=eng.log, rule=ConclusionRule(tau=0.99))
    empty_note = CausalLog()
    empty_note.append_event("something_else", {})
    with pytest.raises(IntegrityError):
        CEEEngine(hyps, None, log=empty_note)


def test_claim_is_re_derivable_from_the_log_alone_and_tampered_claims_fail():
    eng, hyps = _run_log(seed=5, truth_i=1)
    (claim,) = eng.conclude(record=False).claims
    assert verify_claim(claim, eng.log, hyps)
    for bad in (dataclasses.replace(claim, claim_id="0" * 16), dataclasses.replace(claim, hypothesis="X->Y->Z", claim_id=claim.claim_id),
                dataclasses.replace(claim, n_outcomes=claim.n_outcomes - 1), dataclasses.replace(claim, space="f" * 16),
                dataclasses.replace(claim, outcome_digests=claim.outcome_digests[::-1])):
        assert not verify_claim(bad, eng.log, hyps)
    other, _ = _run_log(seed=6, truth_i=1)
    assert not verify_claim(claim, other.log, hyps)                                       # a different history does not vouch for this claim


def test_outcomes_can_be_replayed_into_a_larger_space_without_touching_the_old_log():
    eng, hyps = _run_log(seed=3, truth_i=0)
    head = eng.log.head
    bigger = three_variable_family(with_collider=True)
    new = CEEEngine(bigger, None)
    for o, rec in zip(eng.outcomes, eng.log.outcome_records()):
        new.ingest(o, rec["cost"])
    acc = accumulate(bigger, eng.outcomes)
    np.testing.assert_allclose(new.posterior, posterior_from(np.log(np.full(4, 0.25)), acc), atol=1e-15)
    assert new.posterior_dict()["X->Y<-Z"] < 0.25                                          # the chain's data argue against the new hypothesis
    np.testing.assert_allclose(new.posterior[:3] / new.posterior[:3].sum(), eng.posterior, atol=1e-12)    # ratios among the old hypotheses are unchanged
    assert eng.log.head == head and eng.log.verify().ok


# =============================================================================================== strategies and calibration
def test_planner_beats_baselines_under_equal_conditions_and_observation_alone_learns_nothing():
    hs = two_variable_family()
    cmp = compare_strategies(hs, CANDS2, n_runs=20, budget=Budget(max_cost=12), seed=1)
    s = cmp.summary()
    assert s["observational"]["identified_rate"] == 0.0 and s["observational"]["mean_log_loss"] == pytest.approx(math.log(3), abs=1e-9)
    assert s["eig"]["correct_rate"] == 1.0 and s["eig"]["error_among_identified"] == 0.0
    for base in ("random", "observational", "fixed"):
        ci = cmp.paired("eig", base)
        assert ci.hi < 0, (base, ci)                                                       # lower log-loss than every baseline, paired CI excludes 0
    assert s["eig"]["mean_cost"] < s["random"]["mean_cost"] and s["eig"]["mean_cost"] < s["fixed"]["mean_cost"]
    other = compare_strategies(hs, CANDS2, strategies=("eig",), n_runs=3, budget=Budget(max_cost=12), seed=1)
    broken = dataclasses.replace(cmp, results=tuple(r for r in cmp.results if not (r.strategy == "random" and r.truth == "X->Y" and r.run == 0)))
    with pytest.raises(ValueError):                                                        # a paired comparison needs the very same (truth, run) pairs
        broken.paired("eig", "random")
    assert other.conditions != cmp.conditions                                              # different number of runs => not comparable
    assert cmp.conditions == conditions_hash(hs, None, CANDS2, Budget(max_cost=12), ConclusionRule(), {h.hid: h for h in hs}, 20, 1)


def test_posterior_is_calibrated_at_data_dependent_stopping_times():
    hs = two_variable_family()
    cal = calibration_study(hs, CANDS2, n_runs=250, budget=Budget(max_cost=12), seed=3)
    assert cal.n_identified > 150 and abs(cal.z) < 3.0, cal
    cal3 = calibration_study(three_variable_family(), CANDS3, n_runs=200, budget=Budget(max_cost=16), seed=4, prior=[0.5, 0.3, 0.2])
    assert cal3.n_identified > 100 and abs(cal3.z) < 3.0, cal3
    rnd = calibration_study(hs, CANDS2, n_runs=250, budget=Budget(max_cost=12), seed=5, strategy="random")
    assert abs(rnd.z) < 3.0, rnd                                                           # calibration does not depend on the strategy


def test_the_harness_can_fail_it_detects_two_injected_implementation_bugs(monkeypatch):
    """Mutation checks: the suite must notice (a) the cell-order bug found earlier and (b) 'conditioning instead of intervening'."""
    import rhan.causal.engine as E
    hs = two_variable_family()
    good = compare_strategies(hs, CANDS2, strategies=("eig",), n_runs=10, budget=Budget(max_cost=12), seed=1).summary()["eig"]
    assert good["correct_rate"] == 1.0
    orig = E.prob_matrix

    def swapped_cells(scms, do_=None):                       # (a) hypothesis 2 indexes its cells in (Y, X) order again
        P = orig(scms, do_).copy()
        P[1] = P[1][[0, 2, 1, 3]]
        return P
    monkeypatch.setattr(E, "prob_matrix", swapped_cells)
    bug_a = compare_strategies(hs, CANDS2, strategies=("eig",), n_runs=10, budget=Budget(max_cost=12), seed=1).summary()["eig"]
    assert bug_a["correct_rate"] < 0.8 or bug_a["out_of_space_rate"] > 0.0

    def ignore_do(scms, do_=None):                           # (b) every experiment is scored with the OBSERVATIONAL distribution
        return orig(scms, None)
    monkeypatch.setattr(E, "prob_matrix", ignore_do)
    bug_b = compare_strategies(hs, CANDS2, strategies=("eig",), n_runs=10, budget=Budget(max_cost=12), seed=1).summary()["eig"]
    assert bug_b["correct_rate"] < 0.5
    monkeypatch.undo()


# =============================================================================================== W6 controller bridge
def test_controller_input_is_a_summary_of_engine_state_only():
    from rhan.controller import cee_controller_input
    hs = three_variable_family()
    engines = [sim_engine(truth, hs, seed=0) for truth in (hs[0], hs[1])]            # two different hidden truths ...
    for eng in engines:                                              # ... given the SAME logged history are indistinguishable to the controller
        eng.ingest(make_outcome(0, (("Y", 1),), 10, (0, 0, 1, 4, 0, 0, 1, 4)))       # cells with Y=1 only: (x,y,z) -> 4x+2y+z
    inps = [cee_controller_input(e, e.plan(CANDS3)) for e in engines]
    assert inps[0].content_hash() == inps[1].content_hash()
    d = inps[0].to_dict()
    assert d["candidates"] == [] and set(d["capabilities"]) <= {"stop", "run_experiment"} and "truth" not in str(d).lower()
    assert all(e["expected_gain"] > 0 for e in d["experiments"]) and {h["hid"] for h in d["hypotheses"]} == {h.hid for h in hs}
    assert d["belief"]["decision"] in ("ACCEPT", "ABSTAIN") and "counts" not in str(d)


def test_controller_can_only_choose_offered_experiments_and_cannot_decide_the_conclusion():
    from rhan.controller import GuardedController, RuleBasedModel, ScriptedModel, TextPromptController, guarded_chooser
    hs = three_variable_family()
    ctl_log = EventLog(log_id="ctl")
    # a model that always asks for an experiment that was never offered, and one that asks to stop immediately
    for script in ('{"kind":"run_experiment","target":"do(Q=1)"}', '{"kind":"stop"}', "not json at all"):
        g = GuardedController(TextPromptController(ScriptedModel([script])), log=EventLog(log_id="c"))
        eng = sim_engine(hs[1], hs, seed=8, budget=Budget(max_cost=30))
        c = eng.run(CANDS3, chooser=guarded_chooser(g))
        decs = g.log.events("controller_decision")
        assert decs and all(d["fallback_used"] for d in decs)                          # nothing the model said was executed
        assert c.kind == "identified" and c.top == "Z->Y->X"                           # the deterministic fallback drives the same engine to the answer
    # a valid-but-POOR model: always picks the least informative offered experiment and claims full confidence.  The validator lets it through
    # (it checks safety, not quality); the engine still decides the conclusion, and a poor model is simply more expensive.
    def poor_rule(data):
        worst = min(data["experiments"], key=lambda e: (e["expected_gain"], e["eid"]))
        return {"kind": "run_experiment", "target": worst["eid"], "confidence": 1.0, "rationale": "I am certain this identifies the graph"}
    g = GuardedController(TextPromptController(RuleBasedModel(poor_rule)), log=ctl_log)
    poor = sim_engine(hs[1], hs, seed=8, budget=Budget(max_cost=60))
    cp = poor.run(CANDS3, chooser=guarded_chooser(g))
    decs = ctl_log.events("controller_decision")
    assert decs and not any(d["fallback_used"] for d in decs)                              # the validator accepted every one of its proposals
    planner = sim_engine(hs[1], hs, seed=8, budget=Budget(max_cost=60))
    cb = planner.run(CANDS3)
    assert cb.kind == "identified" and poor.spent >= planner.spent
    for c, e in ((cp, poor), (cb, planner)):
        assert c.kind in ("identified", "unresolved") and all(o.provenance == Provenance.SIMULATED and o.eid != "obs" for o in e.outcomes)
        assert all(verify_claim(x, e.log, hs) for x in c.claims)                           # any claim is re-derived from data, never from the model's say-so
    assert ctl_log.evidence_count() == 0 and ctl_log.verify().ok


def test_engine_rechecks_a_chooser_even_if_the_validator_were_bypassed():
    hs = two_variable_family()
    eng = sim_engine(hs[0], hs, budget=Budget(max_cost=3))
    for bad in (do("X", 1, 10, 5), do("X", 0, 10, 2), Experiment("do(X=1)", (("X", 1),), 99, 2.0)):       # unaffordable / not offered / altered
        with pytest.raises(ConfigError):
            eng.run(CANDS2, chooser=lambda e, ent, bad=bad: bad)
    assert not eng.outcomes

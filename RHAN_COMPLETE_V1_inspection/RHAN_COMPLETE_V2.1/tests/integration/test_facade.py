"""The public inference API on finished runs: ``RHANSystem`` / ``Session`` (decide, forecast, plan, trace), ``ReplayWorld`` and ``drive``.

What is pinned here, and why each item is a requirement and not a nicety:

* the belief the API computes from acquisitions equals, step by step, the belief of the reference environment that stage S4/S7/S9 were evaluated with
  (otherwise the numbers the gates report would describe a different system from the one a user runs);
* a forecast is PREDICTED and a plan is INFERRED: neither may reach the evidence ledger nor move the belief, whatever a controller proposes;
* the decision comes from the belief rule: a controller can only choose among the views it is offered, and cannot stop while the engine still asks for evidence;
* the audit trace is strict JSON, verifies, and reproduces bit-for-bit from a freshly loaded system;
* loading refuses a run that is not finished or is stale, names what is missing, and never writes into the run.

Two finished runs are used: the shared object-head smoke run (``smoke_run``) and one whose evidence comes from the global S1 head (``s1_run``).
"""
from __future__ import annotations

import copy
import dataclasses
import json
from typing import List

import numpy as np
import pytest

from rhan.active_perception import Action, Budget, FixedSweepPolicy, Policy, RandomPolicy
from rhan.api import RHANSystem, ViewSpec, drive
from rhan.api.pipeline import TRACE_FORMAT
from rhan.controller import GuardedController, ScriptedModel, TextPromptController
from rhan.core.errors import BudgetExceeded, ConfigError, DependencyUnavailable, ProvenanceError, StageBlocked
from rhan.core.provenance import Decision, Provenance
from rhan.ledger.ledger import EvidenceLedger
from rhan.orchestration.context import RunLayout
from rhan.orchestration.evaluate import dev_replay
from rhan.orchestration.reader import RunReader
from rhan.orchestration.stage_active import faulty_script
from pipeline_support import tree_digest

TOL = 1e-6
CONCLUDED = (Decision.ACCEPT, Decision.RETAIN, Decision.REVISE)
SIGNALS = {"pred_vis", "pred_feat_std", "pred_conf", "pred_epi"}
EVIDENCE_FIELDS = {"i", "evidence_id", "frame_id", "image_id", "hash_kind", "provenance", "model_id", "encoder_id", "calibrated_vector_attached", "calibration_status",
                   "quality", "visibility", "epistemic", "ood_score", "p_correct"}


# ------------------------------------------------------------------------------------------------------------------ helpers
def start(dr, key=None, sid="t"):
    """A session that has seen the free initial view of one recorded sequence (what every episode starts from)."""
    key = key or dr.keys[0]
    world = dr.world(key)
    s = dr.system.session(f"{sid}/{key}")
    r0 = world.initial()
    s.observe(r0.features, frame_id=r0.frame_id, camera=r0.camera, visibility=r0.visibility, quality=r0.quality, cid=-1, cost=0.0,
              budget_remaining=len(world.offered()))
    return s, world, r0


def state(s):
    """Everything a proposal or a forecast must leave exactly as it was."""
    return (len(s.ledger), s.ledger.head, s.snapshot.belief_hash, len(s.engine.history), s.n_observations, s.spent)


class Replay(Policy):
    """Acquire exactly these views in this order, then stop (``FixedScriptPolicy`` would go on to take whatever is left)."""
    name = "replay"

    def __init__(self, cids: List[int]):
        self.cids = list(cids)

    def act(self, view):
        return Action.observe(self.cids.pop(0), "replay") if self.cids else Action.stop("script over")


class StopNow(Policy):
    name = "stop-now"

    def act(self, view):
        return Action.stop("not interested")


def faulty_system(run_dir, seed):
    return RHANSystem.from_run(run_dir, controller_factory=lambda: GuardedController(TextPromptController(ScriptedModel(faulty_script(), name="faulty-script"))), seed=seed)


@pytest.fixture(scope="module")
def dr(smoke_run):
    return dev_replay(smoke_run.dir, n_sequences=3)


@pytest.fixture(scope="module")
def dr1(s1_run):
    return dev_replay(s1_run.dir, n_sequences=3)


# ------------------------------------------------------------------------------------------------------------------ loading
def test_describe_states_what_was_loaded_and_is_strict_json(smoke_run, dr):
    d = dr.system.describe()
    layout = RunLayout(smoke_run.dir)
    fp = d["fingerprint"]
    assert fp["stages"] == {s: layout.digest_of(s) for s in ("S0", "S2", "S3", "S4", "S5", "S7")}, "the fingerprint is the digests of the stages that were loaded"
    assert fp["model_id"] == f"rhan-S2-head:{layout.digest_of('S2')}" and fp["run_name"] == smoke_run.cfg.name
    assert d["classes"] == dr.class_names and d["head_input"] == "S2" and d["head_input_dim"] == dr.system.input_dim
    assert d["planner"] == "greedy_ig", "the model-free ranker is the default: no gate result supports the world-model ranker"
    assert d["forecasts"] is True and d["planning"] is True
    assert any("UNVALIDATED" in x for x in d["limitations"]), "the limitations must say that nothing is validated"
    assert json.loads(json.dumps(d, allow_nan=False)) == d


def test_the_fingerprint_changes_when_the_run_changes(smoke_run, s1_run):
    a = RHANSystem.from_run(smoke_run.dir).describe()["fingerprint"]
    b = RHANSystem.from_run(s1_run.dir).describe()["fingerprint"]
    assert a["model_id"] != b["model_id"] and a["run_config_hash"] != b["run_config_hash"] and a["stages"]["S4"] != b["stages"]["S4"]


def test_loading_refuses_what_is_not_a_finished_run(tmp_path, smoke_copy):
    with pytest.raises(StageBlocked, match="not a run directory"):
        RHANSystem.from_run(tmp_path / "nothing")
    (tmp_path / "empty" / "stages").mkdir(parents=True)
    with pytest.raises(StageBlocked, match="not DONE"):
        RHANSystem.from_run(tmp_path / "empty")
    with pytest.raises(ConfigError, match="planner"):
        RHANSystem.from_run(smoke_copy.dir, planner="oracle")


def test_a_stale_upstream_stage_is_refused_not_papered_over(smoke_copy):
    import shutil
    shutil.rmtree(RunLayout(smoke_copy.dir).stage_dir("S0"))                       # every stage that read S0 is now STALE
    with pytest.raises(StageBlocked, match="not DONE"):
        RHANSystem.from_run(smoke_copy.dir)


def test_loading_and_driving_never_write_into_the_run(smoke_run):
    before = tree_digest(smoke_run.dir)
    d = dev_replay(smoke_run.dir, n_sequences=3)
    drive(d.system, d.world(d.keys[0]), "plan", ledger_path=None)
    RHANSystem.from_run(smoke_run.dir, planner="world_model")
    assert tree_digest(smoke_run.dir) == before


def test_without_S7_there_is_no_planning_and_the_world_model_planner_is_refused(smoke_copy):
    import shutil
    shutil.rmtree(RunLayout(smoke_copy.dir).stage_dir("S7"))
    system = RHANSystem.from_run(smoke_copy.dir)
    d = system.describe()
    assert d["planning"] is False and d["forecasts"] is True and any("S7" in x for x in d["limitations"])
    s = system.session("no-s7")
    s.observe(np.zeros(system.input_dim), frame_id=0)
    with pytest.raises(DependencyUnavailable, match="S7"):
        s.plan([ViewSpec(0, None, 1, 1.0)], remaining_cost=5.0)
    assert system.make_ranker() is None
    with pytest.raises(DependencyUnavailable, match="world_model"):
        RHANSystem.from_run(smoke_copy.dir, planner="world_model")


def test_without_S5_there_are_no_forecasts(smoke_copy):
    import shutil
    shutil.rmtree(RunLayout(smoke_copy.dir).stage_dir("S5"))                       # S7 read S5, so it is STALE too: planning goes with it
    system = RHANSystem.from_run(smoke_copy.dir)
    d = system.describe()
    assert d["forecasts"] is False and any("S5" in x for x in d["limitations"])
    s = system.session("no-s5")
    s.observe(np.zeros(system.input_dim), frame_id=0)
    with pytest.raises(DependencyUnavailable, match="S5"):
        s.forecast([None], [1])


def test_a_world_model_trained_in_another_space_is_not_used_to_forecast(smoke_copy):
    """S5 learned S0 features but the head reads object features (S2): forecasting from the head's inputs would be nonsense, so it is switched off and says why."""
    p = RunLayout(smoke_copy.dir).stage_dir("S5") / "stage_config.json"
    cfg = json.loads(p.read_text())
    cfg["feature_from"] = "S0"
    p.write_text(json.dumps(cfg))
    d = RHANSystem.from_run(smoke_copy.dir).describe()
    assert d["forecasts"] is False
    assert any("trained on S0 features" in x and "forecasts are disabled" in x for x in d["limitations"])


# ------------------------------------------------------------------------------------------------------------------ observing
def test_observe_refuses_bad_input_and_a_refusal_leaves_no_trace(dr):
    s = dr.system.session("bad")
    D = dr.system.input_dim
    good = np.zeros(D)
    for bad in (np.full(D, np.nan), np.full(D, np.inf)):
        with pytest.raises(ConfigError, match="NaN"):
            s.observe(bad, frame_id=0)
    for n in (D + 1, D - 1, 0):
        with pytest.raises(ConfigError, match="length"):
            s.observe(np.zeros(n), frame_id=0)
    for kw in (dict(visibility=float("nan")), dict(quality=float("inf")), dict(cost=-1.0), dict(cost=float("nan")), dict(box=[0, 0, 1]),
               dict(box=[0, 0, 1, float("nan")])):
        with pytest.raises(ConfigError):
            s.observe(good, frame_id=0, **kw)
    assert s.n_observations == 0 and len(s.ledger) == 0 and s.snapshot is None and s.spent == 0.0


def test_a_session_must_observe_before_it_decides(dr):
    s = dr.system.session("empty")
    for call in (s.decide, s.belief, s.finalize):
        with pytest.raises(ConfigError, match="no evidence"):
            call()
    with pytest.raises(ConfigError, match="no evidence"):
        s.policy_view([], 1.0)
    tr = s.trace()
    assert tr["evidence"] == [] and tr["snapshots"] == [] and tr["ledger"]["count"] == 0 and tr["ledger"]["verified"] and tr["history_reconstructs_from_ledger"]


def test_out_of_range_visibility_and_quality_are_clipped_not_stored_as_given(dr):
    s = dr.system.session("clip")
    s.observe(np.zeros(dr.system.input_dim), frame_id=0, visibility=7.0, quality=-3.0)
    e = s.trace()["evidence"][0]
    assert e["visibility"] == 1.0 and e["quality"] == 0.0


def test_an_observation_becomes_one_observed_record_bound_to_this_run(smoke_run, dr):
    s, _, _ = start(dr)
    fp = dr.system.fingerprint_
    _, meta = RunReader(smoke_run.dir).data_meta()
    (e,) = s.trace()["evidence"]
    assert set(e) == EVIDENCE_FIELDS, "the trace carries the record's identity and descriptors: no arrays"
    assert e["provenance"] == "OBSERVED" and e["model_id"] == fp["model_id"] and e["encoder_id"] == meta["encoder_id"]
    assert e["calibration_status"] == "UNVALIDATED", "no certificate is loaded by the inference API: nothing it emits is ever VALIDATED"
    assert e["image_id"] == f"{s.id}/0" or e["image_id"], "a missing image id is replaced by session/frame, never left empty"
    rec = s.ledger.evidence_records()[0]
    assert rec.provenance == Provenance.OBSERVED and rec.evidence_id == e["evidence_id"]
    assert e["epistemic"] is not None and e["ood_score"] is not None, "per-observation reliability descriptors are recomputed for every new view"
    assert abs(sum(s.belief().values()) - 1.0) < 1e-9 and list(s.belief()) == dr.class_names


def test_the_same_view_twice_is_not_counted_as_two_independent_views(dr):
    """The ledger keeps both observations (nothing is silently dropped) but the belief must not treat a repeat as new, independent evidence."""
    s, world, r0 = start(dr)
    once = s.decide()
    s.observe(r0.features, frame_id=r0.frame_id, camera=r0.camera, visibility=r0.visibility, quality=r0.quality, cid=-1)
    assert s.n_observations == 2 and len(s.ledger.evidence_records()) == 2
    twice = s.decide()
    assert twice.n_eff < 1.5 * once.n_eff, f"a repeated view must not nearly double the effective number of independent views ({once.n_eff:.2f} -> {twice.n_eff:.2f})"


def test_a_perceiver_supplies_the_vector_and_its_descriptors(dr):
    s = dr.system.session("perceive")
    D = dr.system.input_dim
    seen = []

    def perceiver(image):
        seen.append(image)
        return {"features": np.linspace(-1, 1, D), "visibility": 0.25, "quality": 0.5, "box": [1, 2, 3, 4], "image_id": "img-A"}

    s.observe_image("the-image", perceiver, frame_id=3, cid=5, cost=1.25)
    assert seen == ["the-image"] and s.spent == 1.25
    (e,) = s.trace()["evidence"]
    assert (e["image_id"], e["frame_id"], e["visibility"], e["quality"]) == ("img-A", 3, 0.25, 0.5)
    assert s.ledger.evidence_records()[0].meta.extra["box"] == [1.0, 2.0, 3.0, 4.0]
    for bad in (lambda im: None, lambda im: [1, 2, 3], lambda im: {"visibility": 1.0}):
        with pytest.raises(ConfigError, match="Perceiver"):
            s.observe_image("x", bad, frame_id=4)
    assert s.n_observations == 1


def test_view_poses_are_validated(dr):
    assert ViewSpec(0, None, 1, 1.0).pose_vector().tolist() == [0.0] * 7
    p = ViewSpec(0, None, 1, 1.0, tuple(range(7))).pose_vector()
    assert p.dtype == np.float32 and p.tolist() == list(range(7))
    cam = dr.world(dr.keys[0]).offered()[0].camera
    assert ViewSpec(0, cam, 1, 1.0).pose_vector().shape == (7,)
    for bad in ((1.0,) * 6, (1.0,) * 8, (float("nan"),) + (0.0,) * 6):
        with pytest.raises(ConfigError, match="pose"):
            ViewSpec(0, None, 1, 1.0, bad).pose_vector()


# ------------------------------------------------------------------------------------------------------------------ the belief equals the reference environment's
def _mode(dr_, mode):
    return {"plan": lambda: "plan", "random": lambda: RandomPolicy(1), "sweep": lambda: FixedSweepPolicy(), "greedy_ig": lambda: dr_.system.make_ranker()}[mode]()


@pytest.mark.parametrize("mode", ["plan", "random", "sweep", "greedy_ig"])
def test_the_session_belief_equals_the_reference_environments_at_every_step(dr, mode):
    for key in dr.keys:
        res = drive(dr.system, dr.world(key), _mode(dr, mode))
        assert res.max_belief_diff_vs_w5 <= TOL, (key, mode, res.max_belief_diff_vs_w5)
        assert res.n_obs >= 2, "an episode of one view would make the comparison vacuous"


def test_the_equivalence_on_the_global_head_run(dr1):
    assert dr1.system.which == "S1"
    for mode in ("plan", "random"):
        for key in dr1.keys:
            assert drive(dr1.system, dr1.world(key), _mode(dr1, mode)).max_belief_diff_vs_w5 <= TOL


def test_the_equivalence_check_is_not_vacuous(dr):
    """The same episodes with a different integrator gain must show up as a belief difference: the check can fail."""
    other = copy.copy(dr.system)
    other.icfg = dataclasses.replace(dr.system.icfg, beta=dr.system.icfg.beta * 0.4)
    diffs = [drive(other, dr.world(k), RandomPolicy(1)).max_belief_diff_vs_w5 for k in dr.keys]
    assert max(diffs) > 1e-3, diffs


def test_the_world_model_planner_loads_and_keeps_the_same_belief_semantics(smoke_run, dr):
    wm = RHANSystem.from_run(smoke_run.dir, planner="world_model")
    assert wm.describe()["planner"] == "world_model" and wm.describe()["fingerprint"]["planner"] == "world_model"
    assert type(wm.make_ranker()).__name__ == "WorldModelPolicy" and type(dr.system.make_ranker()).__name__ == "GreedyIGPolicy"
    for key in dr.keys:
        assert drive(wm, dr.world(key), "plan").max_belief_diff_vs_w5 <= TOL


# ------------------------------------------------------------------------------------------------------------------ forecasts are PREDICTED and never evidence
def test_a_forecast_is_predicted_recorded_in_the_trace_and_never_evidence(dr):
    s, world, _ = start(dr)
    before = state(s)
    off = [o for o in world.offered() if o.camera is not None][:3]
    cams, frames = [o.camera for o in off], [o.frame_id for o in off]
    f = s.forecast(cams, frames)
    assert f.provenance == Provenance.PREDICTED and "never evidence" in f.note
    assert set(f.signals) == {0, 1, 2}, "signals are keyed by position in the query, not by any acquisition id"
    assert all(set(v) == SIGNALS and all(np.isfinite(x) for x in v.values()) for v in f.signals.values())
    assert all(0.0 <= v["pred_vis"] <= 1.0 for v in f.signals.values())
    assert state(s) == before, "a forecast changes neither the ledger nor the belief nor the history"
    again = s.forecast(cams, frames)
    assert again.signals == f.signals, "forecasting is deterministic"
    assert state(s) == before
    tr = s.trace()
    assert [x["provenance"] for x in tr["forecasts"]] == ["PREDICTED", "PREDICTED"] and all(e["provenance"] == "OBSERVED" for e in tr["evidence"])
    assert len(tr["evidence"]) == 1 and tr["ledger"]["count"] == len(s.ledger)
    assert json.loads(json.dumps(tr["forecasts"], allow_nan=False)) == tr["forecasts"], "signal keys are strings in the trace"


def test_a_forecast_needs_one_frame_per_camera_and_does_not_collide_with_acquisition_ids(dr):
    s, world, _ = start(dr)
    cam = next(o.camera for o in world.offered() if o.camera is not None)
    with pytest.raises(ConfigError, match="one frame id per camera"):
        s.forecast([cam, cam], [1])
    f = s.forecast([cam], [1])
    assert list(f.signals) == [0], "query 0 is query 0 even when candidate 0 exists: query ids live far above acquisition ids"


def test_the_ledger_refuses_every_provenance_but_observed(dr):
    s, _, _ = start(dr)
    rec = s.ledger.evidence_records()[0]
    n = len(s.ledger)
    for prov in (Provenance.PREDICTED, Provenance.INFERRED, Provenance.SIMULATED):
        with pytest.raises(ProvenanceError):
            s.ledger.append_evidence(dataclasses.replace(rec, provenance=prov))
    assert len(s.ledger) == n


# ------------------------------------------------------------------------------------------------------------------ plans are INFERRED proposals
def test_a_plan_is_inferred_validated_recorded_and_changes_nothing(dr):
    for key in dr.keys:
        s, world, _ = start(dr, key)
        offered = world.offered()
        before = state(s)
        p1 = s.plan(offered, remaining_cost=world.remaining_cost, remaining_steps=world.remaining_steps)
        assert state(s) == before, "proposing a view acquires nothing"
        assert p1.provenance == Provenance.INFERRED and p1.kind in ("observe", "stop")
        assert p1.kind == "stop" or p1.cid in {o.cid for o in offered}, "a choice outside the offered views is impossible"
        assert p1.note == "no-primary" and p1.source.startswith("deterministic"), "the default system has no primary controller: the deterministic one decides, and says so"
        p2 = s.plan(offered, remaining_cost=world.remaining_cost, remaining_steps=world.remaining_steps)
        assert (p2.kind, p2.cid, p2.input_hash) == (p1.kind, p1.cid, p1.input_hash), "the same situation gives the same proposal"
        tr = s.trace()
        assert [p["provenance"] for p in tr["proposals"]] == ["INFERRED", "INFERRED"] and all(e["provenance"] == "OBSERVED" for e in tr["evidence"])
        assert state(s) == before


def test_plan_only_considers_affordable_unacquired_views(dr):
    s, world, _ = start(dr)
    offered = world.offered()
    cheapest = min(o.cost for o in offered)
    stop = lambda res: (res.kind, res.cid) == ("stop", None) and res.reason == "no affordable candidate"
    assert stop(s.plan([], remaining_cost=5.0)), "nothing on offer"
    assert stop(s.plan(offered, remaining_cost=cheapest / 2)), "nothing affordable"
    assert stop(s.plan(offered, remaining_cost=5.0, remaining_steps=0)), "no steps left"
    assert stop(s.plan([dataclasses.replace(o, cost=0.0) for o in offered], remaining_cost=5.0)), "a free view is not a valid offer (cost must be > 0)"
    r = world.acquire(offered[0].cid)
    s.observe(r.features, frame_id=r.frame_id, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=r.cid, cost=r.cost)
    assert stop(s.plan([offered[0]], remaining_cost=5.0)), "a view that was already acquired is not offered again"
    assert s.spent == pytest.approx(offered[0].cost)


def test_a_faulty_controller_cannot_take_the_system_out_of_bounds(smoke_run, dr):
    faulty = faulty_system(smoke_run.dir, seed=5)
    fallbacks = 0
    for key in dr.keys:
        res = drive(faulty, dr.world(key), "plan", session_id=f"{key}/faulty")                     # drive() raises on any view that is not on offer / affordable
        fallbacks += sum(p["fallback_used"] for p in res.session.proposals)
        assert res.session.ledger.verify().ok and len(res.session.ledger.evidence_records()) == res.n_obs
        assert all(p["provenance"] == "INFERRED" for p in res.session.trace()["proposals"])
        again = drive(dr.system, dr.world(key), Replay(res.cids), session_id=f"{key}/faulty-replayed")
        assert (again.decision.belief_hash, again.decision.decision) == (res.decision.belief_hash, res.decision.decision), \
            "the controller chose WHICH views to take; the belief and the decision are the same as for any system given those views"
    assert fallbacks > 0, "the scripted faults must have been rejected at least once, or this test checks nothing"


def test_a_controller_cannot_stop_while_the_engine_still_asks_for_evidence(smoke_run, dr):
    always_stop = RHANSystem.from_run(smoke_run.dir, controller_factory=lambda: GuardedController(TextPromptController(ScriptedModel(['{"kind":"stop"}'], name="always-stop"))),
                                      seed=5)
    rejected, honoured = 0, 0
    for key in dr.keys:
        res = drive(always_stop, dr.world(key), "plan", session_id=f"{key}/always-stop")
        for prop, snap in zip(res.session.proposals, res.session.engine.history):
            if prop["kind"] == "stop":
                honoured += 1
                assert snap.decision in CONCLUDED, f"{key}: a stop was accepted while the engine said {snap.decision.value}"
            elif prop["note"].startswith("invalid: premature stop"):
                rejected += 1
                assert snap.decision not in CONCLUDED
    assert rejected > 0, "the always-stop controller must have been overruled at least once"
    assert honoured > 0, "and must have been allowed to stop once a conclusion stood, or the stop rule is not what is being tested"


# ------------------------------------------------------------------------------------------------------------------ the terminal decision
def test_finalize_turns_a_pending_request_into_an_abstention_without_adding_evidence(dr):
    s, _, _ = start(dr)
    assert s.decide().decision == Decision.REQUEST_EVIDENCE, "one view is never enough in this fixture: the premise of the test"
    ids, n, belief_hash = s.decide().evidence_ids, len(s.ledger), s.snapshot.belief_hash
    fin = s.finalize()
    assert fin.decision == Decision.ABSTAIN and fin.accepted_class is None
    assert fin.evidence_ids == ids and fin.belief_hash == belief_hash, "the belief is untouched"
    assert len(s.ledger) == n + 1 and len(s.ledger.evidence_records()) == 1, "one integration note, no evidence"
    assert s.finalize().decision == Decision.ABSTAIN and len(s.ledger) == n + 1, "finalizing twice changes nothing more"
    assert s.trace()["history_reconstructs_from_ledger"]


def test_a_finished_episode_never_ends_in_a_request_for_evidence_that_cannot_be_had(dr):
    for key in dr.keys:
        for mode in ("plan", StopNow(), RandomPolicy(2)):
            res = drive(dr.system, dr.world(key), mode)
            assert res.decision.decision != Decision.REQUEST_EVIDENCE, (key, res.stop_reason)
    one = drive(dr.system, dr.world(dr.keys[0]), StopNow(), finalize=False)
    assert one.cids == [] and one.n_obs == 1 and one.decision.decision == Decision.REQUEST_EVIDENCE, "finalize=False reports the state as it stands"


def test_the_decision_names_its_evidence_and_matches_the_belief(dr):
    res = drive(dr.system, dr.world(dr.keys[1]), "plan")
    d = res.decision
    s = res.session
    assert set(d.evidence_ids) == {r.evidence_id for r in s.ledger.evidence_records()} and len(d.evidence_ids) == res.n_obs, \
        "every observation of this episode (none is an exact duplicate) is cited once; the ORDER is the integrator's canonical order, not arrival order"
    assert d.ledger_head == s.snapshot.ledger_head
    assert d.top_class == dr.class_names[int(np.argmax(res.belief))] and d.p_top == pytest.approx(float(res.belief.max()))
    assert d.reliability == "UNVALIDATED"
    assert (d.accepted_class is None) == (d.decision in (Decision.ABSTAIN, Decision.REQUEST_EVIDENCE))
    assert json.loads(json.dumps(d.to_dict(), allow_nan=False))["decision"] == d.decision.value


# ------------------------------------------------------------------------------------------------------------------ the audit trace
def test_the_trace_is_strict_json_complete_and_verifies(dr):
    res = drive(dr.system, dr.world(dr.keys[0]), "plan")
    s = res.session
    tr = s.trace()
    assert json.loads(json.dumps(tr, allow_nan=False)) == tr, "strict JSON (no NaN/Infinity, no numpy scalars, no tuples) that round-trips unchanged"
    assert tr["format"] == TRACE_FORMAT == "rhan-trace/1" and tr["session"] == s.id and tr["system"] == dr.system.fingerprint_
    assert tr["ledger"] == {"id": s.ledger.ledger_id, "count": len(s.ledger), "head": s.ledger.head, "verified": True, "level": "chain-only",
                            "unverified_image_bindings": res.n_obs}, "image bytes were never supplied, so the trace says that the bindings are unverified"
    assert tr["history_reconstructs_from_ledger"] is True
    assert len(tr["evidence"]) == res.n_obs == len(res.session.ledger.evidence_records()) and all(set(e) == EVIDENCE_FIELDS for e in tr["evidence"])
    assert [e["i"] for e in tr["evidence"]] == list(range(res.n_obs))
    snaps = tr["snapshots"]
    assert len(snaps) == len(s.engine.history) and [x["index"] for x in snaps] == list(range(len(snaps)))
    assert snaps[-1]["belief_hash"] == res.decision.belief_hash
    assert [x["ledger_count"] for x in snaps] == sorted(x["ledger_count"] for x in snaps) and snaps[-1]["ledger_count"] <= len(s.ledger)
    for x in snaps:                                                                         # each snapshot pins the exact ledger prefix it was derived from
        assert x["ledger_head"] == s.ledger.entries[x["ledger_count"] - 1]["hash"], x["index"]
        assert x["n_evidence"] == s.ledger.evidence_count(x["ledger_count"])
    assert tr["spent"] == pytest.approx(res.spent) and len(tr["proposals"]) == len(s.proposals)
    assert set(tr["authority"]) == {"ledger_admits", "forecasts", "proposals", "calibration"} and tr["authority"]["ledger_admits"] == ["OBSERVED"]


def test_a_trace_digest_reproduces_from_a_freshly_loaded_system(smoke_run, dr):
    fresh = dev_replay(smoke_run.dir, n_sequences=3)
    for key in dr.keys:
        a = drive(dr.system, dr.world(key), "plan")
        b = drive(fresh.system, fresh.world(key), "plan")
        c = drive(RHANSystem.from_run(smoke_run.dir, seed=dr.seed), dr.world(key), "plan")
        assert a.trace_digest() == b.trace_digest() == c.trace_digest(), key
        assert a.session.trace()["ledger"]["head"] == b.session.trace()["ledger"]["head"]
    digests = {drive(dr.system, dr.world(k), "plan").trace_digest() for k in dr.keys}
    assert len(digests) == len(dr.keys), "different sequences have different digests: the digest is not a constant"
    other = drive(dr.system, dr.world(dr.keys[0]), RandomPolicy(3)).trace_digest()
    assert other != drive(dr.system, dr.world(dr.keys[0]), "plan").trace_digest()


def test_the_s1_head_run_reproduces_too(s1_run, dr1):
    fresh = RHANSystem.from_run(s1_run.dir, seed=dr1.seed)
    for key in dr1.keys:
        assert drive(dr1.system, dr1.world(key), "plan").trace_digest() == drive(fresh, dr1.world(key), "plan").trace_digest()


def test_the_global_head_run_loads_the_global_head_and_its_world_model(s1_run, dr1):
    d = dr1.system.describe()
    assert d["head_input"] == "S1" and d["forecasts"] is True and d["planning"] is True
    assert d["fingerprint"]["model_id"].startswith("rhan-S1-head:") and "S2" not in d["fingerprint"]["stages"]
    s, world, _ = start(dr1)
    cams = [o.camera for o in world.offered() if o.camera is not None][:2]
    f = s.forecast(cams, [1, 2])
    assert f.provenance == Provenance.PREDICTED and set(f.signals) == {0, 1}
    assert s.plan(world.offered(), remaining_cost=5.0).provenance == Provenance.INFERRED


def test_a_persisted_ledger_reloads_verifies_and_detects_tampering(tmp_path, dr):
    path = tmp_path / "session.jsonl"
    res = drive(dr.system, dr.world(dr.keys[0]), "plan", ledger_path=path)
    lines = path.read_text().splitlines()
    assert len(lines) == len(res.session.ledger) and all(json.loads(x) for x in lines)
    reloaded = EvidenceLedger.load(path, ledger_id=res.session.ledger.ledger_id)
    assert reloaded.head == res.session.ledger.head and len(reloaded) == len(res.session.ledger) and reloaded.verify(res.session.ledger.anchor()).ok
    assert [r.evidence_id for r in reloaded.evidence_records()] == [r.evidence_id for r in res.session.ledger.evidence_records()]
    # an edited record is caught by the chain alone
    body = json.loads(lines[0])
    body["body"]["record"]["quality"]["quality"] = 0.123456
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text("\n".join([json.dumps(body, sort_keys=True, separators=(",", ":"))] + lines[1:]) + "\n")
    rep = EvidenceLedger.load(tampered, ledger_id=res.session.ledger.ledger_id).verify()
    assert not rep.ok and rep.issues[0]["type"] == "hash_mismatch"
    # a truncated ledger is only caught against an anchor recorded outside it
    cut = tmp_path / "cut.jsonl"
    cut.write_text("\n".join(lines[:-1]) + "\n")
    short = EvidenceLedger.load(cut, ledger_id=res.session.ledger.ledger_id)
    assert short.verify().ok, "a truncated chain is internally consistent: the chain alone cannot see it"
    assert not short.verify(res.session.ledger.anchor()).ok


# ------------------------------------------------------------------------------------------------------------------ the replay world and drive()
def test_a_replay_world_reveals_content_only_when_a_view_is_acquired(dr):
    assert {f.name for f in dataclasses.fields(ViewSpec)} == {"cid", "camera", "frame_id", "cost", "pose"}, "an offer is metadata: id, camera, frame, cost, pose"
    w = dr.world(dr.keys[0])
    offered = w.offered()
    assert offered and all(isinstance(o, ViewSpec) and o.cost > 0 for o in offered)
    r0 = w.initial()
    assert r0.cost == 0.0 and r0.features.shape == (dr.system.input_dim,) and w.spent == 0.0
    with pytest.raises(ConfigError, match="already revealed"):
        w.initial()
    first = offered[0]
    r = w.acquire(first.cid)
    assert r.cid == first.cid and r.cost == pytest.approx(first.cost) and w.spent == pytest.approx(first.cost)
    assert w.remaining_cost == pytest.approx(dr.budget.max_cost - first.cost) and w.remaining_steps == dr.budget.max_steps - 1
    assert first.cid not in {o.cid for o in w.offered()}
    for bad in (first.cid, 10 ** 6, -5):
        with pytest.raises(ValueError, match="unknown or already acquired"):
            w.acquire(bad)
    assert w.spent == pytest.approx(first.cost), "a refused acquisition costs nothing"


def test_the_budget_is_enforced_by_the_world_not_by_the_caller(dr):
    key = dr.keys[0]
    probe = dr.world(key)
    probe.initial()
    first = probe.offered()[0]
    probe.acquire(first.cid)
    costs = sorted(o.cost for o in probe.offered())
    lo, hi = costs[0], costs[-1]
    assert hi > lo + 1e-6, "the fixture must offer views of different cost after the first acquisition, or the test cannot tell affordable from dear"
    w = dr.world(key, budget=Budget(first.cost + (lo + hi) / 2, 5))
    w.initial()
    w.acquire(first.cid)
    affordable = {o.cid for o in w.offered()}
    dear = [o for o in probe.offered() if o.cid not in affordable]
    assert affordable and dear and all(o.cost <= w.remaining_cost + 1e-9 for o in w.offered())
    with pytest.raises(BudgetExceeded):
        w.acquire(dear[0].cid)
    assert w.spent == pytest.approx(first.cost) and not w.done, "a refused acquisition costs nothing and does not end the episode"
    spent = dr.world(key, budget=Budget(first.cost + 0.01, 5))
    spent.initial()
    spent.acquire(first.cid)
    assert spent.done and spent.offered() == [], "when nothing is affordable the episode is over"
    with pytest.raises(RuntimeError, match="episode is over"):
        spent.acquire(dear[0].cid)


def test_the_same_seed_gives_the_same_world_and_another_seed_a_different_condition(dr):
    key = dr.keys[0]
    a, b, c = dr.world(key, seed=4), dr.world(key, seed=4), dr.world(key, seed=9)
    assert a.initial_view_id == b.initial_view_id and a.condition_hash == b.condition_hash and a.truth() == b.truth()
    assert a.condition_hash != c.condition_hash


def test_drive_runs_one_accounted_episode(dr):
    for key in dr.keys:
        w = dr.world(key)
        res = drive(dr.system, w, "plan")
        s = res.session
        assert res.n_obs == len(res.cids) + 1 == s.n_observations and len(set(res.cids)) == len(res.cids)
        assert res.spent == pytest.approx(w.spent) == pytest.approx(s.spent) and res.spent <= dr.budget.max_cost + 1e-9
        assert len(res.cids) <= dr.budget.max_steps
        assert res.label == w.truth() and res.condition_hash == w.condition_hash and res.initial_view_id == w.initial_view_id
        assert res.stop_reason == "budget-exhausted" or res.stop_reason.startswith("controller-stop: ")
    stop = drive(dr.system, dr.world(dr.keys[0]), StopNow())
    assert stop.stop_reason == "policy-stop: not interested" and stop.cids == [] and stop.spent == 0.0


def test_drive_refuses_anything_that_is_not_a_policy_or_plan(dr):
    for bad in ("fastest", 3, None, object()):
        with pytest.raises(ConfigError, match="'plan' or a Policy"):
            drive(dr.system, dr.world(dr.keys[0]), bad)


def test_the_session_never_receives_the_label(dr):
    """The label is read once, after the episode, into the result; the session and its trace know nothing of it."""
    res = drive(dr.system, dr.world(dr.keys[0]), "plan")
    text = json.dumps(res.session.trace(), sort_keys=True)
    assert "label" not in json.loads(text)["session"] and not any("label" in k for k in json.loads(text))
    assert res.label in range(len(dr.class_names))

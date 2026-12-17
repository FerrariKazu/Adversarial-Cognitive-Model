"""G4 paired certification: P3-SYS engine vs reference BeliefFilter (smoothed).

Runs BOTH engines on the SAME cases and seeds (paired), scores both
smoothed-vs-smoothed against exact_posterior (cap configurable). Reports the
six thresholds (median/p95/p99 x T1/T2, per-detection KL) and completeness
for each engine, plus paired per-case KL differences.

Does NOT modify the frozen harness files (g4_flrbpf_kl.py, g4_p3_sys_kl.py).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rhan_atlas.belief.filter import BeliefFilter
from rhan_atlas.belief.p3_sys_engine import run_p3_sys
from rhan_atlas.belief.types import (
    DetectionMeasurement,
    EpochObservation,
    FilterModel,
    InitialEntity,
)
from rhan_atlas.config.runtime import RuntimeConfig
from rhan_atlas.verification.flrbpf_reference import exact_posterior

EPS = 1e-12


def kl_exact_filter(exact, empirical):
    keys = list(set(exact) | set(empirical))
    p = np.asarray([exact.get(k, 0.0) for k in keys], dtype=np.float64) + EPS
    q = np.asarray([empirical.get(k, 0.0) for k in keys], dtype=np.float64) + EPS
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def canonical_entity(label):
    m = re.match(r"^b(\d+)_(.+)$", str(label))
    return "birth" if m else str(label)


def empirical_det_from_particles(particles, epoch_index):
    per = defaultdict(Counter)
    for part in particles:
        if len(part.discrete_history) <= epoch_index:
            continue
        ed = part.discrete_history[epoch_index]
        for di, (kind, ent) in enumerate(ed.destinations):
            did = ed.detection_ids[di]
            if kind == "E":
                label = "birth" if str(ent).startswith("b") else str(ent)
            elif kind == "B":
                label = "birth"
            else:
                label = "clutter"
            per[did][label] += 1
    res = {}
    for did, c in per.items():
        tot = sum(c.values())
        res[did] = {l: v / tot for l, v in c.items()}
    return res


def smoothed_det_from_filter(filt, epoch_index):
    sm = None
    for s in filt.smoothed:
        if s.epoch == epoch_index:
            sm = s
            break
    if sm is None or not sm.weights_by_particle_id:
        return None
    target_particles = list(filt.history.get(epoch_index, ()))
    by_id = {p.particle_id: p for p in target_particles}
    per = defaultdict(lambda: defaultdict(float))
    for pid, w in sm.weights_by_particle_id.items():
        p = by_id.get(pid)
        if p is None or len(p.discrete_history) <= epoch_index:
            continue
        ed = p.discrete_history[epoch_index]
        for di, (kind, ent) in enumerate(ed.destinations):
            did = ed.detection_ids[di]
            if kind == "E":
                label = "birth" if str(ent).startswith("b") else str(ent)
            elif kind == "B":
                label = "birth"
            else:
                label = "clutter"
            per[did][label] += float(w)
    res = {}
    for did, c in per.items():
        tot = sum(c.values())
        if tot <= 0:
            continue
        res[did] = {l: v / tot for l, v in c.items()}
    return res


def canonical_history(history):
    result = []
    for ed in history:
        dests = []
        for kind, entity in ed.destinations:
            if kind == "E":
                dests.append(("E", canonical_entity(entity)))
            elif kind == "B":
                dests.append(("B", "birth"))
            else:
                dests.append(("C", "clutter"))
        result.append(tuple(dests))
    return tuple(result)


def empirical_assignment_distribution(particles):
    counts = Counter()
    for part in particles:
        key = canonical_history(part.discrete_history)
        counts[key] += 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def filter_continuous_marginals(particles, epoch_index):
    grouped = defaultdict(list)
    weights = defaultdict(list)
    for part in particles:
        if len(part.discrete_history) <= epoch_index:
            continue
        for eid, st in part.continuous.items():
            grouped[eid].append(st)
            weights[eid].append(part.weight)
    res = {}
    for eid, states in grouped.items():
        ws = np.asarray(weights[eid], dtype=np.float64)
        if ws.sum() <= 0:
            continue
        ws = ws / ws.sum()
        means = np.asarray([s.mean for s in states], dtype=np.float64)
        mean = np.sum(ws[:, None] * means, axis=0)
        cov = np.zeros((8, 8))
        for st, w in zip(states, ws):
            dev = st.mean - mean
            cov += w * (st.covariance + np.outer(dev, dev))
        res[eid] = (mean, cov)
    return res


def continuous_error(exact_mean, exact_cov, filt_mean, filt_cov):
    ms = max(float(np.linalg.norm(exact_mean)), 1e-6)
    me = float(np.linalg.norm(filt_mean - exact_mean)) / ms
    ef = max(float(np.linalg.norm(exact_cov, ord="fro")), 1e-12)
    ce = float(np.linalg.norm(filt_cov - exact_cov, ord="fro")) / ef
    return max(me, ce)


def make_case(rng, n, m, t):
    init = []
    for i in range(n):
        matrix = rng.normal(size=(8, 8))
        init.append(InitialEntity(f"e{i}", rng.normal(size=8),
                     np.linalg.cholesky(matrix @ matrix.T / 10.0 + np.eye(8) * 0.2)))
    dets = []
    for j in range(m):
        dets.append(DetectionMeasurement(f"d{j}", rng.normal(size=4),
                     float(rng.uniform(-3.0, -0.5)),
                     detector_log_mark=float(rng.uniform(-1.0, 0.0)),
                     birth_log_mass=float(rng.uniform(-2.0, 0.0)),
                     clutter_log_mass=float(rng.uniform(-2.0, 0.0))))
    if t == 1:
        observations = [EpochObservation(0, 0, tuple(dets))]
    else:
        observations = [EpochObservation(0, 0, tuple(dets)),
                        EpochObservation(1, 100_000_000, tuple(dets))]
    return init, observations


def run_case(rng, n, m, t, seed, cap, node_cap):
    init, observations = make_case(rng, n, m, t)
    model = FilterModel(q_pos=0.1, q_vel=0.1, survival_probability=1.0, clutter_log_density=-2.0)
    exact = exact_posterior(initial_entities=init, observations=observations, model=model,
                            assignment_cap=cap)

    # P3-SYS
    cfg = RuntimeConfig(particles_parent=512, particles_candidate=512, particles_retained=512,
                        assignment_cap=cap, assignment_work_cap=512 * cap,
                        search_node_cap=node_cap, search_work_cap=512 * node_cap,
                        use_p3_sys=True)
    p3_result = run_p3_sys(init, observations, model, config=cfg, seed=seed)
    p3_complete = (p3_result.complete and p3_result.status == "COMPLETE" and len(p3_result.particles) > 0)

    # BeliefFilter (reference, smoothed output)
    bcfg = RuntimeConfig(particles_parent=512, particles_candidate=512, particles_retained=512,
                         max_persistent_particles=1536, assignment_cap=cap, assignment_work_cap=512 * cap,
                         search_node_cap=node_cap, search_work_cap=512 * node_cap, lag_epochs=30)
    filt = BeliefFilter(model=model, config=bcfg, seed=seed, initial_entities=init, initial_epoch=-1)
    snaps = []
    bf_ok = True
    for obs in observations:
        snaps.append(filt.step(obs))
        if snaps[-1].status.state != "COMPLETE":
            bf_ok = False
    bf_complete = bf_ok and all(s.status.state == "COMPLETE" for s in snaps)

    if not (p3_complete and bf_complete):
        return None

    # P3 particles wrapped as snap-like
    class _Snap:
        pass
    p3_snaps = []
    for _ in observations:
        s = _Snap()
        s.particles = p3_result.particles
        p3_snaps.append(s)

    n_particles = 512

    def score_engine(particles_or_snaps, use_smoothed, obs_list, snaps_obj):
        # returns dict with per_det_kl (max), assign_kl, cont_error, support stats
        per_det_kls = []
        support_failures = 0
        support_failures_above_floor = 0
        structural = 0
        expected_present_sum = 0.0
        above_floor_label_count = 0
        for epoch_index, (obs, snap) in enumerate(zip(obs_list, snaps_obj)):
            exact_marg = exact.detection_marginals[epoch_index]
            if use_smoothed and isinstance(snap, object) and hasattr(snap, "smoothed_placeholder"):
                emp_marg = None
            if use_smoothed:
                emp_marg = smoothed_det_from_filter(filt, epoch_index)
            else:
                emp_marg = empirical_det_from_particles(snap.particles if hasattr(snap, "particles") else snap, epoch_index)
            if emp_marg is None:
                emp_marg = {}
            for detection in obs.detections:
                exact_dist = exact_marg[detection.detection_id]
                emp_dist = emp_marg.get(detection.detection_id, {})
                per_det_kls.append(kl_exact_filter(exact_dist, emp_dist))
                for label, prob in exact_dist.items():
                    if prob > 1e-9 and emp_dist.get(label, 0.0) == 0.0:
                        support_failures += 1
                        if prob > 1.0 / n_particles:
                            support_failures_above_floor += 1
                            above_floor_label_count += 1
                            p_present = 1.0 - (1.0 - prob) ** n_particles
                            expected_present_sum += p_present
                            if (1.0 - prob) ** n_particles < 0.01:
                                structural += 1
        # assign kl
        exact_assign = exact.assignment_distribution
        if use_smoothed:
            emp_assign = empirical_assignment_distribution(snaps_obj[-1].particles if hasattr(snaps_obj[-1], "particles") else snaps_obj[-1])
        else:
            emp_assign = empirical_assignment_distribution(snaps_obj[-1].particles if hasattr(snaps_obj[-1], "particles") else snaps_obj[-1])
        # For smoothed BF, assignment distribution from final particles (filtering ancestry) - keep as is
        assign_kl = kl_exact_filter(exact_assign, emp_assign)
        # cont error (final epoch)
        cont_errors = []
        final_exact_cont = exact.continuous_marginals[-1]
        if use_smoothed:
            final_particles = snaps_obj[-1].particles if hasattr(snaps_obj[-1], "particles") else snaps_obj[-1]
        else:
            final_particles = snaps_obj[-1].particles if hasattr(snaps_obj[-1], "particles") else snaps_obj[-1]
        final_filt_cont = filter_continuous_marginals(final_particles, len(obs_list) - 1)
        for eid, (em, ec) in final_exact_cont.items():
            if eid not in final_filt_cont:
                cont_errors.append(1.0)
                continue
            fm, fc = final_filt_cont[eid]
            cont_errors.append(continuous_error(em, ec, fm, fc))
        # missing entities
        exact_entities = set(final_exact_cont.keys())
        filt_entities = set(final_filt_cont.keys())
        missing = sorted(exact_entities - filt_entities)
        entity_coverage = (len(exact_entities & filt_entities) / len(exact_entities)) if exact_entities else 1.0
        exact_assign_keys = set(exact_assign.keys())
        ahc = (sum(1 for k in exact_assign_keys if emp_assign.get(k, 0.0) > 0.0) / len(exact_assign_keys)) if exact_assign_keys else 1.0
        efc = (expected_present_sum / above_floor_label_count) if above_floor_label_count > 0 else 1.0
        return {
            "per_det_kl": max(per_det_kls) if per_det_kls else 0.0,
            "assign_kl": assign_kl,
            "cont_error": max(cont_errors) if cont_errors else 0.0,
            "support_failures": support_failures,
            "support_failures_above_floor": support_failures_above_floor,
            "structural_proposal_support_violations": structural,
            "missing_entities": missing,
            "missing_entity_count": len(missing),
            "entity_coverage": entity_coverage,
            "assignment_history_coverage": ahc,
            "expected_finite_sample_coverage": efc,
            "above_floor_label_count": above_floor_label_count,
        }

    # P3 score (particles, not smoothed reweight)
    p3_res = score_engine(p3_snaps, False, observations, p3_snaps)
    # For P3, particles already joint; use empirical from particles (use_smoothed=False path uses snap.particles)
    # But p3_snaps particles = p3_result.particles for all epochs; empirical_det_from_particles uses particles. OK.

    # BF score (smoothed per_det via smoothed weights)
    bf_snaps_for_score = snaps
    # per_det smoothed
    bf_per_det_kls = []
    bf_support_failures = 0
    bf_support_failures_above_floor = 0
    bf_structural = 0
    bf_expected_present_sum = 0.0
    bf_above_floor_label_count = 0
    for epoch_index, (obs, snap) in enumerate(zip(observations, snaps)):
        exact_marg = exact.detection_marginals[epoch_index]
        emp_marg = smoothed_det_from_filter(filt, epoch_index)
        if emp_marg is None:
            emp_marg = {}
        for detection in obs.detections:
            exact_dist = exact_marg[detection.detection_id]
            emp_dist = emp_marg.get(detection.detection_id, {})
            bf_per_det_kls.append(kl_exact_filter(exact_dist, emp_dist))
            for label, prob in exact_dist.items():
                if prob > 1e-9 and emp_dist.get(label, 0.0) == 0.0:
                    bf_support_failures += 1
                    if prob > 1.0 / n_particles:
                        bf_support_failures_above_floor += 1
                        bf_above_floor_label_count += 1
                        p_present = 1.0 - (1.0 - prob) ** n_particles
                        bf_expected_present_sum += p_present
                        if (1.0 - prob) ** n_particles < 0.01:
                            bf_structural += 1
    # BF assign/cont from filtering particles (final)
    bf_emp_assign = empirical_assignment_distribution(snaps[-1].particles)
    bf_assign_kl = kl_exact_filter(exact.assignment_distribution, bf_emp_assign)
    bf_cont_errors = []
    bf_final_filt_cont = filter_continuous_marginals(snaps[-1].particles, len(observations) - 1)
    for eid, (em, ec) in exact.continuous_marginals[-1].items():
        if eid not in bf_final_filt_cont:
            bf_cont_errors.append(1.0)
            continue
        fm, fc = bf_final_filt_cont[eid]
        bf_cont_errors.append(continuous_error(em, ec, fm, fc))
    bf_missing = sorted(set(exact.continuous_marginals[-1].keys()) - set(bf_final_filt_cont.keys()))
    bf_entity_coverage = (len(set(exact.continuous_marginals[-1].keys()) & set(bf_final_filt_cont.keys())) / len(exact.continuous_marginals[-1])) if exact.continuous_marginals[-1] else 1.0
    bf_ahc = (sum(1 for k in exact.assignment_distribution if bf_emp_assign.get(k, 0.0) > 0.0) / len(exact.assignment_distribution)) if exact.assignment_distribution else 1.0
    bf_efc = (bf_expected_present_sum / bf_above_floor_label_count) if bf_above_floor_label_count > 0 else 1.0

    bf_res = {
        "per_det_kl": max(bf_per_det_kls) if bf_per_det_kls else 0.0,
        "assign_kl": bf_assign_kl,
        "cont_error": max(bf_cont_errors) if bf_cont_errors else 0.0,
        "support_failures": bf_support_failures,
        "support_failures_above_floor": bf_support_failures_above_floor,
        "structural_proposal_support_violations": bf_structural,
        "missing_entities": bf_missing,
        "missing_entity_count": len(bf_missing),
        "entity_coverage": bf_entity_coverage,
        "assignment_history_coverage": bf_ahc,
        "expected_finite_sample_coverage": bf_efc,
        "above_floor_label_count": bf_above_floor_label_count,
    }

    return {
        "case_id": None,
        "per_det_kl_p3": p3_res["per_det_kl"],
        "per_det_kl_bf": bf_res["per_det_kl"],
        "paired_diff_p3_minus_bf": p3_res["per_det_kl"] - bf_res["per_det_kl"],
        "assign_kl_p3": p3_res["assign_kl"],
        "assign_kl_bf": bf_res["assign_kl"],
        "cont_error_p3": p3_res["cont_error"],
        "cont_error_bf": bf_res["cont_error"],
        "p3": p3_res,
        "bf": bf_res,
    }


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"median": None, "p95": None, "p99": None, "max": None, "mean": None}
    return {"median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)), "max": float(np.max(arr)),
            "mean": float(np.mean(arr))}


def main():
    import os
    t1_target = int(os.environ.get("G4_T1_TARGET", "1000"))
    t2_target = int(os.environ.get("G4_T2_TARGET", "1000"))
    seed_offset = int(os.environ.get("G4_SEED_OFFSET", "0"))
    cap = int(os.environ.get("G4_ASSIGNMENT_CAP", "256"))
    node_cap = int(os.environ.get("G4_SEARCH_NODE_CAP", "256"))
    rng1 = np.random.default_rng(20260426 + seed_offset)
    rng2 = np.random.default_rng(20260427 + seed_offset)
    t1_results = []
    t2_results = []
    t1_attempts = 0
    t2_attempts = 0
    start = time.time()

    # T1
    t1_done = 0
    while t1_done < t1_target:
        t1_attempts += 1
        n = int(rng1.integers(1, 4))
        m = int(rng1.integers(1, 5))
        r = run_case(rng1, n, m, 1, seed=100000 + t1_done, cap=cap, node_cap=node_cap)
        if r is not None:
            r["case_id"] = f"T1-{t1_done:06d}"
            t1_results.append(r)
            t1_done += 1
        if t1_attempts % 50 == 0 or t1_done == t1_target:
            print(f"T1 attempts={t1_attempts} done={t1_done}/{t1_target} elapsed={time.time()-start:.1f}s", flush=True)

    # T2
    t2_done = 0
    while t2_done < t2_target:
        t2_attempts += 1
        n = int(rng2.integers(1, 3))
        m = int(rng2.integers(1, 3))
        r = run_case(rng2, n, m, 2, seed=200000 + t2_done, cap=cap, node_cap=node_cap)
        if r is not None:
            r["case_id"] = f"T2-{t2_done:06d}"
            t2_results.append(r)
            t2_done += 1
        if t2_attempts % 50 == 0 or t2_done == t2_target:
            print(f"T2 attempts={t2_attempts} done={t2_done}/{t2_target} elapsed={time.time()-start:.1f}s", flush=True)

    def agg(results, attempts):
        return {
            "n_complete": len(results),
            "n_attempts": attempts,
            "completeness": (len(results) / attempts) if attempts else None,
            "p3": {
                "per_det_kl": summarize([r["per_det_kl_p3"] for r in results]),
                "assign_kl": summarize([r["assign_kl_p3"] for r in results]),
                "cont_error": summarize([r["cont_error_p3"] for r in results]),
            },
            "bf": {
                "per_det_kl": summarize([r["per_det_kl_bf"] for r in results]),
                "assign_kl": summarize([r["assign_kl_bf"] for r in results]),
                "cont_error": summarize([r["cont_error_bf"] for r in results]),
            },
            "paired_diff_p3_minus_bf": summarize([r["paired_diff_p3_minus_bf"] for r in results]),
            "raw": results,
        }

    report = {
        "T1": agg(t1_results, t1_attempts),
        "T2": agg(t2_results, t2_attempts),
        "elapsed_seconds": time.time() - start,
        "cap": cap,
        "node_cap": node_cap,
        "seed_offset": seed_offset,
    }
    out_name = os.environ.get("G4_OUT", "RHAN-ATLAS/14_VALIDATION/g4_paired_cert_report.json")
    out = Path(out_name)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "raw" and k not in ("T1", "T2")}, indent=2))
    for t in ("T1", "T2"):
        print(t, json.dumps({k: v for k, v in report[t].items() if k != "raw"}, indent=2))


if __name__ == "__main__":
    main()

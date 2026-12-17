"""Forensic diagnostics for the G4 FL-RBPF comparison.

This script does not change production inference code or the frozen G4
thresholds.  It reproduces the stored aggregates, instruments the production
filter, and runs particle-count, seed, resampling, and MH ablations.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import rhan_atlas.belief.filter as filter_module
from rhan_atlas.belief.filter import BeliefFilter
from rhan_atlas.belief.types import (
    DetectionMeasurement,
    EpochObservation,
    FilterModel,
    InitialEntity,
)
from rhan_atlas.config.runtime import RuntimeConfig
from rhan_atlas.inference.assignment import parse_problem
from rhan_atlas.inference.dispatch import enumerate_assignments
from rhan_atlas.inference.resample import ResampleResult
from rhan_atlas.verification.flrbpf_reference import exact_posterior

EPS = 1e-12
BATCHES = [
    "RHAN-ATLAS/14_VALIDATION/g4_batch0.json",
    "RHAN-ATLAS/14_VALIDATION/g4_batch1.json",
    "RHAN-ATLAS/14_VALIDATION/g4_batch2.json",
    "RHAN-ATLAS/14_VALIDATION/g4_batch3.json",
]


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def kl(p, q):
    keys = list(set(p) | set(q))
    pp = np.asarray([p.get(k, 0.0) for k in keys]) + EPS
    qq = np.asarray([q.get(k, 0.0) for k in keys]) + EPS
    pp /= pp.sum()
    qq /= qq.sum()
    return float(np.sum(pp * np.log(pp / qq)))


def tv(p, q):
    keys = list(set(p) | set(q))
    return 0.5 * float(sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys))


def canonical(label):
    return "birth" if re.match(r"^b\d+_", str(label)) else label


def empirical_marginals(snap, epoch_index):
    counts = defaultdict(Counter)
    for particle in snap.particles:
        if len(particle.discrete_history) <= epoch_index:
            continue
        ed = particle.discrete_history[epoch_index]
        for i, (kind, entity) in enumerate(ed.destinations):
            det = ed.detection_ids[i]
            if kind == "E":
                label = canonical(entity)
            elif kind == "B":
                label = "birth"
            else:
                label = "clutter"
            counts[det][label] += 1
    out = {}
    for det, row in counts.items():
        total = sum(row.values())
        out[det] = {k: v / total for k, v in row.items()}
    return out


def empirical_assignments(snap):
    counts = Counter()
    for particle in snap.particles:
        key = []
        for ed in particle.discrete_history:
            row = []
            for kind, entity in ed.destinations:
                if kind == "E":
                    row.append(("E", canonical(entity)))
                elif kind == "B":
                    row.append(("B", "birth"))
                else:
                    row.append(("C", "clutter"))
            key.append(tuple(row))
        counts[tuple(key)] += 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def continuous_marginal(snap):
    grouped = defaultdict(list)
    weights = defaultdict(list)
    for particle in snap.particles:
        for entity, state in particle.continuous.items():
            grouped[entity].append(state)
            weights[entity].append(particle.weight)
    out = {}
    for entity, states in grouped.items():
        ws = np.asarray(weights[entity], dtype=np.float64)
        if ws.sum() <= 0:
            continue
        ws = ws / ws.sum()
        mean = np.sum(ws[:, None] * np.asarray([s.mean for s in states]), axis=0)
        cov = np.zeros((8, 8))
        for state, weight in zip(states, ws):
            delta = state.mean - mean
            cov += weight * (state.covariance + np.outer(delta, delta))
        out[entity] = (mean, cov)
    return out


def cont_error(exact, filt):
    em, ec = exact
    fm, fc = filt
    return max(
        float(np.linalg.norm(fm - em)) / max(float(np.linalg.norm(em)), 1e-6),
        float(np.linalg.norm(fc - ec, ord="fro")) / max(float(np.linalg.norm(ec, ord="fro")), 1e-12),
    )


def make_case(rng, n, m, t):
    init = []
    for i in range(n):
        A = rng.normal(size=(8, 8))
        init.append(InitialEntity(f"e{i}", rng.normal(size=8), np.linalg.cholesky(A @ A.T / 10 + np.eye(8) * 0.2)))
    dets = [
        DetectionMeasurement(
            f"d{j}",
            rng.normal(size=4),
            float(rng.uniform(-3.0, -0.5)),
            detector_log_mark=float(rng.uniform(-1.0, 0.0)),
            birth_log_mass=float(rng.uniform(-2.0, 0.0)),
            clutter_log_mass=float(rng.uniform(-2.0, 0.0)),
        )
        for j in range(m)
    ]
    if t == 1:
        obs = [EpochObservation(0, 0, tuple(dets))]
    else:
        obs = [EpochObservation(0, 0, tuple(dets)), EpochObservation(1, 100_000_000, tuple(dets))]
    return init, obs


def config_for(n, lag=30, mh_sweeps=2):
    return RuntimeConfig(
        particles_parent=n,
        particles_candidate=n,
        particles_retained=n,
        max_persistent_particles=3 * n,
        lag_epochs=lag,
        assignment_cap=256,
        assignment_work_cap=n * 256,
        search_node_cap=256,
        search_work_cap=n * 256,
        mh_sweeps=mh_sweeps,
    )


def instrument_case(rng, n, m, t, particles=512, seed=0, lag=30, mh_sweeps=2):
    init, observations = make_case(rng, n, m, t)
    model = FilterModel(q_pos=0.1, q_vel=0.1, survival_probability=1.0, clutter_log_density=-2.0)
    exact = exact_posterior(initial_entities=init, observations=observations, model=model)
    filt = BeliefFilter(model=model, config=config_for(particles, lag, mh_sweeps), seed=seed, initial_entities=init, initial_epoch=-1)
    terms = []
    original = filt._apply_assignment

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        terms.append(result[2].components())
        return result

    filt._apply_assignment = wrapped
    snaps = [filt.step(obs) for obs in observations]
    if any(s.status.state != "COMPLETE" for s in snaps):
        return None

    per_det = []
    support_all = 0
    support_floor = 0
    tvs = []
    max_abs = []
    for epoch_index, (obs, snap) in enumerate(zip(observations, snaps)):
        exact_m = exact.detection_marginals[epoch_index]
        emp_m = empirical_marginals(snap, epoch_index)
        for det in obs.detections:
            p = exact_m[det.detection_id]
            q = emp_m.get(det.detection_id, {})
            per_det.append(kl(p, q))
            tvs.append(tv(p, q))
            max_abs.append(max(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q)))
            npart = len(snap.particles)
            for label, prob in p.items():
                if prob > 1e-9 and q.get(label, 0.0) == 0:
                    support_all += 1
                    if prob > 1.0 / npart:
                        support_floor += 1

    exact_assign = exact.assignment_distribution
    emp_assign = empirical_assignments(snaps[-1])
    assign_kl = kl(exact_assign, emp_assign)

    exact_cont = exact.continuous_marginals[-1]
    filter_cont = continuous_marginal(snaps[-1])
    cont_errors = [cont_error(exact_cont[e], filter_cont[e]) for e in exact_cont if e in filter_cont]
    missing_cont = sum(1 for e in exact_cont if e not in filter_cont)
    cont_errors.extend([1.0] * missing_cont)

    weights = np.asarray([p.weight for p in snaps[-1].particles])
    final = snaps[-1]
    return {
        "per_det_kl": max(per_det) if per_det else 0.0,
        "assign_kl": assign_kl,
        "cont_error": max(cont_errors) if cont_errors else 0.0,
        "tv": max(tvs) if tvs else 0.0,
        "max_abs": max(max_abs) if max_abs else 0.0,
        "support_all": support_all,
        "support_floor": support_floor,
        "ess": float(final.status.ess),
        "max_weight": float(weights.max()) if weights.size else 0.0,
        "unique": int(final.status.unique_discrete_histories),
        "resampled": bool(final.status.resampled),
        "mh_performed": bool(final.status.mh_performed),
        "acceptance": list(final.status.rejuvenation_acceptance) if final.status.rejuvenation_acceptance else None,
        "term_assignment": float(terms[-1]["assignment_log_prior"]) if terms else None,
        "term_total": float(terms[-1]["total"]) if terms else None,
        "n_terms": len(terms),
    }


def reproduce():
    t1, t2 = [], []
    for name in BATCHES:
        data = json.loads(Path(name).read_text())
        t1.extend(data["T1"].get("raw", []))
        t2.extend(data["T2"].get("raw", []))
    return {
        "T1": {
            "n": len(t1),
            "per_det_kl": summarize([r["per_det_kl"] for r in t1]),
            "assign_kl": summarize([r["assign_kl"] for r in t1]),
            "cont_error": summarize([r["cont_error"] for r in t1]),
            "support_all": sum(r["support_failures"] for r in t1),
            "support_floor": sum(r["support_failures_above_floor"] for r in t1),
        },
        "T2": {
            "n": len(t2),
            "per_det_kl": summarize([r["per_det_kl"] for r in t2]),
            "assign_kl": summarize([r["assign_kl"] for r in t2]),
            "cont_error": summarize([r["cont_error"] for r in t2]),
            "support_all": sum(r["support_failures"] for r in t2),
            "support_floor": sum(r["support_failures_above_floor"] for r in t2),
        },
    }


def run_instrument(n1=200, n2=300):
    rng = np.random.default_rng(777)
    results = {"T1": [], "T2": []}
    for i in range(n1):
        r = instrument_case(rng, int(rng.integers(1, 4)), int(rng.integers(1, 5)), 1, seed=1000 + i)
        if r:
            results["T1"].append(r)
    for i in range(n2):
        r = instrument_case(rng, int(rng.integers(1, 3)), int(rng.integers(1, 3)), 2, seed=2000 + i)
        if r:
            results["T2"].append(r)

    out = {}
    for key, rows in results.items():
        out[key] = {
            "n": len(rows),
            "per_det_kl": summarize([r["per_det_kl"] for r in rows]),
            "assign_kl": summarize([r["assign_kl"] for r in rows]),
            "cont_error": summarize([r["cont_error"] for r in rows]),
            "tv": summarize([r["tv"] for r in rows]),
            "max_abs": summarize([r["max_abs"] for r in rows]),
            "ess": summarize([r["ess"] for r in rows]),
            "max_weight": summarize([r["max_weight"] for r in rows]),
            "unique": summarize([r["unique"] for r in rows]),
            "resampled_fraction": float(np.mean([r["resampled"] for r in rows])),
            "mh_fraction": float(np.mean([r["mh_performed"] for r in rows])),
            "support_all": sum(r["support_all"] for r in rows),
            "support_floor": sum(r["support_floor"] for r in rows),
            "term_assignment": summarize([r["term_assignment"] for r in rows if r["term_assignment"] is not None]),
            "term_total": summarize([r["term_total"] for r in rows if r["term_total"] is not None]),
        }
    return out


def run_weight_audit(cases=100):
    rng = np.random.default_rng(888)
    diffs = []
    zdiffs = []
    for _ in range(cases):
        n = int(rng.integers(1, 4))
        m = int(rng.integers(1, 4))
        init, obs = make_case(rng, n, m, 1)
        model = FilterModel(q_pos=0.1, q_vel=0.1, survival_probability=1.0, clutter_log_density=-2.0)
        exact = exact_posterior(initial_entities=init, observations=obs, model=model)
        filt = BeliefFilter(model=model, config=config_for(64), seed=1, initial_entities=init, initial_epoch=-1)
        active = tuple(sorted(e.entity_id for e in init))
        continuous = {e.entity_id: e.state for e in init}
        existence = {e.entity_id: True for e in init}
        categorical = {e.entity_id: model.categorical_prior for e in init}
        dets = obs[0].detections
        assoc = [[model.default_association_log_mass] * len(active) for _ in dets]
        problem = parse_problem({
            "n_entities": len(active),
            "entity_ids": list(active),
            "n_detections": len(dets),
            "detection_ids": [d.detection_id for d in dets],
            "association_log_masses": assoc,
            "birth_log_masses": [d.birth_log_mass for d in dets],
            "clutter_log_masses": [d.clutter_log_mass for d in dets],
            "existence": [True] * len(active),
            "base_log_mass": 0.0,
        })
        assignments = enumerate_assignments(problem, assignment_cap=256).assignments
        exact_map = {h.choices_history[0]: h.log_mass for h in exact.hypotheses}
        logs = []
        for assignment in assignments:
            ev = filt._evaluate_one_assignment(
                assignment=assignment,
                active_entities=active,
                continuous=continuous,
                existence=existence,
                categorical=categorical,
                survival_log=0.0,
                died=[],
                detections=dets,
                observation=obs[0],
                particle=filt.particles[0],
            )
            logs.append(ev["log_joint"])
            diffs.append(abs(ev["log_joint"] - exact_map[assignment.choices]))
        if logs:
            zdiffs.append(abs(math.log(sum(math.exp(v) for v in logs)) - exact.log_partition))
    return {
        "cases": cases,
        "assignment_log_joint_max_abs_diff": max(diffs) if diffs else None,
        "partition_max_abs_diff": max(zdiffs) if zdiffs else None,
        "assignment_log_joint_mean_abs_diff": float(np.mean(diffs)) if diffs else None,
    }


def run_sweep(n1=60, n2=40):
    rng = np.random.default_rng(999)
    cases1 = [(int(rng.integers(1, 4)), int(rng.integers(1, 5))) for _ in range(n1)]
    cases2 = [(int(rng.integers(1, 3)), int(rng.integers(1, 3))) for _ in range(n2)]
    out = {}
    for particles in (128, 256, 512):
        rng1 = np.random.default_rng(999)
        rows1 = []
        for i, (n, m) in enumerate(cases1):
            r = instrument_case(rng1, n, m, 1, particles=particles, seed=5000 + i)
            if r:
                rows1.append(r)
        rng2 = np.random.default_rng(1999)
        rows2 = []
        for i, (n, m) in enumerate(cases2):
            r = instrument_case(rng2, n, m, 2, particles=particles, seed=6000 + i)
            if r:
                rows2.append(r)
        out[str(particles)] = {
            "T1": {
                "n": len(rows1),
                "per_det_kl": summarize([r["per_det_kl"] for r in rows1]),
                "assign_kl": summarize([r["assign_kl"] for r in rows1]),
                "support_all": sum(r["support_all"] for r in rows1),
                "support_floor": sum(r["support_floor"] for r in rows1),
            },
            "T2": {
                "n": len(rows2),
                "per_det_kl": summarize([r["per_det_kl"] for r in rows2]),
                "assign_kl": summarize([r["assign_kl"] for r in rows2]),
                "support_all": sum(r["support_all"] for r in rows2),
                "support_floor": sum(r["support_floor"] for r in rows2),
            },
        }
    return out


def run_seeds(n1=60, n2=40):
    rng = np.random.default_rng(1234)
    cases1 = [(int(rng.integers(1, 4)), int(rng.integers(1, 5))) for _ in range(n1)]
    cases2 = [(int(rng.integers(1, 3)), int(rng.integers(1, 3))) for _ in range(n2)]
    out = {}
    for seed in range(5):
        rng1 = np.random.default_rng(1234)
        rows1 = [instrument_case(rng1, n, m, 1, seed=7000 + seed * 100 + i) for i, (n, m) in enumerate(cases1)]
        rng2 = np.random.default_rng(2234)
        rows2 = [instrument_case(rng2, n, m, 2, seed=8000 + seed * 100 + i) for i, (n, m) in enumerate(cases2)]
        rows1 = [r for r in rows1 if r]
        rows2 = [r for r in rows2 if r]
        out[str(seed)] = {
            "T1_median": float(np.median([r["per_det_kl"] for r in rows1])) if rows1 else None,
            "T1_assign_median": float(np.median([r["assign_kl"] for r in rows1])) if rows1 else None,
            "T2_median": float(np.median([r["per_det_kl"] for r in rows2])) if rows2 else None,
            "T2_assign_median": float(np.median([r["assign_kl"] for r in rows2])) if rows2 else None,
        }
    return out


def forced_resample(weights, rng, *, ess_fraction=0.5):
    result = _ORIGINAL_RESAMPLE(weights, rng, ess_fraction=ess_fraction)
    if result.resampled:
        return result
    count = len(weights)
    draw = float(rng.random())
    cumulative = np.cumsum(np.asarray(weights, dtype=np.float64))
    cumulative[-1] = 1.0
    positions = (draw + np.arange(count, dtype=np.float64)) / count
    indices = np.clip(np.searchsorted(cumulative, positions, side="right"), 0, count - 1)
    return ResampleResult(
        indices=tuple(int(i) for i in indices),
        pre_ess=result.pre_ess,
        post_ess=float(count),
        uniform_draw=draw,
        resampled=True,
        reason="FORCED_DIAGNOSTIC",
        status="OK",
    )


_ORIGINAL_RESAMPLE = filter_module.systematic_resample


def run_resample_ablation(n1=60, n2=40, particles=64):
    rng = np.random.default_rng(4242)
    cases1 = [(int(rng.integers(1, 4)), int(rng.integers(1, 5))) for _ in range(n1)]
    cases2 = [(int(rng.integers(1, 3)), int(rng.integers(1, 3))) for _ in range(n2)]
    modes = {
        "baseline": (False, 2),
        "baseline_mh0": (False, 0),
        "forced_resample_mh0": (True, 0),
        "forced_resample_mh2": (True, 2),
    }
    out = {}
    for name, (force, sweeps) in modes.items():
        filter_module.systematic_resample = forced_resample if force else _ORIGINAL_RESAMPLE
        rng1 = np.random.default_rng(4242)
        rows1 = [instrument_case(rng1, n, m, 1, particles=particles, seed=9000 + i, mh_sweeps=sweeps) for i, (n, m) in enumerate(cases1)]
        rng2 = np.random.default_rng(5242)
        rows2 = [instrument_case(rng2, n, m, 2, particles=particles, seed=9100 + i, mh_sweeps=sweeps) for i, (n, m) in enumerate(cases2)]
        rows1 = [r for r in rows1 if r]
        rows2 = [r for r in rows2 if r]
        out[name] = {
            "T1": {
                "n": len(rows1),
                "per_det_kl_median": float(np.median([r["per_det_kl"] for r in rows1])) if rows1 else None,
                "assign_kl_median": float(np.median([r["assign_kl"] for r in rows1])) if rows1 else None,
                "resampled_fraction": float(np.mean([r["resampled"] for r in rows1])),
                "mh_fraction": float(np.mean([r["mh_performed"] for r in rows1])),
            },
            "T2": {
                "n": len(rows2),
                "per_det_kl_median": float(np.median([r["per_det_kl"] for r in rows2])) if rows2 else None,
                "assign_kl_median": float(np.median([r["assign_kl"] for r in rows2])) if rows2 else None,
                "resampled_fraction": float(np.mean([r["resampled"] for r in rows2])),
                "mh_fraction": float(np.mean([r["mh_performed"] for r in rows2])),
            },
        }
    filter_module.systematic_resample = _ORIGINAL_RESAMPLE
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["reproduce", "instrument", "weights", "sweep", "seeds", "ablate", "all"], default="reproduce")
    parser.add_argument("--n1", type=int, default=60)
    parser.add_argument("--n2", type=int, default=100)
    args = parser.parse_args()
    if args.mode == "reproduce":
        report = reproduce()
    elif args.mode == "instrument":
        report = run_instrument(args.n1, args.n2)
    elif args.mode == "weights":
        report = run_weight_audit()
    elif args.mode == "sweep":
        report = run_sweep(args.n1, args.n2)
    elif args.mode == "seeds":
        report = run_seeds(args.n1, args.n2)
    elif args.mode == "ablate":
        report = run_resample_ablation(args.n1, args.n2)
    else:
        report = {
            "reproduce": reproduce(),
            "weights": run_weight_audit(),
            "instrument": run_instrument(),
            "sweep": run_sweep(),
            "seeds": run_seeds(),
            "ablate": run_resample_ablation(),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

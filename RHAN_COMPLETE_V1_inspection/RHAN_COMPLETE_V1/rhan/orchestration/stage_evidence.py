"""S4: evidence integration, dependence, belief revision and decisions (W3) - gates G4 and G5.

Protocol (DEV is split BY SEQUENCE into a fit half and an eval half; CALIB/TEST are not touched here, TRAIN only through the S1/S2/S3 models):

    DEV-fit   dependence model, evidence gains (one scalar per pooling rule), decision thresholds (tau_accept, margin_min)
    DEV-eval  every number reported here; the best conventional baseline is chosen on DEV-fit, never on DEV-eval

Fair baselines: every pooling rule - the redundancy-aware set integrator and the conventional ones (naive sum, mean logit, de-duplicated sum,
max confidence, probability average) - gets its own single scalar gain fitted on DEV-fit, so the comparison isolates the *structure* of the pooling
(who gets weight, how redundancy is treated) and not one rule merely being better scaled than another.

Streams: a "view stream" is the first k views of a sequence in an acquisition order (consecutive frames = maximal redundancy; spread = frames chosen
far apart).  Both are evaluated; the primary G4 metric pools both.  Nothing here claims the integrator is better: it measures it.
"""
from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from ..api.records import RecordFactory
from ..belief.contradiction import ContradictionConfig
from ..belief.engine import BeliefEngine, DecisionConfig
from ..core.errors import StageBlocked
from ..core.provenance import Decision, MaskSource, SplitRole
from ..core.seed import derive_seed
from ..core.types import EvidenceRecord
from ..evaluation.stats import CI, cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from ..evidence.dependence import (DependenceConfig, DependenceModel, IndependentDependence, fit_dependence, pair_covariates,
                                   residual_correlation_targets)
from ..evidence.integrator import BASELINES, IntegratorConfig, baseline_belief, centred_log_score, integrate_set
from ..evidence.thresholds import derive_decision_thresholds
from ..ledger.ledger import EvidenceLedger
from ..reliability.calibrators import calibrator_from_dict
from ..reliability.certificate import ReliabilityRegistry
from ..reliability.metrics import auroc, ece_with_ci, entropy, nll_per_item, softmax
from .common import cluster_bootstrap_stat, load_data, load_logits, role_indices, split_halves
from .configs import EvidenceConfig
from .context import StageContext, StageOutcome, StageStatus
from .stage_reliability import head_inputs, row_quality_visibility, seq_set_id

ACCEPTING = (Decision.ACCEPT, Decision.RETAIN, Decision.REVISE)
SET_METHODS = ("set_fitted", "set_heuristic")                    # the rule under test (fitted / unfitted dependence prior)
ABLATIONS = ("set_independent", "set_unconstrained_gls", "set_raw_unit_gain", "set_calibrated_unit_gain")
UNIT_GAIN = ("set_raw_unit_gain", "set_calibrated_unit_gain")    # NO gain is fitted for these arms: they show what the scores are worth as given
ALL_METHODS = SET_METHODS + ABLATIONS + BASELINES
REL_TOL = 0.10                                                    # near-copy property tolerance: >= 90% of the independence-assumption inflation removed


# ------------------------------------------------------------------------------------------------------------------ small helpers
def spread_order(n: int) -> List[int]:
    """Deterministic farthest-point order of positions 0..n-1 (0, n-1, then repeatedly the position furthest from all chosen)."""
    if n <= 2:
        return list(range(n))
    order, remaining = [0, n - 1], set(range(1, n - 1))
    while remaining:
        best = max(sorted(remaining), key=lambda j: min(abs(j - c) for c in order))
        order.append(best)
        remaining.remove(best)
    return order


def acquisition_order(n: int, mode: str) -> List[int]:
    return list(range(n)) if mode == "consecutive" else spread_order(n)


MAX_GAIN = 30.0     # D-032: an evidence gain above this is never needed; past it the NLL surface is flat and the optimum is not identified


def fit_gain_info(Z: np.ndarray, y: np.ndarray, max_gain: float = MAX_GAIN, flat_tol: float = 1e-3) -> Dict[str, Any]:
    """The one scalar g minimising the mean NLL of softmax(g * Z), searched on log g in [-7, ln max_gain].

    D-032: the old search ran to e^7 (about 1100).  On easy data the NLL is ~0 for every large g, the minimum is not identified, and the
    optimiser landed anywhere on the plateau (146.6 in one run, 0.87 in another on identical config).  Now: (1) the upper bound is `max_gain`;
    (2) among all gains whose NLL is within `flat_tol` of the best, the SMALLEST is returned (a plateau resolves to its least extreme member, so
    the answer is a function of the data and not of the optimiser's path); (3) `capped` / `flat` report when either rule was needed."""
    def f(lg: float) -> float:
        return float(nll_per_item(softmax(np.exp(lg) * Z), y).mean())
    hi = float(np.log(max_gain))
    r = minimize_scalar(f, bounds=(-7.0, hi), method="bounded", options={"xatol": 1e-6})
    best_lg, best_f = float(r.x), float(r.fun)
    # the bounded search may stop anywhere on a plateau: walk down to the smallest log-gain still within flat_tol of the best value
    grid = np.linspace(-7.0, best_lg, 200)
    vals = np.array([f(float(g)) for g in grid])
    ok = np.nonzero(vals <= best_f + flat_tol)[0]
    lg = float(grid[ok[0]]) if len(ok) else best_lg
    flat = bool(lg < best_lg - 0.1)          # the plateau mattered: the answer differs from the raw optimum by more than 10%
    return {"gain": float(np.exp(lg)), "nll": f(lg), "nll_at_search_optimum": best_f, "capped": bool(best_lg > hi - 1e-3), "flat": flat,
            "max_gain": float(max_gain), "flat_tol": float(flat_tol)}


def fit_gain(Z: np.ndarray, y: np.ndarray) -> float:
    return float(fit_gain_info(Z, y)["gain"])


def _ci(ci: CI) -> Dict[str, float]:
    return ci.to_dict()


class RecordCache:
    """Canonical EvidenceRecords for DEV rows, built once through the shared RecordFactory (so S4 and the inference API build evidence identically)."""

    def __init__(self, factory: RecordFactory, vd, logits: np.ndarray, feats: np.ndarray, q: np.ndarray, vis: np.ndarray, boxes: Optional[np.ndarray],
                 epistemic: np.ndarray, ood: np.ndarray, p_correct: np.ndarray):
        self.f, self.vd, self.logits, self.feats, self.q, self.vis, self.boxes = factory, vd, logits, feats, q, vis, boxes
        self.epi, self.ood, self.pc = epistemic, ood, p_correct
        self._rec: Dict[int, EvidenceRecord] = {}
        self._eid: Dict[int, str] = {}
        self.feat_by_eid: Dict[str, np.ndarray] = {}
        self.feat_by_image: Dict[str, np.ndarray] = {}

    def make(self, i: int, image_suffix: str = "", logit_shift: Optional[np.ndarray] = None, scale: float = 1.0) -> EvidenceRecord:
        vd = self.vd
        lg = self.logits[i] * scale + (0.0 if logit_shift is None else logit_shift)
        return self.f.make(lg, vd.seq_ids[i], int(vd.frame_ids[i]), vd.image_ids[i] + image_suffix, camera=vd.cameras[i], visibility=float(self.vis[i]),
                           quality=float(self.q[i]), box=None if self.boxes is None else self.boxes[i], epistemic=float(self.epi[i]), ood_score=float(self.ood[i]),
                           p_correct=None if np.isnan(self.pc[i]) else float(self.pc[i])).canonical()

    def rec(self, i: int) -> EvidenceRecord:
        if i not in self._rec:
            r = self.make(i)
            self._rec[i], self._eid[i] = r, r.evidence_id
            self.feat_by_eid[self._eid[i]] = self.feats[i]
            self.feat_by_image[r.meta.image_sha256] = self.feats[i]
        return self._rec[i]

    def eid(self, i: int) -> str:
        self.rec(i)
        return self._eid[i]

    def add_variant(self, r: EvidenceRecord, feat: np.ndarray) -> EvidenceRecord:
        r = r.canonical()
        self.feat_by_eid[r.evidence_id] = feat
        self.feat_by_image[r.meta.image_sha256] = feat
        return r


# ------------------------------------------------------------------------------------------------------------------ dependence
def fit_dependence_half(ctx: StageContext, cfg: EvidenceConfig, vd, rc: RecordCache, fit_seqs: Sequence[str], y: np.ndarray, partition_id: str) -> DependenceModel:
    rng = np.random.default_rng(derive_seed("s4-dep-pairs", ctx.seed))
    dcfg = DependenceConfig()
    rows = sorted({int(i) for s in fit_seqs for i in vd.seq_index[s]})
    local = {g: k for k, g in enumerate(rows)}
    S = np.stack([centred_log_score(rc.rec(i), IntegratorConfig()) for i in rows])
    within: List[Tuple[int, int]] = []
    for s in fit_seqs:
        r_ = [int(i) for i in vd.seq_index[s]]
        P = [(a, b) for k, a in enumerate(r_) for b in r_[k + 1:]]
        if len(P) > 60:
            P = [P[j] for j in rng.choice(len(P), 60, replace=False)]
        within += P
    cross: List[Tuple[int, int]] = []
    seqs = list(fit_seqs)
    while len(cross) < len(within) and len(seqs) >= 2:
        a, b = rng.choice(len(seqs), 2, replace=False)
        cross.append((int(rng.choice(vd.seq_index[seqs[a]])), int(rng.choice(vd.seq_index[seqs[b]]))))
    pairs = within + cross
    if len(pairs) < 10:
        raise StageBlocked(f"too few DEV-fit pairs ({len(pairs)}) to fit the dependence model")
    fmean = np.stack([rc.feats[i] for i in rows]).mean(0)
    cov = np.stack([pair_covariates(rc.rec(a), rc.rec(b), rc.feats[a], rc.feats[b], dcfg, fmean)[0] for a, b in pairs])
    target = residual_correlation_targets(S, y[rows], np.array([[local[a], local[b]] for a, b in pairs]))
    return fit_dependence(cov, target, dcfg, n_boot=cfg.dep_boot, seed=ctx.seed, l2=cfg.dep_l2, partition_id=partition_id, feature_mean=fmean,
                          monotone=cfg.monotone_dependence)


# ------------------------------------------------------------------------------------------------------------------ view-stream items
def make_items(vd, seqs: Sequence[str], max_prefix: int) -> List[Tuple[str, str, int, List[int]]]:
    items = []
    for s in seqs:
        rows = [int(i) for i in vd.seq_index[s]]
        n = len(rows)
        for mode in ("consecutive", "spread"):
            order = acquisition_order(n, mode)
            for k in range(1, min(max_prefix, n) + 1):
                items.append((s, mode, k, [rows[j] for j in sorted(order[:k])]))
    return items


def pooled_vectors(recs: List[EvidenceRecord], feat_map: Dict[str, np.ndarray], C: int, models: Dict[str, Tuple[DependenceModel, IntegratorConfig]]
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], float]:
    """One log-score vector per pooling rule (belief = softmax(gain * z)) plus n_eff of the set integrators."""
    z: Dict[str, np.ndarray] = {}
    n_eff: Dict[str, float] = {}
    n_unique = 0.0
    for name, (dep, icfg) in models.items():
        it = integrate_set(recs, dep, icfg, C, features=feat_map)
        z[name], n_eff[name], n_unique = it.pooled_evidence, it.n_eff, float(it.n_unique)
    base_cfg = IntegratorConfig()
    for b in BASELINES:
        z[b] = np.log(np.clip(baseline_belief(b, recs, C, base_cfg), 1e-300, 1.0))
    return z, n_eff, n_unique


# ------------------------------------------------------------------------------------------------------------------ engine runs
def run_stream(vd, rc: RecordCache, rows: Sequence[int], classes, dep: DependenceModel, icfg: IntegratorConfig, dcfg: DecisionConfig,
               ledger_path: Optional[Path] = None, ledger_id: str = "s4", reverse: bool = False) -> BeliefEngine:
    ledger = EvidenceLedger(ledger_path, ledger_id=ledger_id)
    eng = BeliefEngine(ledger, classes, dep, icfg, ContradictionConfig(), dcfg, feature_provider=lambda r: rc.feat_by_image.get(r.meta.image_sha256))
    seq = list(rows)[::-1] if reverse else list(rows)
    for t, i in enumerate(seq):
        eng.add_evidence(rc.rec(i), budget_remaining=len(seq) - 1 - t)
    return eng


def stream_rows(vd, seq: str, mode: str, m: int) -> List[int]:
    rows = [int(i) for i in vd.seq_index[seq]]
    order = acquisition_order(len(rows), mode)
    return [rows[j] for j in order[:m]]


def snapshot_arrays(engines: Sequence[Tuple[str, int, BeliefEngine]]) -> Dict[str, np.ndarray]:
    p, lm, ok, cl = [], [], [], []
    for seq, label, eng in engines:
        for s in eng.history:
            if s.decision in ACCEPTING:
                p.append(s.p_top)
                lm.append(s.log_margin)
                ok.append(float(s.top_class == label))
                cl.append(seq)
    return {"p": np.array(p), "lm": np.array(lm), "ok": np.array(ok), "clusters": np.array(cl)}


def _ratio(num: np.ndarray, den: np.ndarray) -> float:
    d = float(den.sum())
    return float((num * den).sum() / d) if d > 0 else float("nan")


# ------------------------------------------------------------------------------------------------------------------ property checks
def property_checks(ctx: StageContext, cfg: EvidenceConfig, vd, rc: RecordCache, classes, dep: DependenceModel, icfg: IntegratorConfig,
                    seqs: Sequence[str], work: Path) -> Dict[str, Any]:
    rng = np.random.default_rng(derive_seed("s4-props", ctx.seed))
    C = classes.n
    res: Dict[str, Any] = {"n_sequences": 0}
    perm_ok = dup_ok = repro_ok = stable_ok = True
    infl: List[float] = []                    # n_eff gained by the near-copies relative to the gain under independence (1.0 = no discount)
    disp: List[float] = []                    # pooled-evidence displacement relative to the displacement under independence
    p_shift_set: List[float] = []             # informational: signed change of the top probability (set rule / naive sum, each at unit gain)
    p_shift_naive: List[float] = []
    for s in list(seqs)[: cfg.n_property_checks]:
        rows = stream_rows(vd, s, "spread", cfg.max_prefix)
        if len(rows) < 2:
            continue
        res["n_sequences"] += 1
        recs = [rc.rec(i) for i in rows]
        fm = rc.feat_by_eid
        ref = integrate_set(recs, dep, icfg, C, features=fm)
        for _ in range(3):
            perm = [recs[j] for j in rng.permutation(len(recs))]
            perm_ok &= integrate_set(perm, dep, icfg, C, features=fm).belief_hash == ref.belief_hash
        dup = integrate_set(recs + [recs[0], recs[0]], dep, icfg, C, features=fm)
        dup_ok &= dup.belief_hash == ref.belief_hash and bool(dup.merged_duplicates)
        repro_ok &= integrate_set(recs, dep, icfg, C, features=fm).belief_hash == ref.belief_hash
        # near-copies: same view re-encoded (different bytes => different dedup key), logits equal up to 1e-3, features equal up to 1e-3
        M = 4
        copies = []
        for c in range(M):
            jit = rng.normal(0, 1e-3, C)
            cr = rc.add_variant(rc.make(rows[0], image_suffix=f"|nearcopy{c}", logit_shift=jit), rc.feats[rows[0]] + rng.normal(0, 1e-3, rc.feats.shape[1]))
            copies.append(cr)
        inf = integrate_set(recs + copies, dep, icfg, C, features=rc.feat_by_eid)
        ind = integrate_set(recs + copies, IndependentDependence(), icfg, C, features=rc.feat_by_eid)       # what the same copies would add if they were independent
        d_ind_n = ind.n_eff - ref.n_eff
        d_ind_e = float(np.linalg.norm(ind.pooled_evidence - ref.pooled_evidence))
        if d_ind_n > 1e-9:
            infl.append((inf.n_eff - ref.n_eff) / d_ind_n)
        if d_ind_e > 1e-9:
            disp.append(float(np.linalg.norm(inf.pooled_evidence - ref.pooled_evidence)) / d_ind_e)
        nv_ref, nv_cp = baseline_belief("naive_sum", recs, C, IntegratorConfig()), baseline_belief("naive_sum", recs + copies, C, IntegratorConfig())
        p_shift_set.append(float(inf.belief.max() - ref.belief.max()))
        p_shift_naive.append(float(nv_cp.max() - nv_ref.max()))
        # numerical stability: huge logits, many near-identical records, zero quality
        big = [rc.add_variant(rc.make(rows[0], image_suffix=f"|big{c}", scale=1e4, logit_shift=rng.normal(0, 1e-3, C)), rc.feats[rows[0]]) for c in range(32)]
        try:
            st = integrate_set(big, dep, icfg, C, features=rc.feat_by_eid)
            stable_ok &= bool(np.all(np.isfinite(st.belief)) and abs(st.belief.sum() - 1.0) < 1e-9 and np.isfinite(st.n_eff))
        except Exception:                               # noqa: BLE001 - any exception here is itself a stability failure
            stable_ok = False
    res.update({"permutation_invariant": bool(perm_ok), "exact_duplicate_invariant": bool(dup_ok), "reproducible_within_run": bool(repro_ok),
                "numerically_stable": bool(stable_ok),
                "near_copy_n_eff_ratio_vs_independence": [round(v, 6) for v in infl], "near_copy_evidence_displacement_ratio_vs_independence": [round(v, 6) for v in disp],
                "near_copy_top_probability_change_set_rule": [round(v, 6) for v in p_shift_set],
                "near_copy_top_probability_change_naive_sum_unit_gain": [round(v, 6) for v in p_shift_naive]})
    res["no_confidence_inflation_under_duplicates"] = bool(infl) and bool(disp) and max(infl) <= REL_TOL and max(disp) <= REL_TOL
    res["tolerances"] = {"relative_to_independence": REL_TOL,
                         "note": "property-test tolerance, not a gate threshold: with M near-copies of one view, the set rule may add at most 10% of the effective "
                                 "evidence (and move the pooled evidence by at most 10%) that the SAME rule would add if the copies were independent"}
    return res


def ledger_checks(work: Path, demos: Sequence[Tuple[str, Path]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_ledgers": len(demos)}
    ok = True
    levels = set()
    for seq, path in demos:
        led = EvidenceLedger.load(path, ledger_id=f"demo-{seq}")
        rep = led.verify()
        ok &= rep.ok
        levels.add(rep.level)
    out["unverified_image_bindings"] = int(sum(EvidenceLedger.load(p_, ledger_id=f"demo-{s_}").verify().unverified_image_bindings for s_, p_ in demos))
    out["all_verify"] = bool(ok and demos)
    out["assurance_level"] = sorted(levels)
    out["assurance_note"] = "chain-only: detects accidental corruption, NOT truncation or re-chaining by a writer of the file (needs an anchor/MAC)"
    if demos:
        seq, path = demos[0]
        led = EvidenceLedger.load(path, ledger_id=f"demo-{seq}")
        anchor = led.anchor()
        tampered = EvidenceLedger(None, ledger_id=f"demo-{seq}")
        tampered.entries = [dict(e) for e in led.entries]
        body = dict(tampered.entries[0]["body"])
        body["binding"] = "tampered"
        tampered.entries[0] = {**tampered.entries[0], "body": body}
        truncated = EvidenceLedger(None, ledger_id=f"demo-{seq}")
        truncated.entries = [dict(e) for e in led.entries[:-1]]
        out["tamper_detected"] = not tampered.verify().ok
        out["truncation_passes_chain_only"] = truncated.verify().ok
        out["truncation_detected_with_anchor"] = not truncated.verify(anchor=anchor).ok
    return out


def machinery_cases(rc: RecordCache, vd, classes, dep: DependenceModel, icfg: IntegratorConfig, dcfg: DecisionConfig, fac: RecordFactory) -> Dict[str, Any]:
    """Stylised streams that must land in DIFFERENT report kinds (contradiction / uncertainty / absence) and must abstain when unresolved."""
    C = classes.n
    cams = [c for c in vd.cameras if c is not None]

    def mk(logits, seq, frame, cam_i, q=1.0):
        return fac.make(np.asarray(logits, float), seq, frame, f"case|{seq}|{frame}", camera=cams[cam_i % len(cams)] if cams else None, quality=q,
                        box=[0.1 * (frame % 5), 0.1, 0.6, 0.7]).canonical()

    def peaked(c, m=6.0):
        v = np.zeros(C)
        v[c] = m
        return v

    cases = {"contradiction": [mk(peaked(0), "A", 0, 0), mk(peaked(0), "B", 1, 7), mk(peaked(1), "C", 2, 15), mk(peaked(1), "D", 3, 23)],
             "uncertainty": [mk(np.zeros(C), "E", 0, 0), mk(np.zeros(C) + 1e-3, "F", 1, 9), mk(np.zeros(C), "G", 2, 17)],
             "absence": [mk(peaked(0), "H", 0, 0, q=0.0)]}
    out: Dict[str, Any] = {}
    kinds, decisions = {}, {}
    for name, recs in cases.items():
        eng = BeliefEngine(EvidenceLedger(None, ledger_id=f"case-{name}"), classes, dep, icfg, ContradictionConfig(), dcfg)
        for t, r in enumerate(recs):
            snap = eng.add_evidence(r, budget_remaining=0)
        kinds[name], decisions[name] = snap.contradiction["kind"], snap.decision.value
    out["kinds"], out["final_decisions_budget_0"] = kinds, decisions
    out["contradiction_distinct_from_uncertainty"] = kinds["contradiction"] == "CONTRADICTION" and kinds["uncertainty"] != "CONTRADICTION" \
        and kinds["contradiction"] != kinds["uncertainty"]
    out["abstains_when_unresolved"] = all(Decision(decisions[k]) == Decision.ABSTAIN for k in ("contradiction", "uncertainty", "absence"))
    return out


# ------------------------------------------------------------------------------------------------------------------ the stage
def run_s4(ctx: StageContext) -> StageOutcome:
    cfg: EvidenceConfig = ctx.cfg                       # type: ignore[assignment]
    which = cfg.logits_from
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    dv = ix[SplitRole.DEV]
    y, C = vd.labels, vd.classes.n
    fit_rows, eval_rows = split_halves(vd, dv, "s4-dev")
    fit_seqs = sorted({vd.seq_ids[i] for i in fit_rows})
    eval_seqs = sorted({vd.seq_ids[i] for i in eval_rows})
    for name, ss in (("DEV-fit", fit_seqs), ("DEV-eval", eval_seqs)):
        if len(ss) < cfg.min_clusters_per_half:
            raise StageBlocked(f"S4 needs at least {cfg.min_clusters_per_half} DEV sequences in each half; {name} has {len(ss)}")
    logits = load_logits(ctx, which)
    X, _ = head_inputs(ctx, vd, which)
    q_all, vis_all = row_quality_visibility(ctx, vd, which)
    boxes = ctx.load_npy("S2", "boxes.npy") if which == "S2" else None
    epi, ood, pc = ctx.load_npy("S3", "epistemic.npy"), ctx.load_npy("S3", "ood_score.npy"), ctx.load_npy("S3", "p_correct.npy")
    calibrator = calibrator_from_dict(ctx.read_json("S3", "calibrator.json"))
    model_id = f"rhan-{which}-head:{ctx.layout.digest_of(which)}"
    registry = ReliabilityRegistry(None, accept_development=False)      # production-style: no certificate in it, so nothing here is VALIDATED
    mask_source = MaskSource.PREDICTED if which == "S2" else MaskSource.NONE
    fac = RecordFactory(vd.classes, model_id, vd.encoder_id or "unknown", calibrator, registry, mask_source, vd.source,
                        "file_bytes" if vd.source == "feature-store" else "synthetic_id")
    rc = RecordCache(fac, vd, logits, X, q_all, vis_all, boxes, epi, ood, pc)
    work = ctx.dir / "_work"
    demo_dir = ctx.dir / "demo"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)                          # ledgers are append-only files: a resumed stage must not continue an old one
    demo_dir.mkdir(parents=True, exist_ok=True)
    notes: List[str] = []
    fit_id = seq_set_id(vd, fit_rows, "s4-fit")
    n_boot = cfg.n_boot

    # ---- 1. dependence model on DEV-fit (monotone prior optional) ----
    dep_fit = fit_dependence_half(ctx, cfg, vd, rc, fit_seqs, y, fit_id)
    dep_fit.save(ctx.dir / "dependence.json")
    dep_heur = DependenceModel()
    icfg1 = IntegratorConfig()
    models: Dict[str, Tuple[DependenceModel, IntegratorConfig]] = {"set_fitted": (dep_fit, icfg1), "set_heuristic": (dep_heur, icfg1)}
    if cfg.include_ablations:
        models["set_independent"] = (IndependentDependence(), icfg1)
        models["set_unconstrained_gls"] = (dep_fit, IntegratorConfig(clip_negative_weights=False))
        models["set_raw_unit_gain"] = (dep_fit, icfg1)
        models["set_calibrated_unit_gain"] = (dep_fit, IntegratorConfig(score_source="calibrated", allow_unvalidated_calibrated=True))

    # ---- 2. pooled score vectors for every (sequence, order, k) item, gains on DEV-fit, evaluation on DEV-eval ----
    def collect(seqs: Sequence[str]) -> Dict[str, Any]:
        items = make_items(vd, seqs, cfg.max_prefix)
        Z: Dict[str, List[np.ndarray]] = {}
        n_eff: Dict[str, List[float]] = {m: [] for m in models}
        n_unique: List[float] = []
        for s, mode, k, rows in items:
            recs = [rc.rec(i) for i in rows]
            z, ne, nu = pooled_vectors(recs, rc.feat_by_eid, C, models)
            for m, v in z.items():
                Z.setdefault(m, []).append(v)
            for m in models:
                n_eff[m].append(ne[m])
            n_unique.append(nu)
        return {"items": items, "Z": {m: np.stack(v) for m, v in Z.items()}, "n_eff": {m: np.array(v) for m, v in n_eff.items()}, "n_unique": np.array(n_unique),
                "seq": np.array([it[0] for it in items]), "mode": np.array([it[1] for it in items]), "k": np.array([it[2] for it in items]),
                "y": np.array([int(y[it[3][0]]) for it in items])}

    F, E = collect(fit_seqs), collect(eval_seqs)
    methods = [m for m in ALL_METHODS if m in F["Z"]]
    gain_info = {m: ({"gain": 1.0, "capped": False, "flat": False, "unit": True} if m in UNIT_GAIN
                     else fit_gain_info(F["Z"][m][F["k"] >= 2], F["y"][F["k"] >= 2])) for m in methods}
    gains = {m: float(gain_info[m]["gain"]) for m in methods}
    P = {m: softmax(gains[m] * E["Z"][m]) for m in methods}
    P_fit = {m: softmax(gains[m] * F["Z"][m]) for m in methods}
    nll = {m: nll_per_item(P[m], E["y"]) for m in methods}
    nll_fit = {m: nll_per_item(P_fit[m], F["y"]) for m in methods}
    corr = {m: (P[m].argmax(1) == E["y"]).astype(float) for m in methods}
    multi_e, multi_f = E["k"] >= 2, F["k"] >= 2
    conv = [b for b in BASELINES]
    best_conv = min(conv, key=lambda b: float(nll_fit[b][multi_f].mean()))          # chosen on DEV-fit, NEVER on DEV-eval
    nb = int(max(3, min(15, int(multi_e.sum()) // 10)))

    def table(mask: np.ndarray) -> Dict[str, Any]:
        out = {}
        for m in methods:
            out[m] = {"nll": _ci(cluster_bootstrap_ci(nll[m][mask], E["seq"][mask], n_boot=n_boot, seed=ctx.seed)),
                      "accuracy": _ci(cluster_bootstrap_ci(corr[m][mask], E["seq"][mask], n_boot=n_boot, seed=ctx.seed)),
                      "ece": _ci(ece_with_ci(P[m][mask].max(1), corr[m][mask], E["seq"][mask], nb, n_boot, ctx.seed)),
                      "mean_confidence_minus_accuracy": float(P[m][mask].max(1).mean() - corr[m][mask].mean())}
        return out

    tables = {"pooled_k_ge_2": table(multi_e), "consecutive_k_ge_2": table(multi_e & (E["mode"] == "consecutive")),
              "spread_k_ge_2": table(multi_e & (E["mode"] == "spread"))}
    by_k: Dict[str, Any] = {}
    for mode in ("consecutive", "spread"):
        for k in sorted(set(E["k"].tolist())):
            m_ = (E["mode"] == mode) & (E["k"] == k)
            if not m_.any():
                continue
            by_k[f"{mode}/k={k}"] = {"n_items": int(m_.sum()),
                                     "nll": {m: float(nll[m][m_].mean()) for m in methods},
                                     "n_eff_set_fitted": float(E["n_eff"]["set_fitted"][m_].mean()), "n_eff_set_heuristic": float(E["n_eff"]["set_heuristic"][m_].mean()),
                                     "n_unique": float(E["n_unique"][m_].mean())}
    prim = paired_cluster_bootstrap_diff(nll["set_fitted"][multi_e], nll[best_conv][multi_e], E["seq"][multi_e], n_boot=n_boot, seed=ctx.seed)
    paired = {m: _ci(paired_cluster_bootstrap_diff(nll["set_fitted"][multi_e], nll[m][multi_e], E["seq"][multi_e], n_boot=n_boot, seed=ctx.seed))
              for m in methods if m != "set_fitted"}
    paired_by_mode = {mode: _ci(paired_cluster_bootstrap_diff(nll["set_fitted"][multi_e & (E["mode"] == mode)], nll[best_conv][multi_e & (E["mode"] == mode)],
                                                              E["seq"][multi_e & (E["mode"] == mode)], n_boot=n_boot, seed=ctx.seed))
                      for mode in ("consecutive", "spread")}
    n_eff_ok = all(bool(np.all(E["n_eff"][m] <= E["n_unique"] + 1e-6) and np.all(E["n_eff"][m] > 0)) for m in models if m != "set_unconstrained_gls")
    ablation_notes: Dict[str, Any] = {}
    if "set_unconstrained_gls" in models:
        ablation_notes["unconstrained_gls_n_eff_exceeds_n_unique_fraction"] = float(np.mean(E["n_eff"]["set_unconstrained_gls"] > E["n_unique"] + 1e-6))
        ablation_notes["unconstrained_gls_max_n_eff_over_n_unique"] = float(np.max(E["n_eff"]["set_unconstrained_gls"] / np.maximum(E["n_unique"], 1.0)))
        ablation_notes["meaning"] = "the unconstrained BLUE can count MORE independent observations than were observed; the rule uses long-only weights (set-gls/2)"
    integration = {"methods": methods, "gains_fitted_on_dev_fit": gains, "gain_fit_diagnostics": gain_info,
                   "gain_fit_flags": {m: [k for k in ("capped", "flat") if gain_info[m].get(k)] for m in methods if any(gain_info[m].get(k) for k in ("capped", "flat"))}, "best_conventional_baseline_chosen_on_dev_fit": best_conv,
                   "tables": tables, "by_prefix": by_k, "paired_set_fitted_minus_method_nll": paired, "paired_by_mode_vs_best_conventional": paired_by_mode,
                   "ablations": ablation_notes, "unit_gain_arms": list(UNIT_GAIN) if cfg.include_ablations else [],
                   "n_items_eval": int(len(E["k"])), "n_items_eval_k_ge_2": int(multi_e.sum()), "n_eval_sequences": len(eval_seqs), "n_fit_sequences": len(fit_seqs),
                   "primary_metric_definition": "mean over DEV-eval (sequence, order, k>=2) items of NLL(set_fitted) - NLL(best conventional baseline chosen on DEV-fit); "
                                                "every rule has its own DEV-fit scalar gain; cluster = sequence; negative = set-mode better",
                   "dependence": {"status": dep_fit.status, "coef_names": ["bias", *COV_NAMES_LOCAL], "coef": [round(float(c), 4) for c in dep_fit.coef], "fit_info": dep_fit.fit_info}}

    # ---- 3. decision thresholds on DEV-fit (permissive pass -> unblocked snapshots -> fixed-sequence risk control) ----
    icfg_final = IntegratorConfig(beta=gains["set_fitted"], beta_status="FITTED")
    base = DecisionConfig(n_eff_min=cfg.n_eff_min)
    permissive = dataclasses.replace(base, tau_accept=0.0, tau_revise=0.0, margin_min=0.0, threshold_provenance="permissive-derivation-pass")
    fit_engines = []
    for s in fit_seqs:
        rows = stream_rows(vd, s, cfg.stream_order, cfg.max_prefix)
        fit_engines.append((s, int(y[rows[0]]), run_stream(vd, rc, rows, vd.classes, dep_fit, icfg_final, permissive, ledger_id=f"fit-{s}")))
    arr = snapshot_arrays(fit_engines)
    if len(arr["p"]) >= 10:
        der = derive_decision_thresholds(arr["p"], arr["lm"], arr["ok"], target_risk=cfg.target_risk, delta=cfg.delta, data_id=fit_id,
                                         clusters=arr["clusters"], base=base)
        dcfg, der_info = der.decision_cfg, {"method": der.method, "n_snapshots": der.n, "coverage_at_threshold": der.coverage_at_threshold,
                                           "risk_upper_bound": der.risk_upper_bound, "notes": list(der.notes) + [f"n_eff_min={cfg.n_eff_min} set by config, not derived"]}
    else:
        dcfg, der_info = base, {"method": "NOT DERIVED", "n_snapshots": int(len(arr["p"])),
                                "notes": [f"too few unblocked DEV-fit snapshots to derive thresholds (n_eff_min={cfg.n_eff_min} and contradiction handling gate every "
                                          "snapshot before a threshold applies); documented defaults kept"]}
        notes.append(f"decision thresholds NOT derived (only {len(arr['p'])} unblocked DEV-fit snapshots at n_eff_min={cfg.n_eff_min}): documented defaults in force")
    ctx.write_json("decision_config.json", {"decision_config": dcfg.to_dict(), "derivation": der_info, "integrator_gain": gains["set_fitted"],
                                            "stream_order": cfg.stream_order, "target_risk": cfg.target_risk, "delta": cfg.delta})

    # ---- 4. the decision protocol on DEV-eval ----
    ev_engines: List[Tuple[str, int, BeliefEngine]] = []
    demos: List[Tuple[str, Path]] = []
    history_ok = True
    for k_, s in enumerate(eval_seqs):
        rows = stream_rows(vd, s, cfg.stream_order, cfg.max_prefix)
        path = demo_dir / f"{s}.ledger.jsonl" if k_ < cfg.demo_sequences else None
        eng = run_stream(vd, rc, rows, vd.classes, dep_fit, icfg_final, dcfg, ledger_path=path, ledger_id=f"demo-{s}" if path else f"eval-{s}")
        if path is not None:
            demos.append((s, path))
        history_ok &= eng.verify_history()
        ev_engines.append((s, int(y[rows[0]]), eng))
    final = [(s, lbl, eng.history[-1]) for s, lbl, eng in ev_engines]
    acc = np.array([float(f.decision in ACCEPTING) for _, _, f in final])
    err = np.array([float(f.top_class != lbl) for _, lbl, f in final])
    seq_cl = np.array([s for s, _, _ in final])
    risk_final = cluster_bootstrap_stat(_ratio, [err, acc], seq_cl, n_boot, ctx.seed)
    cov_final = cluster_bootstrap_ci(acc, seq_cl, n_boot=n_boot, seed=ctx.seed)
    acc_all = cluster_bootstrap_ci(np.array([float(f.top_class == lbl) for _, lbl, f in final]), seq_cl, n_boot=n_boot, seed=ctx.seed)
    snaps = snapshot_arrays(ev_engines)
    any_risk = None
    if len(snaps["p"]):
        any_risk = _ci(cluster_bootstrap_stat(lambda ok: float(1.0 - ok.mean()), [snaps["ok"]], snaps["clusters"], n_boot, ctx.seed))
    decisions_summary = {"final_decision_counts": {d.value: int(sum(f.decision == d for _, _, f in final)) for d in Decision},
                         "accepted_final": {"risk": _ci(risk_final), "coverage": _ci(cov_final)}, "top1_accuracy_all_sequences": _ci(acc_all),
                         "anytime_risk_over_accepted_snapshots": any_risk, "n_accepted_snapshots": int(len(snaps["p"])),
                         "stream_order": cfg.stream_order, "views_per_stream": cfg.max_prefix,
                         "note": "accepted = final decision in {ACCEPT, RETAIN, REVISE}; every sequence is one cluster",
                         "decision_config_provenance": dcfg.threshold_provenance, "derived_fields": list(dcfg.derived_fields)}

    # ---- 5. contradiction detection by injection (foreign-class observations appended to a stream) vs clean streams ----
    rng = np.random.default_rng(derive_seed("s4-inject", ctx.seed))
    cs_clean, cs_inj, ent_clean, ent_inj, kind_clean, kind_inj, inj_seq = [], [], [], [], [], [], []
    for s in eval_seqs:
        rows = stream_rows(vd, s, cfg.stream_order, cfg.max_prefix)
        n_inj = max(1, int(np.ceil(cfg.inject_frac * len(rows))))
        if len(rows) - n_inj < 1:
            continue
        label = int(y[rows[0]])
        foreign_pool = [t for t in eval_seqs if int(y[vd.seq_index[t][0]]) != label]
        if len(foreign_pool) == 0:
            continue
        pick = [foreign_pool[j] for j in rng.choice(len(foreign_pool), n_inj, replace=len(foreign_pool) < n_inj)]
        foreign_rows = [int(rng.choice(vd.seq_index[t])) for t in pick]
        # clean stream = the untouched own-sequence views; injected stream = the same views with the LAST n_inj replaced by foreign-class ones
        inj_rows = rows[: len(rows) - n_inj] + foreign_rows
        outs = []
        for rr in (rows, inj_rows):
            eng_ = BeliefEngine(EvidenceLedger(None, ledger_id="inject"), vd.classes, dep_fit, icfg_final, ContradictionConfig(), dcfg,
                                feature_provider=lambda r: rc.feat_by_image.get(r.meta.image_sha256))
            for i in rr:
                eng_.ingest(rc.rec(i))
            integ_, rep_ = eng_.compute()
            tot = rep_.support_weight + rep_.contra_weight
            outs.append((rep_.contra_weight / tot if tot > 0 else 0.0, float(entropy(integ_.belief[None])[0] / np.log(C)), rep_.kind))
        (a, b) = outs
        cs_clean.append(a[0]); cs_inj.append(b[0]); ent_clean.append(a[1]); ent_inj.append(b[1]); kind_clean.append(a[2]); kind_inj.append(b[2]); inj_seq.append(s)
    contra: Dict[str, Any] = {"n_pairs": len(inj_seq), "inject_frac": cfg.inject_frac}
    if len(inj_seq) >= 2:
        sc = np.array(cs_clean + cs_inj)
        lab = np.r_[np.zeros(len(cs_clean)), np.ones(len(cs_inj))]
        cl2 = np.array(inj_seq + inj_seq)
        contra_auc = cluster_bootstrap_stat(lambda s_, l_: auroc(s_, l_), [sc, lab], cl2, n_boot, ctx.seed)
        ent_auc = cluster_bootstrap_stat(lambda s_, l_: auroc(s_, l_), [np.array(ent_clean + ent_inj), lab], cl2, n_boot, ctx.seed)
        contra.update({"auroc_contradiction_weight_share": _ci(contra_auc), "auroc_entropy_baseline": _ci(ent_auc),
                       "flag_rate_injected": float(np.mean([k == "CONTRADICTION" for k in kind_inj])),
                       "flag_rate_clean": float(np.mean([k == "CONTRADICTION" for k in kind_clean])),
                       "kinds_injected": {k: kind_inj.count(k) for k in set(kind_inj)}, "kinds_clean": {k: kind_clean.count(k) for k in set(kind_clean)},
                       "protocol": "foreign-class observations (real DEV-eval frames of other-class sequences) replace the last views of a stream; clean = the untouched stream"})
    else:
        contra_auc = None
        notes.append("contradiction-injection test skipped: fewer than 2 evaluable sequences")

    # ---- 6. property / ledger / history checks (behavioural, on this run's own records) ----
    props = property_checks(ctx, cfg, vd, rc, vd.classes, dep_fit, icfg_final, eval_seqs, work)
    led = ledger_checks(work, demos)
    cases = machinery_cases(rc, vd, vd.classes, dep_fit, icfg_final, dcfg, fac)
    # history reconstruction from a ledger FILE by a fresh engine, and order independence of the final belief
    recon_ok = bool(demos)
    for s, path in demos:
        led_ = EvidenceLedger.load(path, ledger_id=f"demo-{s}")
        eng_ = BeliefEngine(led_, vd.classes, dep_fit, icfg_final, ContradictionConfig(), dcfg, feature_provider=lambda r: rc.feat_by_image.get(r.meta.image_sha256))
        orig = next(e for sq, _, e in ev_engines if sq == s)
        for snap in orig.history:
            recon_ok &= eng_.reconstruct(snap.ledger_count).belief_hash == snap.belief_hash
    seq_ok = True
    for s in eval_seqs[: cfg.n_property_checks]:
        rows = stream_rows(vd, s, "spread", cfg.max_prefix)
        if len(rows) < 2:
            continue
        e1 = run_stream(vd, rc, rows, vd.classes, dep_fit, icfg_final, dcfg, ledger_id="ord-fwd")
        e2 = run_stream(vd, rc, rows, vd.classes, dep_fit, icfg_final, dcfg, ledger_id="ord-rev", reverse=True)
        seq_ok &= e1.history[-1].belief_hash == e2.history[-1].belief_hash and e1.verify_history() and e2.verify_history()
    rep1 = run_stream(vd, rc, stream_rows(vd, eval_seqs[0], cfg.stream_order, cfg.max_prefix), vd.classes, dep_fit, icfg_final, dcfg, ledger_id="rep-a")
    rep2 = run_stream(vd, rc, stream_rows(vd, eval_seqs[0], cfg.stream_order, cfg.max_prefix), vd.classes, dep_fit, icfg_final, dcfg, ledger_id="rep-b")
    decisions_repro = [s.decision for s in rep1.history] == [s.decision for s in rep2.history] and [s.belief_hash for s in rep1.history] == [s.belief_hash for s in rep2.history]
    hist = {s: [{"i": h.index, "n_evidence": h.n_evidence, "top": h.top_class, "p_top": round(h.p_top, 6), "n_eff": round(h.n_eff, 4), "decision": h.decision.value,
                 "reasons": h.decision_reasons, "revision": h.revision.get("kind"), "explanation": h.revision.get("explanation"), "contradiction": h.contradiction["kind"]}
                for h in e.history] for s, _, e in ev_engines if s in {d for d, _ in demos}}
    ctx.write_json("demo/histories.json", hist)
    ctx.write_json("property_checks.json", {"properties": props, "ledger": led, "machinery_cases": cases, "history_reconstruction_from_ledger_file": recon_ok,
                                            "order_independent_final_belief": seq_ok})
    invariants = {"permutation_invariant": props["permutation_invariant"], "exact_duplicate_invariant": props["exact_duplicate_invariant"],
                  "no_confidence_inflation_under_duplicates": props["no_confidence_inflation_under_duplicates"], "numerically_stable": props["numerically_stable"],
                  "reproducible": bool(props["reproducible_within_run"] and decisions_repro), "effective_evidence_accounted": bool(n_eff_ok),
                  "ledger_verified": bool(led["all_verify"] and led.get("tamper_detected", False) and led.get("truncation_detected_with_anchor", False)),
                  "sequential_history_not_mixed_with_set_aggregation": bool(seq_ok),
                  "history_reconstructs_from_ledger": bool(history_ok and recon_ok),
                  "contradiction_distinct_from_uncertainty": cases["contradiction_distinct_from_uncertainty"], "abstains_when_unresolved": cases["abstains_when_unresolved"],
                  "decisions_reproducible": bool(decisions_repro)}
    ctx.write_json("integration_dev.json", {"integration": integration, "decisions": decisions_summary, "contradiction": contra, "decision_derivation": der_info})
    gates = {"G4": {"paired_nll_vs_best_conventional_baseline": _ci(prim)},
             "G5": {"selective_risk_at_target_coverage": _ci(risk_final)}}
    if contra_auc is not None:
        gates["G5"]["contradiction_detection_auroc"] = _ci(contra_auc)
    best_ci = tables["pooled_k_ge_2"][best_conv]["nll"]
    claims = [f"scope={ctx.scope}: set-mode vs {best_conv} (best conventional rule on DEV-fit): paired NLL difference {prim.estimate:+.4f} "
              f"[{prim.lo:+.4f}, {prim.hi:+.4f}] over {prim.n_clusters} DEV-eval sequences (negative = set-mode better); a measurement, not a gate decision",
              "all beliefs here are UNVALIDATED: unfitted-or-dev-fitted gain, dependence fitted on DEV-fit only, no calibration certificate in force"]
    metrics = {"integration": {k: v for k, v in integration.items() if k not in ("tables", "by_prefix")}, "pooled_table": tables["pooled_k_ge_2"], "primary_vs_best_conventional": _ci(prim),
               "best_conventional_nll_pooled": best_ci, "decisions": decisions_summary, "contradiction": contra, "properties": props, "ledger": led, "machinery_cases": cases,
               "gates": gates}
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, invariants)


COV_NAMES_LOCAL = ("cos_feat", "view_sim", "temporal_prox", "same_sequence", "same_object", "box_overlap")

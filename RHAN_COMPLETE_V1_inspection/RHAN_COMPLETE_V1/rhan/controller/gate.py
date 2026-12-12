"""W6 acceptance gate: a model-driven controller is adopted only if it is NON-INFERIOR to the deterministic controller.

The margins are preregistered arguments (no defaults): they must be fixed before the comparison, from the minimum difference that would
matter in use.  PASS requires the one-sided 95% conservative bound of (challenger - reference) NLL to be below ``margin_nll`` AND the lower
bound of the accuracy difference to be above ``-margin_acc``, on episodes run under equal conditions.  The validator's safety checks are
necessary but never sufficient for adoption.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ..active_perception.evaluate import assert_equal_conditions
from ..active_perception.types import EpisodeResult
from ..evaluation.stats import paired_cluster_bootstrap_diff


Z_ONE_SIDED_95 = 1.6449          # the gate's one-sided 95% bound
Z_POWER_80 = 0.8416


def noninferiority_gate(challenger: Sequence[EpisodeResult], reference: Sequence[EpisodeResult], *, margin_nll: float, margin_acc: float,
                        n_boot: int = 1000, seed: int = 0, margin_spend: Optional[float] = None) -> Dict:
    """``margin_spend`` (cost units, optional): a third criterion, the upper bound of (challenger - reference) paired SPEND must be below it.  Without it the gate
    compares at equal budget only, and a controller that never stops early looks as good as one that does (D-040)."""
    assert_equal_conditions({"challenger": list(challenger), "reference": list(reference)})
    keys = np.array([r.episode_key for r in challenger])
    d_nll = paired_cluster_bootstrap_diff(np.array([r.nll for r in challenger]), np.array([r.nll for r in reference]), keys, n_boot=n_boot, seed=seed, level=0.90)
    d_acc = paired_cluster_bootstrap_diff(np.array([float(r.correct) for r in challenger]), np.array([float(r.correct) for r in reference]), keys,
                                          n_boot=n_boot, seed=seed, level=0.90)
    nll_ok, acc_ok = d_nll.hi < margin_nll, d_acc.lo > -margin_acc          # 90% two-sided == 95% one-sided
    criteria = [{"name": "nll", "estimate": d_nll.estimate, "bound": d_nll.hi, "bound_kind": "upper", "limit": margin_nll, "met": bool(nll_ok)},
                {"name": "accuracy", "estimate": d_acc.estimate, "bound": d_acc.lo, "bound_kind": "lower", "limit": -margin_acc, "met": bool(acc_ok)}]
    out = {"nll_diff": d_nll.to_dict(), "acc_diff": d_acc.to_dict(), "margin_nll": margin_nll, "margin_acc": margin_acc, "n_episodes": len(keys),
           "rule": "one-sided 95% non-inferiority, paired, episode-clustered"}
    ok = bool(nll_ok and acc_ok)
    if margin_spend is not None:
        d_sp = paired_cluster_bootstrap_diff(np.array([float(r.spent) for r in challenger]), np.array([float(r.spent) for r in reference]), keys, n_boot=n_boot,
                                             seed=seed, level=0.90)
        sp_ok = d_sp.hi < margin_spend
        criteria.append({"name": "spend", "estimate": d_sp.estimate, "bound": d_sp.hi, "bound_kind": "upper", "limit": margin_spend, "met": bool(sp_ok)})
        out.update({"spend_diff": d_sp.to_dict(), "margin_spend": margin_spend})
        ok = bool(ok and sp_ok)
    out.update({"passed": ok, "criteria": criteria})
    return out


def gate_power(challenger: Sequence[EpisodeResult], reference: Sequence[EpisodeResult], *, margin_nll: float, margin_acc: float, margin_spend: Optional[float] = None,
               gap_fraction: float = 0.0, n_sim: int = 4000, seed: int = 0, target_power: float = 0.8) -> Dict:
    """How likely is the gate to PASS a controller whose true deficit is ``gap_fraction`` x each margin (0 = truly equal), at this number of episodes?

    The per-episode paired differences of this comparison give the variance only (they are centred, then shifted to the assumed true gap), so the answer does
    not depend on how the challenger happened to do.  ``required_episodes`` is the normal-approximation size for ``target_power`` per criterion; the joint
    simulated power is the share of resampled experiments in which ALL criteria are met.  A verdict of NOT_SHOWN is only informative when this power is high:
    at low power even a truly equal controller fails (the v1 G8 result: ~100 episodes, accuracy bound ~4 points below the estimate, margin 3 points)."""
    keys = [r.episode_key for r in challenger]
    n = len(keys)
    spec = [("nll", np.array([r.nll for r in challenger], float) - np.array([r.nll for r in reference], float), margin_nll, +1.0),
            ("accuracy", np.array([float(r.correct) for r in challenger], float) - np.array([float(r.correct) for r in reference], float), margin_acc, -1.0)]
    if margin_spend is not None:
        spec.append(("spend", np.array([float(r.spent) for r in challenger], float) - np.array([float(r.spent) for r in reference], float), margin_spend, +1.0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_sim, n))
    ok = np.ones(n_sim, bool)
    per: Dict[str, Dict] = {}
    for name, d, margin, sign in spec:
        sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
        gap = sign * gap_fraction * margin                      # nll/spend: positive = worse; accuracy: negative = worse
        samp = d[idx] - d.mean() + gap                          # centred, shifted to the assumed true difference
        m = samp.mean(axis=1)
        se = samp.std(axis=1, ddof=1) / np.sqrt(n)
        met = (m + Z_ONE_SIDED_95 * se < margin) if sign > 0 else (m - Z_ONE_SIDED_95 * se > -margin)
        ok &= met
        room = margin - abs(gap)
        req = float(np.ceil(((Z_ONE_SIDED_95 + Z_POWER_80) * sd / room) ** 2)) if room > 0 and sd == sd else float("inf")
        per[name] = {"sd_of_paired_difference": sd, "margin": margin, "assumed_true_gap": gap, "power": float(met.mean()), "required_episodes_for_80pct": req}
    power = float(ok.mean())
    req_all = max(v["required_episodes_for_80pct"] for v in per.values())
    return {"n_episodes": n, "gap_fraction": gap_fraction, "joint_power": power, "target_power": target_power, "adequate": bool(power >= target_power),
            "required_episodes": req_all, "per_criterion": per, "n_sim": n_sim,
            "reading": "probability that the gate passes a controller whose true gap is gap_fraction x margin; variance from this run's paired episode differences"}

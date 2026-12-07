"""W6 acceptance gate: a model-driven controller is adopted only if it is NON-INFERIOR to the deterministic controller.

The margins are preregistered arguments (no defaults): they must be fixed before the comparison, from the minimum difference that would
matter in use.  PASS requires the one-sided 95% conservative bound of (challenger - reference) NLL to be below ``margin_nll`` AND the lower
bound of the accuracy difference to be above ``-margin_acc``, on episodes run under equal conditions.  The validator's safety checks are
necessary but never sufficient for adoption.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ..active_perception.evaluate import assert_equal_conditions
from ..active_perception.types import EpisodeResult
from ..evaluation.stats import paired_cluster_bootstrap_diff


def noninferiority_gate(challenger: Sequence[EpisodeResult], reference: Sequence[EpisodeResult], *, margin_nll: float, margin_acc: float,
                        n_boot: int = 1000, seed: int = 0) -> Dict:
    assert_equal_conditions({"challenger": list(challenger), "reference": list(reference)})
    keys = np.array([r.episode_key for r in challenger])
    d_nll = paired_cluster_bootstrap_diff(np.array([r.nll for r in challenger]), np.array([r.nll for r in reference]), keys, n_boot=n_boot, seed=seed, level=0.90)
    d_acc = paired_cluster_bootstrap_diff(np.array([float(r.correct) for r in challenger]), np.array([float(r.correct) for r in reference]), keys,
                                          n_boot=n_boot, seed=seed, level=0.90)
    nll_ok, acc_ok = d_nll.hi < margin_nll, d_acc.lo > -margin_acc          # 90% two-sided == 95% one-sided
    return {"passed": bool(nll_ok and acc_ok), "nll_diff": d_nll.to_dict(), "acc_diff": d_acc.to_dict(), "margin_nll": margin_nll,
            "margin_acc": margin_acc, "n_episodes": len(keys), "rule": "one-sided 95% non-inferiority, paired, episode-clustered"}

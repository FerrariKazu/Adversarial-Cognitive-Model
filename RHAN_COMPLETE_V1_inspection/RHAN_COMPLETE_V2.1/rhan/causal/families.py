"""Hypothesis families for the CEE testbed.  Each member is a fully specified SCM; the 'equivalent' families have IDENTICAL observational
distributions by construction (asserted in the tests), so observation alone can never separate them."""
from __future__ import annotations

import math
from typing import List

from .scm import SCM, noisy_copy, root, table


def two_variable_family(delta: float = 0.15) -> List[SCM]:
    """X->Y, Y->X, X<-U->Y(latent U): same P(X,Y) (agreement probability 1-delta, uniform marginals)."""
    eps = (1.0 - math.sqrt(1.0 - 2.0 * delta)) / 2.0           # solves 2*eps*(1-eps) = delta
    return [SCM("X->Y", [root("X"), noisy_copy("Y", "X", delta)], "X causes Y"),
            SCM("Y->X", [root("Y"), noisy_copy("X", "Y", delta)], "Y causes X"),
            SCM("X<-U->Y", [root("U", latent=True), noisy_copy("X", "U", eps), noisy_copy("Y", "U", eps)], "latent common cause U")]


def three_variable_family(eps: float = 0.15, with_collider: bool = False) -> List[SCM]:
    """Chain X->Y->Z, reverse chain Z->Y->X, fork X<-Y->Z: one Markov equivalence class (same observational joint).
    do(Y) separates all three; do(X) / do(Z) separate only one each.  Optional collider X->Y<-Z IS observationally distinguishable."""
    hs = [SCM("X->Y->Z", [root("X"), noisy_copy("Y", "X", eps), noisy_copy("Z", "Y", eps)], "chain"),
          SCM("Z->Y->X", [root("Z"), noisy_copy("Y", "Z", eps), noisy_copy("X", "Y", eps)], "reverse chain"),
          SCM("X<-Y->Z", [root("Y"), noisy_copy("X", "Y", eps), noisy_copy("Z", "Y", eps)], "fork (Y common cause)")]
    if with_collider:
        hs.append(SCM("X->Y<-Z", [root("X"), root("Z"), table("Y", ["X", "Z"], lambda x, z: 1 - eps if x != z else eps)], "collider"))
    return hs

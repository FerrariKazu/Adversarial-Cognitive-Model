"""Shared simulated-world fixtures for tests that need W5 environments (W6 controller, integration, system tests)."""
from types import SimpleNamespace

import numpy as np

from rhan.active_perception import Budget, ClassConditionalObsModel, ControlledCameraEnvironment
from rhan.core.provenance import SplitRole
from rhan.core.types import ClassSpace
from rhan.perception import fit_linear_probe
from rhan.simulator import ControlledViewWorld, collect_action_dataset

C = 6
CS = ClassSpace(tuple(f"c{i}" for i in range(C)))
ACTIONS = [(da, de) for da in (-1.0, -0.6, 0.6, 1.0) for de in (-0.2, 0.0, 0.2)] + [(0.0, 0.0)]
STAY = len(ACTIONS) - 1


def world(**kw):
    return ControlledViewWorld(world_seed=1, n_classes=C, noise_sigma=1.0, vis_floor=0.05, vis_gain=0.95, **kw)


def make_ctx(n_episodes: int = 140, length: int = 10, n_train: int = 100):
    dat = collect_action_dataset(world(), n_episodes, length, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    tr = np.where(eps < n_train)[0]
    probe = fit_linear_probe(dat["features"][tr], dat["labels"][tr], C, l2=1e-1)
    score_fn = lambda x: probe.logits(x)
    obs = ClassConditionalObsModel(4).fit(score_fn(dat["features"][tr]), dat["labels"][tr], dat["visibility"][tr], SplitRole.TRAIN, "tr")
    return SimpleNamespace(dat=dat, eps=eps, score_fn=score_fn, obs=obs, tr=tr, probe=probe)


def ctrl_env(ctx, budget: float = 4.0, **kw):
    return ControlledCameraEnvironment(world(), ACTIONS, ctx.score_fn, CS.space_id, C, Budget(budget, **kw))

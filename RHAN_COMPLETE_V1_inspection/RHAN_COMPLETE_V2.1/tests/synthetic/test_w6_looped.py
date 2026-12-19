"""WP06 tests: looped predictor (weight tying, per-sample exits, persistence), play-data sampler leakage,
latent planner budget/compare, S12 extension stage on a synthetic S0 fixture, default identity hash.

No real weights or real data are exercised here; every fixture is synthetic tensors.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rhan.active_perception import (Action, Budget, ClassConditionalObsModel, ControlledCameraEnvironment,
                                    GainEstimator, GreedyIGPolicy, PolicyView, CandidateInfo, compare_policies,
                                    assert_equal_conditions)
from rhan.core.config import BaseConfig
from rhan.core.errors import ConfigError, LeakageError
from rhan.core.log import JsonlLogger
from rhan.core.provenance import SplitRole
from rhan.core.types import CameraView, ClassSpace
from rhan.datasets import ViewData
from rhan.datasets.splits import partition_hash
from rhan.evidence import DependenceModel, IntegratorConfig
from rhan.orchestration.cfg_looped_wm import LoopedWMConfig
from rhan.orchestration.common import half_of
from rhan.orchestration.configs import DataConfig, RunConfig
from rhan.orchestration.context import RunLayout, StageContext
from rhan.orchestration.stage_looped_wm import run_s12
from rhan.world_model import (FixedDepthExit, LatentPlanningPolicy, LoopedPredictor, LoopedPredictorConfig,
                              ModelSet, PlayDataSampler, UncertaintyExit, make_play_windows, make_windows,
                              train_world_model, looped_world_loss)
from rhan.world_model.data import Windows
from rhan.training import TrainConfig


def _windows(n: int = 6, H: int = 3, D: int = 8, seed: int = 0) -> Windows:
    rng = np.random.default_rng(seed)
    hx = rng.normal(size=(n, H, D)).astype(np.float32)
    hpose = rng.normal(size=(n, H, 7)).astype(np.float32)
    hvis = rng.random((n, H)).astype(np.float32)
    hdt = rng.random((n, H)).astype(np.float32) + 0.1
    hmask = np.ones((n, H), bool)
    qpose = rng.normal(size=(n, 7)).astype(np.float32)
    qdt = np.full(n, 0.5, np.float32)
    last_x = hx[:, -1].copy()
    last_pose = hpose[:, -1].copy()
    tx = rng.normal(size=(n, D)).astype(np.float32)
    tvis = rng.random(n).astype(np.float32)
    return Windows(hx, hpose, hvis, hdt, hmask, qpose, qdt, last_x, last_pose, tx, tvis,
                   np.array([f"s{i % 2}" for i in range(n)]), np.zeros((n, H), np.int64),
                   np.arange(n, dtype=np.int64), None)


def _fit_norm(model: LoopedPredictor, w: Windows) -> LoopedPredictor:
    with torch.no_grad():
        model.norm.fit(torch.from_numpy(w.last_x), torch.from_numpy(w.tx))
    return model


def _randomize_heads(model: LoopedPredictor, seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for lin in (model.mu, model.lv, model.vis, model.z):
            lin.weight.normal_(0.0, 0.6, generator=g)
            lin.bias.normal_(0.0, 0.6, generator=g)


def test_forward_contract_keys_shapes_and_no_duplicate_z():
    w = _windows()
    cfg = LoopedPredictorConfig(feat_dim=8, d_model=16, d_latent=4, n_loops=3, kind="transformer")
    m = _fit_norm(LoopedPredictor(cfg), w)
    b = {k: torch.from_numpy(np.asarray(v)) for k, v in w.batch_dict().items() if k not in ("tx", "tvis")}
    out = m(b)
    for key in ("r_mu", "logvar", "vis_logit", "z", "exit_index", "exits"):
        assert key in out
    assert list(out.keys()).count("z") == 1
    assert out["r_mu"].shape == (6, 8) and out["logvar"].shape == (6, 8)
    assert out["vis_logit"].shape == (6,) and out["z"].shape == (6, 4)
    assert out["exit_index"].shape == (6,)
    assert isinstance(out["exits"], list) and len(out["exits"]) == 3
    mean, std, vis, z = m.predict_np(w)
    assert mean.shape == (6, 8) and std.shape == (6, 8) and vis.shape == (6,) and z.shape == (6, 4)
    assert np.isfinite(mean).all() and (std > 0).all()


def test_weight_tying_parameter_count_is_independent_of_loops():
    base = dict(feat_dim=8, d_model=16, d_latent=4, kind="transformer")
    p1 = sum(x.numel() for x in LoopedPredictor(LoopedPredictorConfig(n_loops=1, **base)).parameters())
    p5 = sum(x.numel() for x in LoopedPredictor(LoopedPredictorConfig(n_loops=5, **base)).parameters())
    assert p1 == p5


def test_every_exit_produces_finite_outputs_and_positive_std():
    w = _windows()
    cfg = LoopedPredictorConfig(feat_dim=8, d_model=16, d_latent=4, n_loops=4)
    m = _fit_norm(LoopedPredictor(cfg), w)
    _randomize_heads(m, 1)
    m.eval()
    b = {k: torch.from_numpy(np.asarray(v)) for k, v in w.batch_dict().items() if k not in ("tx", "tvis")}
    out = m(b)
    for e in out["exits"]:
        for key in ("r_mu", "logvar", "vis_logit", "z", "uncertainty"):
            assert torch.isfinite(e[key]).all(), key
        assert e["uncertainty"].shape == (6,)
        std = torch.exp(0.5 * e["logvar"]) * m.norm.r_sd
        assert (std > 0).all()


def test_exit_policy_determinism_and_behaviour():
    ex = [{"r_mu": torch.zeros(4, 2), "uncertainty": torch.tensor([0.5, 2.0, 0.5, 3.0])},
          {"r_mu": torch.ones(4, 2), "uncertainty": torch.tensor([1.0, 0.2, 1.0, 3.0])},
          {"r_mu": torch.full((4, 2), 2.0), "uncertainty": torch.tensor([2.0, 2.0, 2.0, 0.1])}]
    f = FixedDepthExit(2)
    assert f.select(ex).tolist() == [1, 1, 1, 1] and f.select(ex[:1]).tolist() == [0, 0, 0, 0]
    with pytest.raises(ConfigError):
        FixedDepthExit(0)
    u = UncertaintyExit(1.0)
    # sample 0 -> exit 0; 1 -> exit 1; 2 -> exit 0; 3 -> exit 2 (exit 0/1 are 3.0 > 1, exit 2 is 0.1)
    assert u.select(ex).tolist() == [0, 1, 0, 2]
    assert u.select(ex).tolist() == u.select(ex).tolist()
    with pytest.raises(ConfigError):
        UncertaintyExit(0.0)
    # config validation
    with pytest.raises(ConfigError):
        LoopedPredictorConfig(feat_dim=8, d_model=16, exit_policy="uncertainty")
    with pytest.raises(ConfigError):
        LoopedPredictorConfig(feat_dim=8, d_model=16, weight_scheme="bad")


def test_per_sample_uncertainty_exit_sample_output_identical_alone_and_in_batch():
    w = _windows(n=6, seed=3)
    cfg = LoopedPredictorConfig(feat_dim=8, d_model=16, d_latent=4, n_loops=3, exit_policy="uncertainty", exit_threshold=1.0)
    m = _fit_norm(LoopedPredictor(cfg), w)
    _randomize_heads(m, 5)
    m.eval()
    b = {k: torch.from_numpy(np.asarray(v)) for k, v in w.batch_dict().items() if k not in ("tx", "tvis")}
    out = m(b)
    un = torch.stack([e["uncertainty"] for e in out["exits"]], 0)
    # threshold chosen from the data so that the batch really selects more than one exit
    thr = float(torch.quantile(un.detach().reshape(-1), 0.5))
    m.exit_policy = UncertaintyExit(thr)
    out = m(b)
    assert len(set(out["exit_index"].tolist())) >= 2, f"fixture must select different exits: {un}"
    for i in range(6):
        one = {k: v[i:i + 1] for k, v in b.items()}
        o1 = m(one)
        assert int(o1["exit_index"][0]) == int(out["exit_index"][i])
        assert torch.allclose(o1["r_mu"][0], out["r_mu"][i], atol=1e-5)
        assert torch.allclose(o1["logvar"][0], out["logvar"][i], atol=1e-5)
        assert torch.allclose(o1["vis_logit"][0], out["vis_logit"][i], atol=1e-5)
        assert torch.allclose(o1["z"][0], out["z"][i], atol=1e-5)


def test_gradient_flows_to_every_exit_and_loss_metrics():
    w = _windows()
    cfg = LoopedPredictorConfig(feat_dim=8, d_model=16, d_latent=4, n_loops=3)
    m = _fit_norm(LoopedPredictor(cfg), w)
    _randomize_heads(m, 2)
    b = {k: torch.from_numpy(np.asarray(v)) for k, v in w.batch_dict().items()}
    m.train()
    total, met = looped_world_loss(m, b, vis_weight=0.5)
    assert torch.isfinite(total)
    assert {"nll_exit_0", "nll_exit_1", "nll_exit_2", "mse_exit_0", "vis_exit_2", "exit_index"} <= set(met)
    total.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.block.layer.parameters())
    # each exit can carry gradient on its own through the shared block and shared head
    target_r = (b["tx"] - b["last_x"]) / m.norm.r_sd
    for j in range(3):
        m.zero_grad(set_to_none=True)
        out = m(b)
        e = out["exits"][j]
        loss = 0.5 * (e["logvar"] + (target_r - e["r_mu"]) ** 2 * torch.exp(-e["logvar"])).mean()
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(e["vis_logit"], b["tvis"].clamp(0, 1))
        loss.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.block.layer.parameters()), j
        assert m.lv.weight.grad is not None and float(m.lv.weight.grad.abs().sum()) > 0


class _Tripwire:
    def __getitem__(self, item):
        raise AssertionError("labels were read")

    def __iter__(self):
        raise AssertionError("labels were read")

    def __array__(self, *a, **k):
        raise AssertionError("labels were read")


def _play_arrays():
    rng = np.random.default_rng(1)
    n, D = 24, 6
    seq = [f"s{i // 6}" for i in range(n)]
    frames = np.array([i % 6 for i in range(n)])
    feat = rng.normal(size=(n, D)).astype(np.float32)
    poses = rng.normal(size=(n, 7)).astype(np.float32)
    vis = rng.random(n).astype(np.float32)
    acts = rng.normal(size=(n, 2)).astype(np.float32)
    return feat, poses, vis, seq, frames, acts


def test_play_sampler_never_reads_labels_and_has_no_labels_parameter():
    feat, poses, vis, seq, frames, acts = _play_arrays()
    labels = _Tripwire()
    assert "labels" not in inspect.signature(PlayDataSampler.sample).parameters
    assert "labels" not in inspect.signature(make_play_windows).parameters
    rows = np.arange(12)
    sampler = PlayDataSampler(history=2, max_ahead=2, seed=0)
    w = sampler.sample(feat, poses, vis, seq, frames, rows, actions=acts, allowed_rows=np.arange(12))
    assert len(w) > 0 and w.act is not None
    assert set(w.seq.tolist()) <= {"s0", "s1"}
    # tripwire exists but is never passed or accessed: the call above completed
    assert labels is not None


def test_play_sampler_verifies_train_part_and_role():
    feat, poses, vis, seq, frames, acts = _play_arrays()
    rows = np.arange(12)
    with pytest.raises(LeakageError):
        PlayDataSampler().sample(feat, poses, vis, seq, frames, rows, role=SplitRole.DEV, allowed_rows=rows)
    with pytest.raises(LeakageError):
        PlayDataSampler().sample(feat, poses, vis, seq, frames, np.arange(18), allowed_rows=rows)
    with pytest.raises(LeakageError):
        PlayDataSampler().sample(feat, poses, vis, seq, frames, rows)          # no verification supplied
    parts = {SplitRole.TRAIN: ["s0", "s1"], SplitRole.DEV: ["s2", "s3"], SplitRole.CALIB: [], SplitRole.TEST: []}
    w = PlayDataSampler().sample(feat, poses, vis, seq, frames, rows, actions=acts, parts=parts)
    assert set(w.seq.tolist()) <= {"s0", "s1"}
    with pytest.raises(LeakageError):
        PlayDataSampler().sample(feat, poses, vis, seq, frames, np.arange(18), parts=parts)


class _StubObs:
    def __init__(self, C: int):
        self.C = C

    def sample(self, classes, vis, u):
        out = np.zeros((len(classes), self.C))
        out[np.arange(len(classes)), np.asarray(classes, int)] = 1.0
        return out - out.mean(1, keepdims=True)


class _PersistencePredictor:
    def __init__(self, D: int = 24):
        self.D, self.calls = D, 0

    def predict_np(self, w: Windows):
        self.calls += 1
        n = len(w)
        return (w.last_x.astype(np.float32), np.ones_like(w.last_x, dtype=np.float32),
                np.full(n, 0.5, np.float32), np.zeros((n, 4), np.float32))


def _actions():
    return [(da, de) for da in (-1.0, -0.6, 0.6, 1.0) for de in (-0.2, 0.0, 0.2)] + [(0.0, 0.0)]


def test_latent_planner_budget_determinism_and_compare_identical_episodes():
    from rhan.perception import fit_linear_probe
    from rhan.simulator import ControlledViewWorld, collect_action_dataset

    C, D = 4, 12
    CS = ClassSpace(tuple(f"c{i}" for i in range(C)))
    world = lambda: ControlledViewWorld(world_seed=1, n_classes=C, dim=D, noise_sigma=1.0, vis_floor=0.05, vis_gain=0.95)
    dat = collect_action_dataset(world(), 80, 6, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    tr = np.where(eps < 50)[0]
    probe = fit_linear_probe(dat["features"][tr], dat["labels"][tr], C, l2=1e-1)
    score_fn = lambda x: probe.logits(x)
    obs = ClassConditionalObsModel(2).fit(score_fn(dat["features"][tr]), dat["labels"][tr], dat["visibility"][tr], SplitRole.TRAIN, "tr")
    acts, budget = _actions(), 4.0
    pred = _PersistencePredictor(D)
    cfg = IntegratorConfig()
    mk_pol = lambda: LatentPlanningPolicy(pred, obs, DependenceModel(), cfg, n_samples=8, seed=0, horizon=2, n_shoot=6,
                                          max_predictor_calls=3)
    mk = lambda s, k: ControlledCameraEnvironment(world(), acts, score_fn, CS.space_id, C, Budget(budget))
    pols = {"greedy_ig": lambda: GreedyIGPolicy(obs, n_samples=8), "latent_planner": mk_pol}
    rep = compare_policies(mk, pols, list(range(4)), keys=[f"e{i}" for i in range(4)], n_boot=20, seed=3)
    assert_equal_conditions(rep.results)
    for r in rep.results["latent_planner"]:
        assert r.spent <= budget + 1e-9
        assert r.predictor_calls > 0
        assert r.predictor_calls <= 3 * (r.n_acq + 1)
        assert all("predictor_calls=" in s.note for s in r.steps) if r.steps else True

    # deterministic under the same episode key and seed
    p1, p2 = mk_pol(), mk_pol()
    e1, e2 = mk(0, "same"), mk(0, "same")
    from rhan.active_perception import run_episode
    r1 = run_episode(e1, p1, 0, "same")
    r2 = run_episode(e2, p2, 0, "same")
    assert [s.cid for s in r1.steps] == [s.cid for s in r2.steps]
    assert r1.predictor_calls == r2.predictor_calls


# ------------------------------------------------------------------------------------------------------------------------- S12 stage
def _s12_context(tmp_path: Path, **overrides) -> StageContext:
    rng = np.random.default_rng(7)
    C, D = 3, 8
    seqs = []
    labels = []
    for si in range(30):
        s = f"seq{si}"
        seqs.extend([s] * 4)
        labels.extend([si % C] * 4)
    n = len(seqs)
    cls = rng.normal(size=(n, D)).astype(np.float32)
    frames = np.tile(np.arange(4, dtype=np.int64), 30)
    cams = [CameraView.from_matrices(np.eye(3), (float(i % 4), 0.0, 0.0)) for i in range(n)]
    vd = ViewData(ClassSpace(tuple(f"c{i}" for i in range(C))), cls, cls.copy(), None, 2, np.array(labels, np.int64),
                  seqs, frames, cams, [f"img{i}" for i in range(n)], None, np.ones(n, np.float32), np.ones(n, np.float32),
                  "synthetic-w6", "random")
    layout = RunLayout(tmp_path / "run")
    s0 = layout.stage_dir("S0")
    s0.mkdir(parents=True)
    vd.save(s0 / "viewdata")
    # choose dev sequences that populate BOTH halves of split_halves(..., "s12-dev")
    half = lambda s: half_of(s, "s12-dev")
    names = [f"seq{i}" for i in range(30)]
    dev = [s for s in names[15:] if half(s) == 0][:2] + [s for s in names[15:] if half(s) == 1][:2]
    rest = [s for s in names if s not in dev]
    train, calib = rest[:16], rest[16:20]
    parts = {SplitRole.TRAIN: train, SplitRole.DEV: dev, SplitRole.CALIB: calib, SplitRole.TEST: rest[20:]}
    (s0 / "splits.json").write_text(json.dumps({"salt": "x", "fractions": {"train": 0.5, "dev": 0.2, "calib": 0.1, "test": 0.2},
                                                "unit": "sequence", "partition_hash": partition_hash(parts),
                                                "roles": {r.value: sorted(v) for r, v in parts.items()}}), encoding="utf-8")
    layout.write_manifest("S0", {"stage_id": "S0", "status": "DONE", "config_hash": "x", "data_hash": "x", "seed": 1,
                                "scope": "smoke", "inputs": {}, "outputs": {}})
    kw = dict(feature_from="S0", history=2, max_ahead=1, n_loops=2, d_model=8, d_latent=4, n_boot=5,
              train={"max_steps": 2, "batch_size": 8, "eval_every_steps": 1, "checkpoint_every_steps": 1,
                     "log_every_steps": 1, "ddp": "off", "amp": False})
    kw.update(overrides)
    return StageContext(layout=layout, stage_id="S12", cfg=LoopedWMConfig(**kw), data_cfg=DataConfig(),
                        seed=1, scope="smoke", logger=JsonlLogger(None, echo=False))


def test_s12_stage_reports_metric_names_and_invariants(tmp_path):
    ctx = _s12_context(tmp_path)
    out = run_s12(ctx)
    assert out.status.value == "DONE"
    m = out.metrics
    for key in ("exit_0_nll", "exit_1_nll", "exit_0_mse", "exit_0_vis", "selected_exit_distribution",
                "skill_vs_persistence_nll", "n_loops", "param_count", "exit_policy", "weight_scheme"):
        assert key in m, key
    assert out.invariants["no_future_leakage"] is True
    assert out.invariants["weight_tying_param_count_independent_of_T"] is True
    assert out.invariants["gradient_flows_to_all_exits"] is True
    assert (ctx.dir / "world" / "world_set.json").exists()
    meta = json.loads((ctx.dir / "world" / "world_set.json").read_text(encoding="utf-8"))
    assert meta["predictor_kind"] == "looped"
    loaded = ModelSet.load(ctx.dir / "world")
    assert len(loaded.members) == 1 and isinstance(loaded.members[0], LoopedPredictor)


def test_looped_modelset_roundtrip_old_world_set_without_kind_still_loads(tmp_path):
    w = _windows(n=8, seed=4)
    cfg = LoopedPredictorConfig(feat_dim=8, d_model=16, d_latent=4, n_loops=2)
    m = _fit_norm(LoopedPredictor(cfg), w)
    _randomize_heads(m, 9)
    ms = ModelSet([m.eval()])
    d = tmp_path / "looped"
    ms.save(d)
    meta = json.loads((d / "world_set.json").read_text(encoding="utf-8"))
    assert meta["predictor_kind"] == "looped"
    loaded = ModelSet.load(d)
    assert isinstance(loaded.members[0], LoopedPredictor)
    assert np.allclose(ms.predict(w)["mean"], loaded.predict(w)["mean"])
    # old run: world_set.json without predictor_kind loads as world_model
    from rhan.world_model import WorldModel, PredictorConfig
    wc = PredictorConfig(feat_dim=8, d_model=16, d_latent=4)
    wm = WorldModel(wc)
    _ = _fit_norm if False else None
    with torch.no_grad():
        wm.norm.fit(torch.from_numpy(w.last_x), torch.from_numpy(w.tx))
    old = tmp_path / "old"
    old.mkdir()
    torch.save({k: v.detach().cpu() for k, v in wm.state_dict().items()}, old / "member_0.pt")
    (old / "world_set.json").write_text(json.dumps({"predictor": wc.to_dict(), "n_members": 1, "scale": 1.0,
                                                    "scale_fit_id": ""}), encoding="utf-8")
    assert "predictor_kind" not in json.loads((old / "world_set.json").read_text(encoding="utf-8"))
    loaded_old = ModelSet.load(old)
    assert isinstance(loaded_old.members[0], WorldModel)
    assert loaded_old.predictor_kind == "world_model"


def test_latent_planner_choice_is_stable_when_shoots_exceed_call_budget():
    from rhan.perception import fit_linear_probe
    from rhan.simulator import ControlledViewWorld, collect_action_dataset
    from rhan.active_perception import run_episode

    C, D = 4, 12
    CS = ClassSpace(tuple(f"c{i}" for i in range(C)))
    world = lambda: ControlledViewWorld(world_seed=1, n_classes=C, dim=D, noise_sigma=1.0, vis_floor=0.05, vis_gain=0.95)
    dat = collect_action_dataset(world(), 80, 6, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    tr = np.where(eps < 50)[0]
    probe = fit_linear_probe(dat["features"][tr], dat["labels"][tr], C, l2=1e-1)
    score_fn = lambda x: probe.logits(x)
    obs = ClassConditionalObsModel(2).fit(score_fn(dat["features"][tr]), dat["labels"][tr], dat["visibility"][tr], SplitRole.TRAIN, "tr")
    acts, budget = _actions(), 4.0
    cfg = IntegratorConfig()
    mk_env = lambda k: ControlledCameraEnvironment(world(), acts, score_fn, CS.space_id, C, Budget(budget))
    # max_predictor_calls=1: the shared first-step query exhausts the budget; shooting must stop after the first shot.
    mk_pol = lambda n_shoot: LatentPlanningPolicy(_PersistencePredictor(D), obs, DependenceModel(), cfg,
                                                  n_samples=8, seed=0, horizon=3, n_shoot=n_shoot, max_predictor_calls=1)
    choices = []
    for n_shoot in (2, 50):
        r = run_episode(mk_env(0), mk_pol(n_shoot), 0, "budget-key")
        choices.append([s.cid for s in r.steps])
    assert choices[0] == choices[1]


def test_modelset_predictor_kind_uses_isinstance_not_class_name():
    class CustomLoopedConfig(LoopedPredictorConfig):
        pass
    cfg = CustomLoopedConfig(feat_dim=8, d_model=16, d_latent=4, n_loops=2)
    ms = ModelSet([SimpleNamespace(cfg=cfg)])
    assert ms.predictor_kind == "looped"


def test_default_run_identity_hash_unchanged():
    assert RunConfig().identity_hash() == "11b15c29bc4016d4"


def test_looped_config_validation():
    with pytest.raises(ConfigError):
        LoopedWMConfig(feature_from="bad")
    with pytest.raises(ConfigError):
        LoopedWMConfig(exit_policy="uncertainty")
    with pytest.raises(ConfigError):
        LoopedWMConfig(weight_scheme="bad")
    LoopedWMConfig(exit_policy="uncertainty", exit_threshold=0.5)

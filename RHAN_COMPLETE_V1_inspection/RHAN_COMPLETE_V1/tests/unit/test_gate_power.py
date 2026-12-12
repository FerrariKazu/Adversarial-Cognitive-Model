"""The G8 gate's third criterion (spend) and its power analysis (D-040): on synthetic episode results with a KNOWN true difference."""
import numpy as np
import pytest

from rhan.active_perception.types import EpisodeResult
from rhan.controller.gate import gate_power, noninferiority_gate


def episodes(n, nll, correct, spent, seed, tag="c"):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append(EpisodeResult(policy=tag, episode_key=f"e{i}", condition_hash=f"h{i}", label=0, belief=np.zeros(2), belief_trace=[], steps=[], n_acq=2, spent=float(spent[i]),
                                 top_class=0, correct=bool(correct[i]), nll=float(nll[i]), entropy=0.0, decision="ACCEPT", stop_reason="x", trace_hash="t", provenance="OBSERVED"))
    return out


def pair(n, d_nll=0.0, d_acc_flip=0.0, d_spend=0.0, seed=0, noise=0.3):
    """reference and challenger on the same episodes; the challenger's NLL is the reference's + d_nll + noise, flips a share of correct answers, spends d_spend more"""
    rng = np.random.default_rng(seed)
    base_nll = rng.gamma(2.0, 0.1, n)
    base_ok = rng.random(n) < 0.92
    base_sp = 2.4 + rng.normal(0, 0.8, n)
    ch_nll = base_nll + d_nll + rng.normal(0, noise, n)
    ch_ok = base_ok.copy()
    flip = rng.random(n) < d_acc_flip
    ch_ok[flip & base_ok] = False
    return episodes(n, ch_nll, ch_ok, base_sp + d_spend + rng.normal(0, 0.3, n), seed + 1, "ch"), episodes(n, base_nll, base_ok, base_sp, seed + 2, "ref")


def test_spend_is_an_extra_criterion_and_the_default_gate_is_unchanged():
    ch, ref = pair(400, d_spend=3.0)
    plain = noninferiority_gate(ch, ref, margin_nll=0.2, margin_acc=0.1, n_boot=300)
    assert plain["passed"] and [c["name"] for c in plain["criteria"]] == ["nll", "accuracy"] and "spend_diff" not in plain
    withs = noninferiority_gate(ch, ref, margin_nll=0.2, margin_acc=0.1, n_boot=300, margin_spend=0.6)
    assert not withs["passed"] and [c["name"] for c in withs["criteria"]] == ["nll", "accuracy", "spend"]
    sp = withs["criteria"][2]
    assert not sp["met"] and sp["estimate"] == pytest.approx(3.0, abs=0.2) and sp["bound"] > 0.6, "a controller that never stops early is caught"
    cheap, ref2 = pair(400, d_spend=0.0, seed=3)
    assert noninferiority_gate(cheap, ref2, margin_nll=0.2, margin_acc=0.1, n_boot=300, margin_spend=0.6)["passed"]


def test_power_is_low_when_the_sample_is_small_and_high_when_it_is_large():
    small_ch, small_ref = pair(60, d_acc_flip=0.1, seed=1)
    big_ch, big_ref = pair(600, d_acc_flip=0.1, seed=1)
    kw = dict(margin_nll=0.04, margin_acc=0.04, margin_spend=0.6, seed=0)
    ps, pb = gate_power(small_ch, small_ref, **kw), gate_power(big_ch, big_ref, **kw)
    assert ps["joint_power"] < 0.5 < 0.8 <= pb["joint_power"] and not ps["adequate"] and pb["adequate"]
    assert ps["required_episodes"] > 60 and pb["required_episodes"] < 600
    assert set(ps["per_criterion"]) == {"nll", "accuracy", "spend"}


def test_power_measures_the_gate_not_the_challenger():
    """the same variance gives the same power whether the challenger happened to be better or worse"""
    a_ch, a_ref = pair(200, d_nll=-0.2, seed=5)
    b_ch, b_ref = pair(200, d_nll=+0.2, seed=5)
    kw = dict(margin_nll=0.05, margin_acc=0.05, seed=0)
    assert gate_power(a_ch, a_ref, **kw)["joint_power"] == pytest.approx(gate_power(b_ch, b_ref, **kw)["joint_power"], abs=0.02)


def test_a_truly_worse_controller_has_less_power_to_pass_than_an_equal_one():
    ch, ref = pair(300, d_acc_flip=0.1, seed=7)
    kw = dict(margin_nll=0.06, margin_acc=0.05, seed=0)
    eq, third = gate_power(ch, ref, gap_fraction=0.0, **kw), gate_power(ch, ref, gap_fraction=1.0 / 3.0, **kw)
    assert third["joint_power"] <= eq["joint_power"]


def test_the_v3_situation_reproduced():
    """~100 episodes, accuracy margin 3 points, a few percent discordant episodes: even a truly equal controller cannot pass (the v1 G8 finding)"""
    ch, ref = pair(100, d_acc_flip=0.0, seed=11)
    flips = np.random.default_rng(12).random(100) < 0.12                       # ~12% of episodes differ in correctness, in either direction
    for r, f in zip(ch, flips):
        if f:
            r.correct = not r.correct
    p = gate_power(ch, ref, margin_nll=0.5, margin_acc=0.03, seed=0)
    assert p["per_criterion"]["accuracy"]["power"] < 0.5 and not p["adequate"]

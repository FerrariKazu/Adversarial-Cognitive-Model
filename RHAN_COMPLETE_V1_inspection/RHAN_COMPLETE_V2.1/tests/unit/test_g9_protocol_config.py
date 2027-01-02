import dataclasses

import pytest

from rhan.core.errors import ConfigError
from rhan.orchestration.configs import IntegratedConfig, RunConfig
from rhan.orchestration.stage_causal import outside_cases, outside_cases_heldout

DEFAULT_S9_HASH = "58cd481939b43cd6"      # measured before these fields were added


def test_defaults_do_not_move_any_identity():
    assert IntegratedConfig().identity_hash() == DEFAULT_S9_HASH
    assert RunConfig().identity_hash() == "11b15c29bc4016d4"


def test_the_amended_protocol_gets_its_own_identity():
    amended = IntegratedConfig(cee_coverage_first=True, cee_samples_per_experiment=80, cee_outside_cases="all")
    assert amended.identity_hash() != DEFAULT_S9_HASH
    assert IntegratedConfig.from_dict(amended.to_dict()) == amended


@pytest.mark.parametrize("bad", [dict(cee_samples_per_experiment=0), dict(cee_outside_cases="heldout")])
def test_bad_values_fail_closed(bad):
    with pytest.raises(ConfigError):
        IntegratedConfig(**bad)


def test_all_means_the_two_design_cases_and_the_four_held_out_ones():
    names = [c.name for c in (*outside_cases(), *outside_cases_heldout())]
    assert len(names) == len(set(names)) == 6


def test_coverage_first_changes_the_planner_only_never_the_baselines():
    from rhan.causal.evaluate import compare_strategies
    from rhan.orchestration.stage_causal import families, with_samples
    f = with_samples(families()[0], 80)
    off = compare_strategies(f.space, f.candidates, n_runs=2, budget=f.budget, seed=3)
    on = compare_strategies(f.space, f.candidates, n_runs=2, budget=f.budget, seed=3, coverage_first=True)
    for name in ("random", "observational", "fixed"):
        assert on.of(name) == off.of(name), name
    assert all(r.kind == "unresolved" for r in on.of("observational"))
    assert all(r.n_experiments >= len(f.candidates) for r in on.of("eig"))

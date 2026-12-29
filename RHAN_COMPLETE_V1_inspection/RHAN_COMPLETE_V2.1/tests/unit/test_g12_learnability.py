"""The toy pilot must not report OK when every learned arm is at chance."""
from rhan.compositional.toy_pilot import every_rung_learns


def _rung(ci_low):
    return {"arms": {"dense_xattn": {"small": {"metrics": {"dev-in": {"ci_low": ci_low}}}},
                     "oracle_attrs": {"small": {"metrics": {"dev-in": {"ci_low": 1.0}}}}}}


def test_all_arms_at_chance_fails_even_though_the_oracle_is_perfect():
    ok, majority = every_rung_learns([_rung(0.49), _rung(0.50)], [0, 1] * 50)
    assert majority == 0.5 and not ok


def test_needs_every_rung_and_uses_the_majority_rate():
    labels = [1] * 7 + [0] * 3
    assert not every_rung_learns([_rung(0.9), _rung(0.65)], labels)[0]
    assert every_rung_learns([_rung(0.9), _rung(0.75)], labels)[0]
    assert not every_rung_learns([], labels)[0]

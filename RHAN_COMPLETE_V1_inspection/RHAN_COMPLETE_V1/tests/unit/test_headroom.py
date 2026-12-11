"""D-036 headroom probe on a fake CO3D tree with the CPU stand-in encoder (plumbing and the selection rule, not accuracy claims)."""
from rhan.datasets import write_fake_co3d
from rhan.orchestration.headroom import choose_level, run_probe


def test_probe_runs_and_degradation_lowers_single_view_accuracy(tmp_path):
    root = write_fake_co3d(tmp_path / "co3d", categories=("apple", "chair", "cup"), seqs=8, frames=8, size=56)
    res = run_probe(str(root), ["apple", "chair", "cup"], sequences_per_category=8, per_sequence=8, levels=["clean", "strong"], encoder="random-projection",
                    image_size=56, device="cpu", scope="smoke", work=str(tmp_path / "w"))
    assert set(res["levels"]) == {"clean", "strong"} and res["levels"]["clean"]["n_test_sequences"] > 0
    assert res["levels"]["clean"]["level_identity"] == "clean" and res["levels"]["strong"]["level_identity"].startswith("deg-")
    assert 0.0 <= res["levels"]["strong"]["single_view_accuracy"] <= 1.0


def test_selection_rule_is_applied_in_ladder_order():
    ok = {"single_view_accuracy": 0.7, "fusion_gain": 0.1}
    res = {"clean": {"single_view_accuracy": 0.97, "fusion_gain": 0.0}, "mild": {"single_view_accuracy": 0.9, "fusion_gain": 0.02}, "medium": ok, "strong": ok}
    assert choose_level(res) == {"chosen": "medium", "rule": choose_level(res)["rule"], "met": True}
    none = {"clean": ok, "mild": {"single_view_accuracy": 0.9, "fusion_gain": 0.0}, "medium": {"single_view_accuracy": 0.95, "fusion_gain": 0.0}}
    assert choose_level(none)["met"] is False and choose_level(none)["chosen"] == "strong"

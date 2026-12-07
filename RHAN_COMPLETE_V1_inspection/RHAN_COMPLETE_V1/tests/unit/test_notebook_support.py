"""``rhan.kaggle.notebook_support``: the helpers every notebook cell calls.  The notebooks themselves are tested in ``tests/integration/test_notebooks.py``;
this file tests the helpers' own behaviour, including the cases a notebook run on the smoke profile never reaches (a second session restoring the first one's output,
a missing or damaged run, the Kaggle profile's overrides)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pipeline_support import truncate_from

from rhan.core.errors import ConfigError
from rhan.evaluation.blockers import BLOCKERS
from rhan.kaggle import notebook_support as nbs
from rhan.kaggle.checkpoint_manager import STATE_DIR, StateError, load_state, verify_state
from rhan.storage.base import StorageCapExceeded
from rhan.orchestration.cli import build_parser

ROOT = Path(__file__).resolve().parents[2]


def make_ws(tmp_path, profile="smoke", name=None, **kw):
    return nbs.workspace(profile, name, base=kw.pop("base", tmp_path / "out"), root=kw.pop("root", tmp_path / "kaggle"), repo=ROOT, environ=kw.pop("environ", {}), **kw)


# ---------------------------------------------------------------------------------------------------------------------- workspace and commands
def test_the_smoke_profile_is_the_cpu_fixture_with_no_overrides(tmp_path):
    ws = make_ws(tmp_path)
    assert ws.profile == "smoke" and ws.name == "smoke" and ws.config == ROOT / "configs" / "integrated" / "smoke_cpu.yaml"
    assert ws.run_dir == tmp_path / "out" / "rhan_runs" / "smoke" and ws.overrides == [] and ws.session_hours is None


def test_the_kaggle_profile_puts_the_run_and_the_cache_in_the_saved_output_and_carries_what_you_supply(tmp_path):
    ws = make_ws(tmp_path, "kaggle", data_root="/kaggle/input/co3d", encoder_weights_file="/kaggle/input/w/dinov2.safetensors", encoder_weights_sha256="ab" * 32)
    assert ws.name == "rhan-kaggle" and ws.config.name == "kaggle_t4x2.yaml" and ws.session_hours == 5.0
    assert f"data.cache_root={tmp_path / 'out' / 'feature_cache'}" in ws.overrides, "the feature cache must live in the directory that is saved as the output"
    assert "data.data_root=/kaggle/input/co3d" in ws.overrides and "data.encoder_weights_file=/kaggle/input/w/dinov2.safetensors" in ws.overrides
    assert f"data.encoder_weights_sha256={'ab' * 32}" in ws.overrides
    bare = make_ws(tmp_path, "kaggle")
    assert not any(o.startswith("data.encoder_weights") for o in bare.overrides), "an encoder pin that was not supplied must not be invented"
    assert any("REPLACE-WITH" in o for o in bare.overrides if o.startswith("data.data_root")), "an unset data root stays an explicit placeholder that preflight rejects"
    assert make_ws(tmp_path, "kaggle", session_hours=3.5).session_hours == 3.5
    with pytest.raises(ConfigError, match="profile must be one of"):
        make_ws(tmp_path, "tpu")


def test_where_the_output_goes(tmp_path):
    assert make_ws(tmp_path, base=None).base == ROOT / ".rhan_notebooks", "off Kaggle the default is a directory inside the repository, never the filesystem root"
    kaggle = tmp_path / "kaggle"
    (kaggle / "working").mkdir(parents=True)
    assert make_ws(tmp_path, base=None).base == kaggle / "working", "on Kaggle the output is /kaggle/working"
    assert make_ws(tmp_path, base=None, environ={"RHAN_NB_BASE": str(tmp_path / "elsewhere")}).base == tmp_path / "elsewhere"
    assert make_ws(tmp_path, base=tmp_path / "explicit", environ={"RHAN_NB_BASE": str(tmp_path / "elsewhere")}).base == tmp_path / "explicit"


def test_commands_are_what_a_shell_would_run_and_the_real_parser_accepts_them(tmp_path):
    ws = make_ws(tmp_path, "kaggle", data_root="/d")
    t = ws.command("train", "--upto", "S3")
    assert t[:4] == ["python", "-m", "rhan.orchestration.cli", "train"] and t[4:6] == ["--config", "configs/integrated/kaggle_t4x2.yaml"] and "--set" in t
    assert t[-4:] == ["--max-session-hours", "5", "--upto", "S3"]
    ns = build_parser().parse_args(t[3:])
    assert ns.cmd == "train" and ns.upto == "S3" and ns.max_session_hours == 5.0 and any(s.startswith("data.data_root=") for s in ns.set)
    assert "--max-session-hours" not in ws.command("validate") and "--config" not in ws.command("validate") and "--run-dir" in ws.command("validate")
    assert "--max-session-hours" not in make_ws(tmp_path).command("train"), "the smoke profile has no session budget"
    assert ws.command("resume")[-2:] == ["--max-session-hours", "5"]
    for cmd in ("preflight", "audit-data", "extract-features", "train", "resume", "status", "validate", "evaluate", "export", "verify-artifacts"):
        build_parser().parse_args(ws.command(cmd)[3:])
    with pytest.raises(ConfigError, match="unknown orchestrator command"):
        ws.command("blockers")


def test_the_repository_is_found_from_the_working_directory_or_the_usual_kaggle_places(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kaggle = tmp_path / "kaggle"
    with pytest.raises(ConfigError, match="cannot find the RHAN_COMPLETE_V1 directory"):
        nbs.find_repo(root=kaggle)
    fake = kaggle / "input" / "code" / "RHAN_COMPLETE_V1"
    (fake / "rhan").mkdir(parents=True)
    (fake / "rhan" / "__init__.py").write_text("")
    (fake / "configs").mkdir()
    assert nbs.find_repo(root=kaggle) == fake
    assert nbs.find_repo(ROOT, root=kaggle) == ROOT, "an explicit start wins"
    monkeypatch.chdir(ROOT / "tests")
    assert nbs.find_repo(root=kaggle) == ROOT, "a notebook started in a subdirectory still finds the repository"


def test_stage_config_applies_the_overrides_and_is_json(tmp_path):
    ws = make_ws(tmp_path, extra_overrides=["stages.S3.ensemble_members=4"])
    sc = ws.stage_config("S3")
    assert sc["ensemble_members"] == 4 and json.dumps(sc)
    assert make_ws(tmp_path).stage_config("S3")["ensemble_members"] != 4


# ---------------------------------------------------------------------------------------------------------------------- running a command
def test_run_stages_asks_for_everything_up_to_a_stage_not_for_that_stage_alone(tmp_path, monkeypatch):
    """``--upto S3`` runs S0..S3 (finished ones are skipped); ``--stages S3`` would run S3 on its own and fail on a fresh run."""
    calls = []
    monkeypatch.setattr(nbs, "cli", lambda ws, command, *args, **kw: calls.append((command, args)) or 0)
    ws = make_ws(tmp_path)
    assert nbs.run_stages(ws, "S3") == 0 and calls[-1] == ("train", ("--upto", "S3"))
    nbs.run_stages(ws, "S3", only=("S1", "S2"))
    assert calls[-1] == ("train", ("--stages", "S1,S2"))
    nbs.run_stages(ws, "S3", force=True)
    assert calls[-1] == ("train", ("--upto", "S3", "--force"))


def test_cli_prints_the_command_runs_it_and_says_what_the_exit_code_means(tmp_path, capsys):
    ws = make_ws(tmp_path)
    assert nbs.cli(ws, "status") == 2
    out = capsys.readouterr().out
    assert out.startswith("$ python -m rhan.orchestration.cli status --run-dir ") and "is not a run directory" in out and "exit code 2: blocked by design or invalid configuration" in out
    assert nbs.cli(ws, "status", show=False) == 2 and "$ " not in capsys.readouterr().out
    assert nbs.cli(ws, "verify-artifacts") == 1 and "exit code 1: failed" in capsys.readouterr().out
    assert set(nbs.EXIT_MEANING) == {0, 1, 2, 75, 130}


# ---------------------------------------------------------------------------------------------------------------------- reading a run
@pytest.fixture
def finished_ws(smoke_run, tmp_path):
    ws = make_ws(tmp_path)
    smoke_run.copy_to(ws.run_dir)
    return ws


def test_without_a_run_every_reader_says_so_instead_of_failing(tmp_path, capsys):
    ws = make_ws(tmp_path)
    assert "no run at" in nbs.status(ws) and nbs.manifest(ws, "S3") is None
    assert nbs.require(ws, "S3") is False
    nbs.show_manifest(ws, "S3")
    nbs.outputs(ws, "S3")
    nbs.show_gates(ws, "S3")
    nbs.show_metric(ws, "S3", "x")
    nbs.show_json(tmp_path / "nope.json")
    assert nbs.hand_over(ws) is None
    out = capsys.readouterr().out
    for needle in ("no run at", "S3: no manifest yet (status: not run)", "S3: no manifest yet", "S3: no gate measurements attached", "does not exist (yet)", "no run to hand over yet"):
        assert needle in out, needle


def test_the_readers_report_a_finished_run_as_it_is(finished_ws, capsys):
    ws = finished_ws
    assert nbs.require(ws, "S0", "S9") is True and capsys.readouterr().out == ""
    st = nbs.status(ws).splitlines()
    assert len(st) == 10 and all(line.endswith("DONE") for line in st) and st[2].startswith("S2  S2_object_representation")
    nbs.show_manifest(ws, "S3")
    nbs.outputs(ws, "S3")
    nbs.show_gates(ws, "S2")
    nbs.show_gates(ws, "S1")
    nbs.show_metric(ws, "S9", "causal", max_chars=200)
    nbs.show_metric(ws, "S9", "causal", "no_such_key")
    nbs.show_json(ws.run_dir / "RUN.json", keys=["name", "absent"])
    nbs.show_blockers()
    out = capsys.readouterr().out
    assert "== S3 " in out and 'scope: "smoke"' in out and "recorded output file(s)" in out and "KiB" in out
    assert "invariants: " in out and "claims: " in out, "what a stage asserts about itself and the claims it makes are the point of showing a manifest"
    assert "gate G2:" in out and "S1: no gate measurements attached" in out
    assert "S9 metrics.causal: " in out and "the full value is in the manifest" in out, "long values are clipped, and say so"
    assert "metrics has no 'causal.no_such_key'" in out
    assert '{"name": "rhan-smoke-integrated"}' in out
    assert all(f"{k}: " in out for k in BLOCKERS)


def test_require_says_which_stages_are_not_done_and_a_missing_output_is_flagged(finished_ws, capsys):
    ws = finished_ws
    victim = next(iter(sorted(nbs.manifest(ws, "S3")["outputs"])))
    (ws.run_dir / "stages" / "S3_reliability" / victim).unlink()
    nbs.outputs(ws, "S3")
    assert "(missing: verify-artifacts will say so)" in capsys.readouterr().out
    truncate_from(ws.run_dir, "S5")
    assert nbs.require(ws, "S4", "S5", "S6") is False
    out = capsys.readouterr().out
    assert "'S5': 'PENDING'" in out and "'S6': 'PENDING'" in out and "'S4'" not in out
    assert nbs.status(ws).splitlines()[5].endswith("PENDING")


# ---------------------------------------------------------------------------------------------------------------------- handing a run from one session to the next
def sealed_output(smoke_run, tmp_path, name=None):
    """Session 1's saved output, attached to session 2 as an input under ``<root>/input/prev-session``."""
    prev = tmp_path / "kaggle" / "input" / "prev-session"
    ws1 = make_ws(tmp_path, name=name, base=prev)
    smoke_run.copy_to(ws1.run_dir)
    rep = nbs.hand_over(ws1)
    assert rep is not None and rep.n_files > 50
    return ws1, rep


def test_a_second_session_restores_the_first_ones_run_and_continues_from_it(smoke_run, tmp_path, capsys):
    ws1, rep = sealed_output(smoke_run, tmp_path)
    (tmp_path / "kaggle" / "working").mkdir(parents=True)
    ws2 = make_ws(tmp_path, base=tmp_path / "kaggle" / "working")
    assert not (ws2.run_dir / "RUN.json").exists()
    capsys.readouterr()
    got = nbs.restore_previous(ws2)
    assert got is not None and got.copied == rep.n_files and "restored run 'rhan-smoke-integrated'" in capsys.readouterr().out
    assert (ws2.run_dir / "RUN.json").is_file() and nbs.require(ws2, "S0", "S9")
    assert verify_state(ws2.base, load_state(next((ws2.base / STATE_DIR).glob("*.json"))))["ok"]
    assert nbs.restore_previous(ws2) is None and "already holds a run: nothing to restore" in capsys.readouterr().out
    assert nbs.cli(ws2, "status", show=False) == 0, "the restored run must be usable by the pipeline's own commands"


def test_a_state_for_another_run_directory_is_not_taken_and_the_message_says_why(smoke_run, tmp_path, capsys):
    sealed_output(smoke_run, tmp_path)
    (tmp_path / "kaggle" / "working").mkdir(parents=True)
    other = make_ws(tmp_path, name="a-different-run", base=tmp_path / "kaggle" / "working")
    capsys.readouterr()
    assert nbs.restore_previous(other) is None
    out = capsys.readouterr().out
    assert "no sealed earlier session for this run is attached" in out and "rhan_runs/smoke" in out and "use the same RUN_NAME" in out
    assert not (other.run_dir / "RUN.json").exists()
    capsys.readouterr()
    empty = tmp_path / "other-kaggle"
    assert nbs.restore_previous(make_ws(tmp_path, base=tmp_path / "empty-working", root=empty)) is None, "with nothing attached at all this is simply a first session"
    out = capsys.readouterr().out
    assert "first session" in out and "attached states are" not in out


def test_a_damaged_attached_output_stops_the_restore_instead_of_starting_over_silently(smoke_run, tmp_path):
    ws1, _ = sealed_output(smoke_run, tmp_path)
    (ws1.run_dir / "stages" / "S3_reliability" / "manifest.json").write_text("{}")
    (tmp_path / "kaggle" / "working").mkdir(parents=True)
    ws2 = make_ws(tmp_path, base=tmp_path / "kaggle" / "working")
    with pytest.raises(StateError):
        nbs.restore_previous(ws2)
    assert not (ws2.run_dir / "RUN.json").exists(), "a damaged hand-over must leave no half-restored run behind"


def test_the_hand_over_state_covers_the_feature_cache_when_there_is_one(finished_ws, capsys):
    cache = finished_ws.base / "feature_cache" / "shard_0.bin"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x" * 100)
    rep = nbs.hand_over(finished_ws)
    st = load_state(rep.state_file)
    assert any(e["path"] == "feature_cache/shard_0.bin" for e in st["files"]) and "sealed" in capsys.readouterr().out
    with pytest.raises(StorageCapExceeded):
        nbs.hand_over(finished_ws, cap_gib=1e-9)

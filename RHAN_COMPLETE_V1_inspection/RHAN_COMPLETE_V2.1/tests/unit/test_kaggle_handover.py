"""``rhan.kaggle.checkpoint_manager`` and ``rhan.kaggle.session_manager``: the hand-over of a run between sessions, on fake run directories (no pipeline).

The guarantees under test are the ones a Kaggle user relies on at 4 a.m.: a restored run is byte-identical to what was sealed or the restore says exactly
why not; a damaged, edited, incomplete or mismatched hand-over is refused before it can be mistaken for the real thing; nothing a manifest references is
ever deleted to make room; and the session record tells how many sessions a run took.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rhan.core.errors import ConfigError, ResumeError
from rhan.kaggle.checkpoint_manager import (STATE_DIR, StateError, find_states, load_state, restore, safe_name, seal, state_path, verify_state)
from rhan.kaggle.session_manager import (DEFAULT_HOURS, ENV_HOURS, SESSIONS_FILE, KaggleSession, n_sessions, read_sessions, resolve_budget, write_session_summary)
from rhan.storage.base import StorageCapExceeded


def make_run(base: Path, name="rhan-t", config_hash="abc123", seed=7, cache=True):
    run = base / "rhan_runs" / name
    (run / "stages" / "S1_semantic_perception").mkdir(parents=True)
    (run / "RUN.json").write_text(json.dumps({"name": name, "config_hash": config_hash, "seed": seed}))
    (run / "run_config.json").write_text("{}")
    (run / "stages" / "S1_semantic_perception" / "head.pt").write_bytes(os.urandom(4096))
    (run / "stages" / "S1_semantic_perception" / "log.jsonl").write_text('{"step": 1}\n')
    c = None
    if cache:
        c = base / "feature_cache"
        (c / "features").mkdir(parents=True)
        for i in range(3):
            (c / "features" / f"shard_{i}.npy").write_bytes(os.urandom(2048))
    return run, c


# ---------------------------------------------------------------------------------------------------------------------- seal / restore
def test_seal_then_restore_reproduces_every_file_byte_for_byte(tmp_path):
    a, b = tmp_path / "out1", tmp_path / "work2"
    run, cache = make_run(a)
    rep = seal(a, run, cache, session_index=1)
    assert rep.n_files == 7 and state_path(a, "rhan-t").exists() and rep.run_name == "rhan-t"
    st = load_state(rep.state_file)
    assert st["identity"] == {"config_hash": "abc123", "seed": 7, "name": "rhan-t"} and st["run_dir"] == "rhan_runs/rhan-t" and st["cache_dir"] == "feature_cache"
    assert st["session_index"] == 1 and set(st["stages"].values()) == {"PENDING"}
    out = restore(a, b)
    assert out.copied == 7 and out.skipped == 0 and out.run_dir == b / "rhan_runs" / "rhan-t"
    for e in st["files"]:
        assert (a / e["path"]).read_bytes() == (b / e["path"]).read_bytes()
    assert verify_state(b, st)["ok"]
    assert state_path(b, "rhan-t").read_bytes() == state_path(a, "rhan-t").read_bytes()      # the destination keeps the record of what was restored
    assert verify_state(b, state_path(b, "rhan-t"))["ok"]


def test_restore_is_idempotent_and_repairs_an_interrupted_copy(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run, cache = make_run(a)
    seal(a, run, cache)
    restore(a, b)
    assert restore(a, b).copied == 0 and restore(a, b).skipped == 7                      # the second restore finds everything in place
    victim = b / "feature_cache" / "features" / "shard_1.npy"
    victim.write_bytes(b"torn")                                                         # an interrupted copy / a damaged file in the destination
    again = restore(a, b)
    assert again.copied == 1 and again.skipped == 6 and victim.read_bytes() == (a / "feature_cache" / "features" / "shard_1.npy").read_bytes()


def test_a_file_changed_after_sealing_is_refused_and_leaves_nothing_behind(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run, cache = make_run(a)
    seal(a, run, cache)
    f = a / "rhan_runs" / "rhan-t" / "stages" / "S1_semantic_perception" / "head.pt"
    f.write_bytes(bytes(4096))                                                          # same size, different content: only the hash can tell
    with pytest.raises(StateError, match="does not match the sealed hash"):
        restore(a, b)
    assert not (b / "rhan_runs" / "rhan-t" / "stages" / "S1_semantic_perception" / "head.pt").exists()
    assert not [p for p in b.rglob("*") if ".restore" in p.name], "a half-copied temporary file was left behind"


def test_an_incomplete_attached_output_is_refused_before_anything_is_copied(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run, cache = make_run(a)
    seal(a, run, cache)
    (cache / "features" / "shard_2.npy").unlink()
    (cache / "features" / "shard_0.npy").write_bytes(b"short")
    with pytest.raises(StateError, match=r"1 file\(s\) missing.*1 with the wrong size"):
        restore(a, b)
    assert not b.exists() or not any(b.rglob("*")), "nothing may be copied from an incomplete source"


def test_an_edited_state_file_is_detected_by_its_own_digest(tmp_path):
    a = tmp_path / "a"
    run, cache = make_run(a)
    p = seal(a, run, cache).state_file
    st = json.loads(p.read_text())
    st["files"][0]["sha256"] = "0" * 64                                                 # make the state agree with a tampered file
    p.write_text(json.dumps(st))
    with pytest.raises(StateError, match="edited after it was written"):
        load_state(p)
    with pytest.raises(StateError, match="edited"):
        restore(a, tmp_path / "b")
    p.write_text("not json")
    with pytest.raises(StateError, match="unreadable"):
        load_state(p)
    p.write_text(json.dumps({"format": "other/9"}))
    with pytest.raises(StateError, match="not a rhan-state/1"):
        load_state(p)


def test_a_different_experiment_in_the_destination_is_refused_but_the_same_one_is_continued(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run, cache = make_run(a)
    seal(a, run, cache)
    make_run(b, config_hash="OTHER")                                                    # b already holds a different experiment under the same run directory
    with pytest.raises(ResumeError, match="different experiment"):
        restore(a, b)
    c = tmp_path / "c"
    make_run(c, seed=8)
    with pytest.raises(ResumeError, match="different experiment"):                      # same config, different seed: also a different run
        restore(a, c)
    d = tmp_path / "d"
    make_run(d)                                                                         # the same experiment partially present: restoring completes it
    assert restore(a, d).run_name == "rhan-t"


def test_seal_requires_a_started_run_and_paths_inside_the_base(tmp_path):
    base = tmp_path / "w"
    (base / "rhan_runs" / "x").mkdir(parents=True)
    with pytest.raises(StateError, match="no readable RUN.json"):
        seal(base, base / "rhan_runs" / "x")
    run, _ = make_run(base, cache=False)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with pytest.raises(StateError, match="not inside the base"):
        seal(base, run, outside)
    (run / "RUN.json").write_text(json.dumps({"name": "n"}))
    with pytest.raises(StateError, match="no run identity"):
        seal(base, run)


def test_symlinks_and_the_state_directory_are_never_listed(tmp_path):
    a = tmp_path / "a"
    run, cache = make_run(a)
    secret = tmp_path / "outside.txt"
    secret.write_text("not part of the run")
    os.symlink(secret, run / "link.txt")
    os.symlink(tmp_path, run / "dirlink")
    seal(a, run, cache)
    seal(a, run, cache)                                                                 # sealing again must not list the state file of the first seal
    paths = {e["path"] for e in load_state(state_path(a, "rhan-t"))["files"]}
    assert not any("link" in p or p.startswith(STATE_DIR + "/") for p in paths) and len(paths) == 7


def test_overlapping_roots_list_each_file_once_and_never_the_state_directory(tmp_path):
    a = tmp_path / "a"
    run, cache = make_run(a)
    first = seal(a, run, cache)
    again = seal(a, run, a)                                                               # the cache IS the base: it contains the run, the cache and the first state file
    assert first.n_files == 7 and again.n_files == 7
    paths = [e["path"] for e in load_state(again.state_file)["files"]]
    assert len(paths) == len(set(paths)) and not any(p.startswith(STATE_DIR + "/") for p in paths)
    nested = a / "rhan_runs" / "rhan-t" / "inner_cache"
    nested.mkdir()
    (nested / "x.npy").write_bytes(b"abc")
    assert seal(a, run, nested).n_files == 5                                              # a cache inside the run dir: its file is counted once


def test_over_the_cap_only_regenerable_files_are_removed_and_never_anything_a_manifest_names(tmp_path):
    a = tmp_path / "a"
    run, cache = make_run(a, cache=False)
    (run / "export" / "bundle").mkdir(parents=True)
    (run / "export" / "bundle" / "big.bin").write_bytes(bytes(300_000))
    (run / "stages" / "S1_semantic_perception" / "__pycache__").mkdir()
    (run / "stages" / "S1_semantic_perception" / "__pycache__" / "x.pyc").write_bytes(b"x" * 100)
    (run / "stages" / "S1_semantic_perception" / ".head.pt.tmp123").write_bytes(b"x" * 100)
    cap = 200_000 / 2 ** 30                                                             # 200 kB: the export bundle (300 kB) must go, the checkpoint (4 kB) must stay
    rep = seal(a, run, cap_gib=cap)
    assert not (run / "export" / "bundle" / "big.bin").exists()
    assert (run / "stages" / "S1_semantic_perception" / "head.pt").exists()
    assert {r.split("/")[-1] for r in rep.removed} == {"big.bin", "x.pyc", ".head.pt.tmp123"}
    assert all("export" not in e["path"] for e in load_state(rep.state_file)["files"])


def test_still_over_the_cap_after_cleaning_raises_and_writes_no_state(tmp_path):
    a = tmp_path / "a"
    run, cache = make_run(a)
    (run / "stages" / "S1_semantic_perception" / "huge.pt").write_bytes(bytes(400_000))
    with pytest.raises(StorageCapExceeded, match="largest directories") as ei:
        seal(a, run, cache, cap_gib=100_000 / 2 ** 30)
    assert "Nothing a manifest references is removed" in str(ei.value)
    assert (run / "stages" / "S1_semantic_perception" / "huge.pt").exists() and not state_path(a, "rhan-t").exists()


def test_remove_regenerable_can_be_switched_off(tmp_path):
    a = tmp_path / "a"
    run, _ = make_run(a, cache=False)
    (run / "export").mkdir()
    (run / "export" / "f.bin").write_bytes(bytes(50_000))
    with pytest.raises(StorageCapExceeded):
        seal(a, run, cap_gib=10_000 / 2 ** 30, remove_regenerable=False)
    assert (run / "export" / "f.bin").exists()


def test_find_states_searches_nested_attachments_newest_first_and_lists_bad_ones_with_the_reason(tmp_path):
    inp = tmp_path / "input"
    for sub, name in (("nb-output-v1", "old"), ("deep/er/nb-output-v2", "new")):
        base = inp / sub
        run, cache = make_run(base, name=name)
        seal(base, run, cache, session_index=1 if name == "old" else 2)
    st = json.loads(state_path(inp / "deep/er/nb-output-v2", "new").read_text())
    st["created_at"] = "2099-01-01T00:00:00Z"
    st["state_digest"] = __import__("rhan.kaggle.checkpoint_manager", fromlist=["_digest"])._digest(st)
    state_path(inp / "deep/er/nb-output-v2", "new").write_text(json.dumps(st))
    bad = inp / "broken" / STATE_DIR
    bad.mkdir(parents=True)
    (bad / "r.json").write_text("{")
    too_deep = inp / "a" / "b" / "c" / "d" / "e" / STATE_DIR
    too_deep.mkdir(parents=True)
    (too_deep / "z.json").write_text("{}")
    found = find_states(inp)
    assert [(c.run_name, c.valid) for c in found] == [("new", True), ("old", True), ("r", False)]
    assert found[0].base == inp / "deep/er/nb-output-v2" and found[0].session_index == 2
    assert "unreadable" in found[2].problem
    assert find_states(tmp_path / "nothing") == []


def test_verify_state_reports_missing_wrong_size_and_changed_files(tmp_path):
    a = tmp_path / "a"
    run, cache = make_run(a)
    seal(a, run, cache)
    st = load_state(state_path(a, "rhan-t"))
    assert verify_state(a, st)["ok"]
    (cache / "features" / "shard_0.npy").unlink()
    (cache / "features" / "shard_1.npy").write_bytes(b"x")
    (run / "stages" / "S1_semantic_perception" / "head.pt").write_bytes(bytes(4096))
    res = verify_state(a, st)
    assert not res["ok"] and res["missing"] == ["feature_cache/features/shard_0.npy"] and res["wrong_size"] == ["feature_cache/features/shard_1.npy"]
    assert res["mismatched"] == ["rhan_runs/rhan-t/stages/S1_semantic_perception/head.pt"]
    assert verify_state(a, st, check_hashes=False)["mismatched"] == []                  # the cheap check does not hash


def test_restore_needs_a_name_when_the_output_holds_several_runs_or_none(tmp_path):
    a = tmp_path / "a"
    with pytest.raises(StateError, match="holds no sealed run"):
        restore(a, tmp_path / "b")
    for n in ("one", "two"):
        run, _ = make_run(a, name=n, cache=False)
        seal(a, run)
    with pytest.raises(StateError, match=r"2 sealed run\(s\).*pass the run name"):
        restore(a, tmp_path / "b")
    assert restore(a, tmp_path / "b", "two").run_name == "two"


def test_run_names_become_safe_file_stems_but_stay_intact_in_the_identity(tmp_path):
    assert safe_name("a/b") == "a_b" and safe_name("my run") == "my_run" and safe_name("") == "run" and safe_name("..") == "run" and safe_name("ok-1.2_x") == "ok-1.2_x"
    a = tmp_path / "a"
    run = a / "rhan_runs" / "odd"
    (run / "stages").mkdir(parents=True)
    (run / "RUN.json").write_text(json.dumps({"name": "odd name/with slash", "config_hash": "h", "seed": 1}))
    rep = seal(a, run)
    assert rep.state_file.parent == a / STATE_DIR and rep.state_file.name == "odd_name_with_slash.json"
    assert load_state(rep.state_file)["identity"]["name"] == "odd name/with slash"
    assert restore(a, tmp_path / "b", "odd name/with slash").run_dir == tmp_path / "b" / "rhan_runs" / "odd"             # looked up by the same sanitising


# ---------------------------------------------------------------------------------------------------------------------- session budget and record
def test_budget_precedence_argument_then_environment_then_config_then_default():
    class Cfg:
        max_session_seconds = 3 * 3600.0
        session_safety_s = 600.0
    assert resolve_budget(None, None, None, {}) == (DEFAULT_HOURS * 3600, 1200.0)
    assert resolve_budget(None, None, Cfg(), {}) == (3 * 3600.0, 600.0)
    assert resolve_budget(None, None, Cfg(), {ENV_HOURS: "2"}) == (2 * 3600.0, 600.0)
    assert resolve_budget(1.5, 5, Cfg(), {ENV_HOURS: "2"}) == (1.5 * 3600.0, 300.0)


@pytest.mark.parametrize("hours,safety,env,msg", [(0, None, {}, "positive"), (-1, None, {}, "positive"), (float("nan"), None, {}, "positive"),
                                                  (float("inf"), None, {}, "positive"), (None, None, {ENV_HOURS: "five"}, "not a number"),
                                                  (1.0, 60, {}, "leaves no working time"), (1.0, 70, {}, "leaves no working time"), (1.0, -1, {}, r">= 0"),
                                                  (None, 400, {ENV_HOURS: "0.1"}, "leaves no working time")])
def test_an_unusable_budget_is_a_configuration_error_not_a_zero_length_session(hours, safety, env, msg):
    with pytest.raises(ConfigError, match=msg):
        resolve_budget(hours, safety, None, env)


def test_every_session_leaves_a_begin_and_an_end_record(tmp_path):
    run = tmp_path / "run"
    with KaggleSession(run, hours=1, safety_minutes=1, install_signals=False) as ks:
        assert ks.index == 1 and ks.manager.max_seconds == 3600 and ks.manager.safety_margin_s == 60
        ks.finish(75, "paused for the test")
    with KaggleSession(run, hours=2, install_signals=False) as ks2:
        assert ks2.index == 2
    recs = read_sessions(run)
    assert [(r["event"], r["session"]) for r in recs] == [("begin", 1), ("end", 1), ("begin", 2), ("end", 2)]
    assert recs[1]["exit_code"] == 75 and recs[1]["note"] == "paused for the test" and recs[3]["exit_code"] == 0 and recs[0]["budget_s"] == 3600
    assert n_sessions(run) == 2
    md = write_session_summary(run).read_text()
    assert "| 1 | 1.00 |" in md and "| 2 | 2.00 |" in md and "75" in md


def test_an_exception_or_interrupt_is_recorded_with_its_exit_code_and_still_propagates(tmp_path):
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="boom"):
        with KaggleSession(run, hours=1, install_signals=False):
            raise RuntimeError("boom")
    with pytest.raises(KeyboardInterrupt):
        with KaggleSession(run, hours=1, install_signals=False):
            raise KeyboardInterrupt
    ends = [r for r in read_sessions(run) if r["event"] == "end"]
    assert [e["exit_code"] for e in ends] == [1, 130] and "RuntimeError: boom" in ends[0]["reason"]


def test_a_session_killed_hard_shows_up_as_a_begin_without_an_end(tmp_path):
    run = tmp_path / "run"
    with KaggleSession(run, hours=1, install_signals=False):
        pass
    with open(run / SESSIONS_FILE, "a") as f:
        f.write(json.dumps({"event": "begin", "session": 2, "at": 0, "budget_s": 3600.0, "safety_s": 60.0, "pid": 1}) + "\n" + '{"event": "en')    # killed mid-write
    assert [r["event"] for r in read_sessions(run)] == ["begin", "end", "begin"]       # the torn last line is ignored
    assert n_sessions(run) == 2
    assert "no end record" in write_session_summary(run).read_text()
    (run / SESSIONS_FILE).write_text('{"event": "begin"}\nnot json\n{"event": "end"}\n')
    with pytest.raises(ConfigError, match="line 2.*edited"):                            # damage in the middle is not a crash artefact
        read_sessions(run)


def test_signal_handlers_are_installed_for_the_session_and_restored_after(tmp_path):
    import signal
    before = signal.getsignal(signal.SIGTERM)
    with KaggleSession(tmp_path / "run", hours=1) as ks:
        assert signal.getsignal(signal.SIGTERM) != before
        signal.raise_signal(signal.SIGTERM)                                             # what Kaggle sends when a session is stopped
        assert ks.manager.should_stop() and ks.manager.reason == f"signal {int(signal.SIGTERM)}"
    assert signal.getsignal(signal.SIGTERM) == before

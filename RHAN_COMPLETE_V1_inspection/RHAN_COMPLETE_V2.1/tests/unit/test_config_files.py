"""The shipped YAML configurations (``configs/``): every file loads on its own, means what its comments say, and cannot hide a mistake a hand-edited YAML
usually hides (a duplicate key, ``1e-3`` read as text, a quoted-or-not ``off``).

Two flavours of every subsystem exist: ``smoke_cpu.yaml`` (the synthetic fixture: mechanics, seconds on a CPU, no scientific weight) and
``kaggle_t4x2.yaml`` (real data and the pinned frozen encoder on 2 x Tesla T4 in 5 h sessions that stop cleanly and resume).  The Kaggle files can only be
LOADED here (there is no CO3D and no T4), and loading is what is asserted: that they are consistent and complete, not that they have run.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest
import yaml

from rhan.core.config import RUNTIME_FIELDS
from rhan.core.errors import ConfigError
from rhan.orchestration.cli import apply_overrides
from rhan.orchestration.configs import STAGE_CONFIGS, TRAIN_DICT_FIELDS, RunConfig
from rhan.training.trainer import TrainConfig

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
ALL = sorted(CONFIGS.rglob("*.yaml"))
SMOKE = [p for p in ALL if p.name == "smoke_cpu.yaml"]
KAGGLE = [p for p in ALL if p.name == "kaggle_t4x2.yaml"]
SUBSYSTEMS = {"perception": {"S1"}, "object_representation": {"S2"}, "reliability": {"S3"}, "evidence_integration": {"S4"}, "world_model": {"S5", "S6"},
              "active_perception": {"S7"}, "controller": {"S8"}, "cee": {"S9"}}


def rel(p: Path) -> str:
    return str(p.relative_to(CONFIGS))


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a mapping with the same key twice (PyYAML keeps the last one without a word)."""


def _no_duplicates(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


def raw(p: Path) -> Dict[str, Any]:
    return yaml.load(p.read_text(), Loader=_StrictLoader)


def walk(obj: Any, path: Tuple[str, ...] = ()) -> Iterator[Tuple[Tuple[str, ...], Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))
    else:
        yield path, obj


def train_dicts(cfg: RunConfig) -> List[Tuple[str, str, Dict[str, Any]]]:
    out = []
    for sid, stage in cfg.stages.items():
        for name in TRAIN_DICT_FIELDS:
            if isinstance(stage.get(name), dict):
                out.append((sid, name, stage[name]))
    return out


# ------------------------------------------------------------------------------------------------------------------ the tree
def test_the_tree_is_the_documented_one():
    dirs = {p.parent.name for p in ALL}
    assert dirs == {"_base", "integrated", *SUBSYSTEMS}, "every subsystem has a directory, plus _base and integrated"
    for d in dirs:
        assert sorted(p.name for p in (CONFIGS / d).glob("*.yaml")) == ["kaggle_t4x2.yaml", "smoke_cpu.yaml"], f"{d}: exactly the two flavours"
    readme = (CONFIGS / "README.md").read_text()
    for d in dirs:
        assert f"`{d}/`" in readme, f"configs/README.md must describe {d}/"
    assert len(ALL) == 20


@pytest.mark.parametrize("path", ALL, ids=rel)
def test_a_file_has_no_duplicate_keys_and_no_text_where_a_number_was_meant(path):
    d = raw(path)                                                                          # raises on a duplicate key
    assert isinstance(d, dict)
    for where, v in walk(d):
        if isinstance(v, str):
            assert not re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+", v.strip()), f"{rel(path)}: {'.'.join(where)} = {v!r} is TEXT (PyYAML needs 1.0e-3 or 0.001)"
    text = path.read_text()
    assert not re.search(r"^\s*[A-Za-z_]+:\s+(on|off|yes|no|y|n)\s*(#.*)?$", text, re.I | re.M), f"{rel(path)}: a bare YAML-1.1 boolean word: quote it or write true/false"
    assert "\t" not in text


@pytest.mark.parametrize("path", ALL, ids=rel)
def test_a_file_says_what_it_is_and_sets_no_gate_threshold(path):
    assert path.read_text().lstrip().startswith("#"), "every file opens with a comment saying what it holds"
    for where, _ in walk(raw(path)):
        assert not re.search(r"(^|_)(gate|threshold|pass|tau)(_|$)", where[-1], re.I), \
            f"{rel(path)}: {'.'.join(where)}: thresholds do not exist until they are derived on DEV data or preregistered and frozen with `validate --specs`"


# ------------------------------------------------------------------------------------------------------------------ loading
@pytest.mark.parametrize("path", ALL, ids=rel)
def test_every_file_loads_on_its_own_and_validates_eagerly(path):
    cfg = RunConfig.from_file(path)
    for sid in STAGE_CONFIGS:
        cfg.stage_config(sid)                                                              # every stage config constructs, with defaults for what the file omits
    assert cfg.identity_hash() == RunConfig.from_file(path).identity_hash(), "the experiment identity is a function of the file alone"
    assert set(cfg.stages) <= set(STAGE_CONFIGS)


@pytest.mark.parametrize("flavour", ["smoke_cpu", "kaggle_t4x2"])
def test_the_flavours_differ_in_identity_and_each_subsystem_defines_its_own_stages(flavour):
    cfgs = {d: RunConfig.from_file(CONFIGS / d / f"{flavour}.yaml") for d in ("_base", "integrated", *SUBSYSTEMS)}
    for d, stages in SUBSYSTEMS.items():
        assert set(cfgs[d].stages) == stages, f"{d}/{flavour}.yaml defines {sorted(cfgs[d].stages)}, documented as {sorted(stages)}"
    assert set(cfgs["_base"].stages) == set()
    full = cfgs["integrated"]
    assert set(full.stages) == set().union(*SUBSYSTEMS.values()), "the integrated file configures S1-S9"
    for d, stages in SUBSYSTEMS.items():
        for sid in stages:
            sub = {k: v for k, v in cfgs[d].stages[sid].items()}
            got = full.stages[sid]
            assert all(got[k] == v for k, v in sub.items() if sid != "S9"), f"{flavour}: integrated {sid} must carry every {d} setting unchanged"
    assert cfgs["integrated"].stages["S9"]["cee_runs"] == cfgs["cee"].stages["S9"]["cee_runs"], "S9's W7 part comes from cee/"
    assert full.data == cfgs["_base"].data, "one data block for the whole run"


def test_smoke_and_kaggle_are_different_experiments():
    s, k = RunConfig.from_file(CONFIGS / "integrated" / "smoke_cpu.yaml"), RunConfig.from_file(CONFIGS / "integrated" / "kaggle_t4x2.yaml")
    assert s.identity_hash() != k.identity_hash() and s.name != k.name and s.data["scope"] == "smoke" and k.data["scope"] == "development"


@pytest.mark.parametrize("path", [p for p in ALL if p.parent.name != "_base"], ids=rel)
def test_a_subsystem_file_includes_the_base_of_its_own_flavour(path):
    inc = raw(path).get("include") or []
    flavour = path.name
    assert inc and all((path.parent / i).resolve().exists() for i in inc), f"{rel(path)}: every include must exist"
    if path.parent.name != "integrated":
        assert [Path(i).as_posix() for i in inc] == [f"../_base/{flavour}"]
    else:
        assert sorted(Path(i).parts[1] for i in inc) == sorted(SUBSYSTEMS) and all(Path(i).name == flavour for i in inc), "integrated includes the eight subsystem files of its flavour"


# ------------------------------------------------------------------------------------------------------------------ the smoke flavour
@pytest.mark.parametrize("path", SMOKE, ids=rel)
def test_a_smoke_file_is_the_synthetic_cpu_fixture(path):
    cfg = RunConfig.from_file(path)
    assert cfg.data["kind"] == "synthetic" and cfg.data["scope"] == "smoke"
    assert cfg.max_session_seconds is None, "no session limit: the fixture is seconds long"
    assert not any("/kaggle" in str(v) for _, v in walk(raw(path))), "no Kaggle path in a CPU fixture"
    for sid, name, d in train_dicts(cfg):
        tc = TrainConfig.from_dict(d)
        assert tc.max_steps <= 3000, f"{sid}.{name}: {tc.max_steps} steps is not a CPU smoke test"
        assert tc.ddp in ("auto", "off") and tc.amp is False, f"{sid}.{name}: a CPU fixture does not use DDP or AMP"
    assert cfg.stage_config("S9").n_boot <= 1000 if "S9" in cfg.stages else True


# ------------------------------------------------------------------------------------------------------------------ the Kaggle flavour
@pytest.mark.parametrize("path", KAGGLE, ids=rel)
def test_a_kaggle_file_is_the_t4x2_development_configuration(path):
    cfg = RunConfig.from_file(path)
    assert cfg.data["kind"] == "co3d" and cfg.data["scope"] == "development"
    assert cfg.max_session_seconds == 18000 and cfg.session_safety_s == 1200, "5 h sessions with a 20 min reserve for the last checkpoint and the export"
    assert cfg.max_session_seconds - cfg.session_safety_s >= 4 * 3600, "most of the session is usable"
    assert cfg.data["num_gpus"] == 2 and cfg.data["device"] == "auto"
    assert cfg.data["data_root"].startswith("/kaggle/input/") and "REPLACE-WITH" in cfg.data["data_root"], "the dataset is the user's to attach: a placeholder, never a guess"
    assert cfg.data["encoder_weights_file"].startswith("/kaggle/input/") and "REPLACE-WITH" in cfg.data["encoder_weights_file"]
    assert cfg.data["encoder_weights_sha256"] == "", "no invented hash: the user pins the weights they attached (blocker B-005)"
    assert cfg.data["cache_root"].startswith("/kaggle/working/"), "the feature cache is written where it is kept and exported from"
    assert cfg.data["encoder"] == "dinov2-b14" and cfg.data["encoder_dim"] == 768 and cfg.data["encoder_image_size"] % 14 == 0
    assert abs(sum(cfg.data[f"frac_{r}"] for r in ("train", "dev", "calib", "test")) - 1.0) < 1e-9
    assert cfg.data["frac_test"] > 0, "a sealed TEST partition exists"


@pytest.mark.parametrize("path", KAGGLE, ids=rel)
def test_a_kaggle_training_block_is_sized_for_its_model_and_checkpoints_often(path):
    """Small heads on cached 768-d features run in one process in fp32 (two processes would not pay for themselves, and fp16 buys nothing at that size); the world
    models (S5, S6) are the ones that use both T4s through the controller's own launcher (``spawn``) and fp16 with loss scaling.  Every block checkpoints often."""
    cfg = RunConfig.from_file(path)
    dicts = train_dicts(cfg)
    if path.parent.name in ("active_perception", "cee", "controller", "evidence_integration", "_base"):         # closed-form fits and replays: no optimizer
        assert dicts == []
        return
    assert dicts, f"{rel(path)} configures training but has no train block"
    for sid, name, d in dicts:
        tc = TrainConfig.from_dict(d)
        where = f"{rel(path)}: {sid}.{name}"
        assert isinstance(d["ddp"], str), f"{where}: a string, so YAML cannot turn it into a boolean"
        if sid in ("S5", "S6"):
            assert tc.ddp == "spawn" and tc.ddp_procs == 2 and tc.amp is True, f"{where}: both T4s, started by the controller (not torchrun), fp16 + loss scaling"
        else:
            assert tc.ddp == "off" and tc.amp is False, f"{where}: a head on cached features is trained in one process in fp32"
        assert 0 < tc.checkpoint_every_steps and tc.max_steps >= 10 * tc.checkpoint_every_steps, f"{where}: at least ten checkpoints per training stage: little is lost at a 5 h stop"
        assert 0 <= tc.warmup_steps < tc.max_steps


def test_the_world_model_stages_name_their_data_honestly():
    cfg = RunConfig.from_file(CONFIGS / "integrated" / "kaggle_t4x2.yaml")
    text = (CONFIGS / "world_model" / "kaggle_t4x2.yaml").read_text()
    assert "SIMULATOR" in text and "B-006" in text, "S6 trains on the simulator only (no action-labelled real data): the file says so"
    assert cfg.stage_config("S5").feature_from == "S2" and cfg.stage_config("S7").feature_from == "S2", "the world model and the planner use the head's feature space"


# ------------------------------------------------------------------------------------------------------------------ identity and overrides
def test_runtime_settings_do_not_change_the_experiment_but_science_settings_do():
    path = CONFIGS / "integrated" / "kaggle_t4x2.yaml"
    base = RunConfig.from_file(path)
    d = base.to_dict()
    d["max_session_seconds"] = 3600.0
    d["session_safety_s"] = 60.0
    d["data"] = dict(d["data"], device="cpu", num_gpus=1, data_root="/elsewhere/co3d", cache_root="/elsewhere/cache")
    d["stages"] = {k: dict(v) for k, v in d["stages"].items()}
    d["stages"]["S5"] = dict(d["stages"]["S5"], train=dict(d["stages"]["S5"]["train"], checkpoint_every_steps=50, log_every_steps=5))
    same = RunConfig.from_dict(d)
    assert same.identity_hash() == base.identity_hash(), "where it runs and how often it checkpoints is not what experiment it is"
    assert {"max_session_seconds", "session_safety_s", "device", "num_gpus", "data_root", "cache_root", "checkpoint_every_steps"} <= RUNTIME_FIELDS
    for edit in (("stages", "S5", "train", "max_steps", 5999), ("stages", "S5", "history", 5), ("data", "split_salt", "other"), ("seed", None, None, None, 18)):
        e = RunConfig.from_dict(_edited(base.to_dict(), edit))
        assert e.identity_hash() != base.identity_hash(), f"{edit}: changing the science changes the experiment"


def _edited(d, edit):
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()}
    if edit[0] == "seed":
        d["seed"] = edit[-1]
    elif edit[0] == "data":
        d["data"][edit[1]] = edit[2]
    else:
        d["stages"] = {k: dict(v) for k, v in d["stages"].items()}
        d["stages"][edit[1]] = dict(d["stages"][edit[1]])
        if edit[2] == "train":
            d["stages"][edit[1]]["train"] = dict(d["stages"][edit[1]]["train"], **{edit[3]: edit[4]})
        else:
            d["stages"][edit[1]][edit[2]] = edit[3]
    return d


def test_the_documented_command_line_overrides_work_on_the_kaggle_file():
    base = RunConfig.from_file(CONFIGS / "integrated" / "kaggle_t4x2.yaml").to_dict()
    over = apply_overrides(base, ["stages.S5.train.max_steps=8000", "data.num_gpus=1", 'stages.S5.train.ddp="off"', "data.encoder_weights_sha256=" + "ab" * 32])
    cfg = RunConfig.from_dict(over)
    assert cfg.stages["S5"]["train"]["max_steps"] == 8000 and cfg.data["num_gpus"] == 1
    assert cfg.stages["S5"]["train"]["ddp"] == "off" and isinstance(cfg.stages["S5"]["train"]["ddp"], str), "the quoted form keeps the STRING off (a bare off is the boolean false)"
    assert TrainConfig.from_dict(cfg.stages["S5"]["train"]).ddp == "off"
    assert cfg.data["encoder_weights_sha256"] == "ab" * 32


def test_a_bare_off_still_means_off():
    assert TrainConfig.from_dict({"ddp": False}).ddp == "off" and TrainConfig.from_dict({"ddp": True}).ddp == "on"
    assert yaml.safe_load("ddp: off") == {"ddp": False}, "the YAML 1.1 pitfall that the README warns about is real"


@pytest.mark.parametrize("bad", [("stages.S5.train.max_steps=lots", "max_steps"), ("stages.S5.train.max_stepz=10", "max_stepz"), ("stages.S5.d_model=1e-3", "d_model"),
                                 ("data.num_gpus=two", "num_gpus"), ("stages.S10.x=1", "OpenSetConfig"), ("stages.S99.x=1", "S99")])
def test_a_wrong_override_is_an_error_at_load_time_not_at_hour_four(bad):
    base = RunConfig.from_file(CONFIGS / "integrated" / "kaggle_t4x2.yaml").to_dict()
    with pytest.raises(ConfigError, match=bad[1]):
        RunConfig.from_dict(apply_overrides(base, [bad[0]]))

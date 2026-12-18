"""The twelve notebooks: structure, every command they show, and a real execution of every code cell on the smoke profile.

What is verified, and what is not.  Verified: the notebook files are exactly what ``scripts/make_notebooks.py`` generates; every code cell compiles; every command line
shown (in a "same step from a shell" block or built by a ``nb.cli`` call, for both profiles) is accepted by the real argument parser with exact flag names (argparse
alone would accept an abbreviation such as ``--run`` for ``--run-dir``); every file they point at exists; and the code cells of all twelve notebooks run to completion, in
order, in one process, on the smoke profile (00-02 from nothing, 03-11 against a finished smoke run, which they must not recompute).  Not verified here: Jupyter itself (cells are executed by a small in-process
executor; ``test_notebooks_kernel.py`` runs a subset in a real kernel when one is installed), and anything on a real Kaggle machine.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import io
import itertools
import re
import shlex
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

from pipeline_support import manifests

from rhan.kaggle import notebook_support as nbs
from rhan.kaggle.checkpoint_manager import STATE_DIR, load_state, verify_state
from rhan.orchestration.cli import build_parser

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"
sys.path.insert(0, str(ROOT / "scripts"))
import make_notebooks as MK  # noqa: E402  (the generator is a script, not a package)

NAMES = ["00_environment_preflight", "01_data_audit", "02_feature_extraction", "03_object_representation", "04_reliability", "05_evidence_integration",
         "06_world_model_passive", "07_world_model_action", "08_active_perception", "09_reasoning_controller", "10_causal_engine", "11_complete_system_evaluation"]
COMMANDS = {"preflight", "audit-data", "extract-features", "train", "resume", "status", "validate", "evaluate", "export", "verify-artifacts", "blockers"}


def load(name):
    return nbformat.read(NB_DIR / f"{name}.ipynb", as_version=4)


def cells(name, kind):
    return [c for c in load(name).cells if c.cell_type == kind]


def src(c):
    return "".join(c.source) if isinstance(c.source, list) else c.source


# ---------------------------------------------------------------------------------------------------------------------- structure
def test_the_twelve_notebooks_exist_and_are_valid_and_empty_of_outputs():
    assert sorted(p.stem for p in NB_DIR.glob("*.ipynb")) == NAMES
    for n in NAMES:
        nb = load(n)
        nbformat.validate(nb)
        assert nb.metadata.kernelspec.name == "python3"
        ids = [c["id"] for c in nb.cells]
        assert len(set(ids)) == len(ids) and all(i.startswith(n[:2] + "-") for i in ids), n
        for c in nb.cells:
            if c.cell_type == "code":
                assert c.outputs == [] and c.execution_count is None, f"{n} carries an execution result: a notebook in the repository must not hold stale outputs"


def test_the_notebooks_are_exactly_what_the_generator_produces(tmp_path, capsys):
    assert MK.main(["--check"]) == 0
    assert MK.main(["--out", str(tmp_path)]) == 0
    capsys.readouterr()
    for n in NAMES:
        assert (tmp_path / f"{n}.ipynb").read_text() == (NB_DIR / f"{n}.ipynb").read_text()
    (tmp_path / f"{NAMES[3]}.ipynb").write_text("{}")
    assert MK.main(["--check", "--out", str(tmp_path)]) == 1 and NAMES[3] in capsys.readouterr().err
    assert MK.main(["--check", "--out", str(tmp_path / "nowhere")]) == 1


@pytest.mark.parametrize("name", NAMES)
def test_every_notebook_has_the_same_skeleton_and_says_what_it_does_not_show(name):
    nb = load(name)
    first, last = nb.cells[0], nb.cells[-1]
    assert first.cell_type == "markdown" and src(first).startswith(f"# {name[:2]} · ")
    code_cells = cells(name, "code")
    assert src(code_cells[0]).count("PROFILE =") == 1 and "nb.restore_previous(ws)" in src(code_cells[0]), "the first code cell is the shared setup"
    assert src(code_cells[0]) == src(cells(NAMES[0], "code")[0]), "setup cells must be identical in every notebook"
    assert last.cell_type == "code" and "nb.hand_over(ws)" in src(last), "every notebook ends by handing the run over"
    assert any(src(c).startswith("### What this does not show") for c in cells(name, "markdown")), "limits must be stated beside the results"
    assert any("```bash" in src(c) for c in cells(name, "markdown")), "every notebook shows its command-line equivalent"


def test_every_code_cell_compiles():
    for n in NAMES:
        for c in cells(n, "code"):
            compile(src(c), f"{n}:{c['id']}", "exec")


def test_the_setup_cell_stops_clearly_when_the_repository_is_not_there(tmp_path):
    setup = src(cells(NAMES[0], "code")[0])
    r = subprocess.run([sys.executable, "-c", setup], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert r.returncode != 0 and "Attach the RHAN_COMPLETE_V2.1 directory" in r.stderr


# ---------------------------------------------------------------------------------------------------------------------- the commands they show
def sub_flags(command):
    parser = build_parser()
    sp = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return {s for a in sp.choices[command]._actions for s in a.option_strings if s.startswith("--")}


HELP_CACHE = {}


def script_flags(script):
    if script not in HELP_CACHE:
        r = subprocess.run([sys.executable, str(ROOT / script), "--help"], capture_output=True, text=True, timeout=120, cwd="/")
        assert r.returncode == 0, (script, r.stderr[-300:])
        HELP_CACHE[script] = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", r.stdout))
    return HELP_CACHE[script]


def shell_lines():
    for n in NAMES:
        for c in cells(n, "markdown"):
            m = re.search(r"```bash\n(.*?)```", src(c), re.S)
            if m:
                for line in m.group(1).strip().splitlines():
                    yield n, line


def test_every_shell_command_shown_is_accepted_by_the_real_parser_with_exact_flags():
    seen = set()
    for n, line in shell_lines():
        if "=" in line.split()[0] and not line.startswith("python"):
            continue                                                                         # RUN=... / CFG=...
        toks = shlex.split(line.replace("$RUN", "/r/run").replace("$CFG", "configs/integrated/kaggle_t4x2.yaml").replace("<bundle>", "b1"))
        assert toks[0] == "python", line
        if toks[1:3] == ["-m", "rhan.orchestration.cli"]:
            cmd, args = toks[3], toks[4:]
            assert cmd in COMMANDS, (n, line)
            flags = [t for t in args if t.startswith("--")]
            assert set(flags) <= sub_flags(cmd) | {"--help"}, (n, line, sorted(set(flags) - sub_flags(cmd)))
            build_parser().parse_args([cmd, *args])                                          # SystemExit on any error
            seen.add(("cli", cmd))
        else:
            script = toks[1]
            assert (ROOT / script).is_file(), (n, line)
            flags = {t for t in toks[2:] if t.startswith("--")}
            assert flags <= script_flags(script), (n, line, sorted(flags - script_flags(script)))
            seen.add(("script", script))
    assert {("cli", c) for c in ("preflight", "audit-data", "extract-features", "train", "validate", "evaluate", "export", "verify-artifacts", "blockers")} <= seen
    assert {("script", "kaggle/environment_check.py"), ("script", "kaggle/artifact_storage.py"), ("script", "examples/active_observation.py")} <= seen


def call_variants(call: ast.Call):
    """The constant string arguments of a ``nb.cli(ws, cmd, ...)`` call, once per branch of a conditional ``*(...)`` argument."""
    parts = []
    for a in call.args[2:]:                                                                  # args[0] is ws, args[1] the command
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            parts.append([[a.value]])
        elif isinstance(a, ast.Starred) and isinstance(a.value, ast.IfExp):
            parts.append([[x.value for x in b.elts if isinstance(x, ast.Constant)] for b in (a.value.body, a.value.orelse)])
        else:
            parts.append([[]])                                                               # a computed value (a path): not checked here, run for real below
    return [list(itertools.chain.from_iterable(v)) for v in itertools.product(*parts)]


def nb_cli_calls():
    for n in NAMES:
        for c in cells(n, "code"):
            for node in ast.walk(ast.parse(src(c))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "cli" and isinstance(node.func.value, ast.Name) and node.func.value.id == "nb":
                    yield n, node


@pytest.mark.parametrize("profile", ["smoke", "kaggle"])
def test_every_nb_cli_call_builds_a_command_the_real_parser_accepts(profile, tmp_path):
    ws = nbs.workspace(profile, base=tmp_path / "w", root=tmp_path / "kaggle", repo=ROOT, environ={})
    n_calls = 0
    for n, call in nb_cli_calls():
        cmd = call.args[1].value
        assert cmd in COMMANDS, (n, cmd)
        for extra in call_variants(call):
            argv = ws.command(cmd, *extra)
            assert argv[:3] == ["python", "-m", "rhan.orchestration.cli"]
            flags = [t for t in argv[4:] if t.startswith("--")]
            assert set(flags) <= sub_flags(cmd), (n, argv, sorted(set(flags) - sub_flags(cmd)))
            args = [t for t in argv[3:]]
            if cmd == "verify-artifacts":
                args += ["x"] if args[-1] == "--target" else []
            build_parser().parse_args(args)
            n_calls += 1
    assert n_calls == 7, "preflight (2 variants), audit-data, validate, evaluate, export, verify-artifacts"


def test_the_run_cells_cover_every_stage_once_and_build_valid_train_commands(tmp_path):
    from rhan.orchestration.context import STAGE_NAMES
    ws = nbs.workspace("kaggle", base=tmp_path / "w", root=tmp_path / "kaggle", repo=ROOT, environ={})
    upto = []
    for n in NAMES:
        for c in cells(n, "code"):
            for node in ast.walk(ast.parse(src(c))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_stages":
                    stage = node.args[1].value
                    assert stage in STAGE_NAMES, (n, stage)
                    upto.append(stage)
                    args = build_parser().parse_args(ws.command("train", "--upto", stage)[3:])
                    assert args.upto == stage and args.max_session_hours == 5.0, "a Kaggle run must carry the session budget into every stage"
    # notebook 03 runs S1 and S2 (``--upto S2`` runs S1 first); S9 is run by both the causal and the evaluation notebook
    assert upto == ["S0", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S9"] and set(upto) | {"S1"} == set(STAGE_NAMES)


def test_files_the_notebooks_point_at_exist():
    pat = re.compile(r"(?<![\w/.-])((?:examples|kaggle|configs|scripts|docs)/[\w./-]*\.(?:py|yaml|md))")
    found = set()
    for n in NAMES:
        for c in load(n).cells:
            found |= set(pat.findall(src(c)))
    assert {"examples/controlled_experiment.py", "kaggle/environment_check.py", "configs/integrated/kaggle_t4x2.yaml", "configs/integrated/smoke_cpu.yaml"} <= found | {"configs/integrated/smoke_cpu.yaml"}
    missing = sorted(f for f in found if not (ROOT / f).exists())
    assert not missing, missing


def test_no_notebook_can_take_a_sealed_test_look():
    """The sealed TEST partition is opened once per gate, by a person, with frozen specs.  A notebook is run casually and repeatedly: it must not even be able to ask."""
    for n in NAMES:                                                                          # code and shell commands; prose may explain the freeze procedure
        texts = [(c["id"], src(c)) for c in cells(n, "code")] + [(c["id"], m.group(1)) for c in cells(n, "markdown") for m in [re.search(r"```bash\n(.*?)```", src(c), re.S)] if m]
        for cid, text in texts:
            for needle in ("--partition test", "--confirm-single-look", "--specs", ".look(", "PartitionVault", '"test"'):
                assert needle not in text, (n, cid, needle)
    for n, call in nb_cli_calls():
        for extra in call_variants(call):
            assert "test" not in extra and "--specs" not in extra, (n, extra)


def test_no_notebook_reimplements_the_pipeline():
    """A cell is a call into tested code; a notebook that trained or measured something itself would have no test behind it."""
    banned = ("import torch", "from torch", "import numpy", "optimizer", ".backward(", "sklearn")
    for n in NAMES:
        for c in cells(n, "code"):
            for b in banned:
                assert b not in src(c), (n, c["id"], b)


# ---------------------------------------------------------------------------------------------------------------------- execution
def execute(name, ns, capsys):
    """Run the code cells of one notebook in ``ns`` (a shared namespace, as a kernel would), returning what they printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells(name, "code"):
            exec(compile(src(c), f"{name}:{c['id']}", "exec"), ns)                           # noqa: S102 - the repository's own notebooks
    return buf.getvalue()


@pytest.fixture
def nb_env(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("RHAN_SESSION_HOURS", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    base = tmp_path / "output"
    monkeypatch.setenv("RHAN_NB_BASE", str(base))
    return base


def test_notebooks_00_to_02_run_from_nothing(nb_env, capsys):
    ns = {}
    out0 = execute(NAMES[0], ns, capsys)
    assert ns["ws"].profile == "smoke" and ns["ws"].run_dir == nb_env / "rhan_runs" / "smoke"
    assert "no sealed earlier session for this run is attached" in out0 and ns["code"] == 0
    assert "B-001" in out0 and "exit code 0: done" in out0
    assert not (nb_env / "rhan_runs" / "smoke" / "RUN.json").exists(), "the preflight notebook must not start a run"

    out1 = execute(NAMES[1], {}, capsys)
    assert (nb_env / "rhan_runs" / "smoke" / "audit" / "preaudit.json").is_file() and "exit code 0" in out1 and "partition_hash" in out1

    ns2 = {}
    out2 = execute(NAMES[2], ns2, capsys)
    assert ns2["code"] == 0 and "== S0 " in out2 and "recorded output file(s)" in out2 and "Traceback" not in out2
    lay = nbs.manifest(ns2["ws"], "S0")
    assert lay["status"] == "DONE" and "sealed" in out2
    st = list((nb_env / STATE_DIR).glob("*.json"))
    assert len(st) == 1 and verify_state(nb_env, load_state(st[0]))["ok"], "the last cell must leave a verifiable hand-over state"
    assert load_state(st[0])["stages"]["S0"] == "DONE"


@pytest.fixture(scope="module")
def finished(smoke_run, tmp_path_factory):
    base = tmp_path_factory.mktemp("nb_finished") / "output"
    smoke_run.copy_to(base / "rhan_runs" / "smoke")
    return base, manifests(base / "rhan_runs" / "smoke")


EXPECT = {
    "03_object_representation": ("== S1 ", "== S2 "), "04_reliability": ("== S3 ",), "05_evidence_integration": ("== S4 ",), "06_world_model_passive": ("== S5 ",),
    "07_world_model_action": ("== S6 ",), "08_active_perception": ("== S7 ",), "09_reasoning_controller": ("== S8 ",),
    "10_causal_engine": ("hypotheses:", "== S9 ", "S9 metrics.causal"),
    "11_complete_system_evaluation": ("== S9 ", "verify bundle", ": OK ", "export bundle:", "gate "),
}


@pytest.mark.parametrize("name", NAMES[3:])
def test_notebooks_03_to_11_run_on_a_finished_run_without_recomputing_it(name, finished, monkeypatch, capsys):
    base, before = finished
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("RHAN_NB_BASE", str(base))
    ns = {}
    out = execute(name, ns, capsys)
    assert "Traceback" not in out, out[-1500:]
    for needle in EXPECT[name]:
        assert needle in out, (name, needle, out[-1200:])
    assert ns["code"] == 0
    assert manifests(base / "rhan_runs" / "smoke") == before, f"{name} changed a finished stage: a notebook may run stages only when they are not DONE"
    state = next((base / STATE_DIR).glob("*.json"))
    assert verify_state(base, load_state(state))["ok"]
    ledger = base / "rhan_runs" / "smoke" / "vault" / "ledger.jsonl"
    assert "gate_look" not in (ledger.read_text() if ledger.exists() else ""), "no notebook may take a sealed-test look"
    if name == NAMES[11]:
        run = base / "rhan_runs" / "smoke"
        assert list((run / "gates").glob("*")) and list((run / "evaluation" / "notebook-dev").glob("*")), "validate and evaluate must have written their reports"
        bundles = [b for b in (run / "export").iterdir() if b.is_dir()]
        assert len(bundles) == 1 and (bundles[0] / "MANIFEST.sha256").is_file() and list((run / "export").glob("*.tar.gz"))
        assert "dry run (nothing contacted):" in out and "would be uploaded" in out, "the dry-run publish must report what it would do"


NEGATIONS = re.compile(r"\b(no|not|nothing|never|none|without|cannot|neither|un\w+|stand-in|BLOCKED)\b", re.I)


def test_notebook_prose_never_claims_validation_without_saying_it_is_missing():
    """A validation word (validated, calibrated, proven, state of the art) is allowed in notebook prose only where a negation comes BEFORE it in the same line
    ("nothing is called calibrated", "not validated"); "a validated score, never mixed up with ..." is a claim and fails."""
    from pipeline_support import _VALIDATION_WORDS
    bad = []
    for n in NAMES:
        for c in cells(n, "markdown"):
            for line in src(c).splitlines():
                for m in _VALIDATION_WORDS.finditer(line):
                    if not NEGATIONS.search(line[max(0, m.start() - 110):m.start()]):
                        bad.append((n, line.strip()[:120]))
    assert not bad, bad


def test_a_notebook_that_is_run_before_its_inputs_exist_says_what_to_do(nb_env, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    ns = {}
    exec(compile(src(cells(NAMES[5], "code")[0]), "setup", "exec"), ns)                      # setup only: no run exists
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert nbs.require(ns["ws"], "S4") is False
        nbs.show_manifest(ns["ws"], "S4")
        nbs.outputs(ns["ws"], "S4")
        nbs.show_json(nb_env / "nope.json")
        assert nbs.hand_over(ns["ws"]) is None
    text = buf.getvalue()
    assert "no run at" in text and "no manifest yet" in text and "does not exist" in text and "no run to hand over" in text

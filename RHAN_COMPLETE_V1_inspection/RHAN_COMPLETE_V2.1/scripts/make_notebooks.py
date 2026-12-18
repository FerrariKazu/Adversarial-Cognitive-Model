#!/usr/bin/env python3
"""Generate the twelve notebooks in ``notebooks/`` (``--check`` verifies the committed files are exactly what this script produces).

The notebooks are generated, not hand-edited: they are thin (every cell is a call into ``rhan.kaggle.notebook_support``, which is tested code, plus prose),
and generating them keeps the twelve consistent and lets a test check every command they show against the real argument parser.

    python scripts/make_notebooks.py            # write notebooks/*.ipynb
    python scripts/make_notebooks.py --check    # exit 1 if a notebook differs from what would be generated
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

CFG = "configs/integrated/kaggle_t4x2.yaml"
RUN = "/kaggle/working/rhan_runs/rhan-kaggle"

SETUP = '''# ---- settings ---------------------------------------------------------------------------------------------------------------------------------------
PROFILE = "smoke"            # "smoke": synthetic fixture on a CPU, minutes, NO scientific weight.   "kaggle": your real data on 2 x T4 (needs the three values below)
RUN_NAME = None              # default "smoke" / "rhan-kaggle".  Use the SAME name in every notebook: the notebooks are the stages of one run.
DATA_ROOT = None             # kaggle profile: the attached image dataset, e.g. "/kaggle/input/co3d-subset"          (never downloaded by this code)
ENCODER_WEIGHTS = None       # kaggle profile: the frozen DINOv2 ViT-B/14 weights file you attached                  (never downloaded by this code)
ENCODER_WEIGHTS_SHA256 = None  # kaggle profile: `sha256sum` of that file; it pins the encoder (blocker B-005 until you supply it)
SESSION_HOURS = None         # kaggle profile: default 5.  Stages stop cleanly with a checkpoint 20 minutes before this.
# ----------------------------------------------------------------------------------------------------------------------------------------------------------
import sys
from pathlib import Path
for _p in [Path.cwd(), *Path.cwd().parents, Path("/kaggle/working/RHAN_COMPLETE_V2.1"), *sorted(Path("/kaggle/input").glob("*/RHAN_COMPLETE_V2.1")), *sorted(Path("/kaggle/input").glob("*"))]:
    if (_p / "rhan" / "__init__.py").is_file():
        sys.path.insert(0, str(_p))
        break
else:
    raise SystemExit("Attach the RHAN_COMPLETE_V2.1 directory as a Kaggle dataset (or cd into it) so that `rhan` can be imported.")
from rhan.kaggle import notebook_support as nb

ws = nb.workspace(PROFILE, RUN_NAME, data_root=DATA_ROOT, encoder_weights_file=ENCODER_WEIGHTS, encoder_weights_sha256=ENCODER_WEIGHTS_SHA256, session_hours=SESSION_HOURS)
print(f"profile {ws.profile}: config {ws.config.name}, run directory {ws.run_dir}")
nb.restore_previous(ws)      # a new Kaggle session starts empty: bring back the run an earlier session handed over (does nothing in a first session)
print(nb.status(ws))'''

HANDOVER = '''# Last cell of every session: write the hand-over state (nothing is copied).  Then Save Version; in the next session attach this notebook's OUTPUT as an input and run the
# first cell again: it restores the run, verified, and the stage continues from its last checkpoint.
nb.hand_over(ws)'''


def md(*lines: str):
    return new_markdown_cell("\n".join(lines))


def code(src: str):
    return new_code_cell(src)


def cli_block(*commands: str):
    body = "\n".join(commands)
    return md("**The same step from a shell** (this is exactly what the cell above runs):", "", "```bash", f"RUN={RUN}", f"CFG={CFG}", body, "```")


def run_cell(upto: str, only: tuple = ()):
    only_s = f", only={list(only)!r}" if only else ""
    return code(f'''# Runs the stage and, first, every earlier stage that is not DONE yet.  A DONE stage is skipped; a PAUSED one continues from its last checkpoint.
code = nb.run_stages(ws, {upto!r}{only_s})
if code == 75:
    print("Paused at the session limit by design: run the last cell of this notebook, then continue in the next session.")''')


def inspect_cell(stage_ids: tuple, extra: str = ""):
    lines = [f"if nb.require(ws, {', '.join(repr(s) for s in stage_ids)}):"]
    for s in stage_ids:
        lines += [f"    nb.show_manifest(ws, {s!r})", f"    nb.show_gates(ws, {s!r})", f"    nb.outputs(ws, {s!r})"]
    if extra:
        lines += ["    " + ln for ln in extra.strip().splitlines()]
    return code("\n".join(lines))


def limits(*items: str):
    return md("### What this does not show", "", *[f"- {i}" for i in items])


def notebook(nid: str, cells: list):
    nbk = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                              "language_info": {"name": "python"}, "rhan": {"notebook": nid, "generated_by": "scripts/make_notebooks.py"}})
    for i, c in enumerate(nbk.cells):
        c["id"] = f"{nid[:2]}-{i:02d}"                                                          # fixed cell ids: regenerating produces identical files
    return nbk


# ---------------------------------------------------------------------------------------------------------------------------------------------- the twelve
def build() -> dict:
    n = {}

    n["00_environment_preflight"] = [
        md("# 00 · Environment preflight", "",
           "Checks that this machine can run RHAN COMPLETE v2 **before** any time is spent: Python and packages, the GPUs (an NCCL all-reduce and an fp16 matmul on the target",
           "machine, not just a device count), RAM, disk, the Kaggle output limit, the attached inputs, whether an earlier session's run is attached, the encoder pin and the data paths.", "",
           "It changes nothing except a small write probe in the working directory.  **Profile `smoke`** runs anywhere (CPU, minutes) and exercises the machinery end to end; it has no scientific weight.",
           "**Profile `kaggle`** is the real configuration: fill in the three values in the first cell."),
        code(SETUP),
        md("### The notebook environment", "", "What this notebook can see: the Kaggle paths, what is attached under `/kaggle/input`, whether a sealed earlier session is among it, the session budget."),
        code('''from rhan.kaggle import environment_check as ec
rep = ec.check_environment(ws.env.root, expect_gpus=2 if PROFILE == "kaggle" else None, hours=SESSION_HOURS or (5 if PROFILE == "kaggle" else None), gpu_smoke=(PROFILE == "kaggle"))
print(rep.render())'''),
        md("### The pipeline's own preflight", "", "The same checks the orchestrator runs before `train` (data paths, encoder pin, run identity, storage rights).  A FAIL on a required check exits 2 and says what to fix."),
        code('''code = nb.cli(ws, "preflight", *(["--expect-gpus", "2"] if PROFILE == "kaggle" else ["--no-gpu-smoke"]))'''),
        cli_block("python kaggle/environment_check.py --expect-gpus 2 --hours 5",
                  "python -m rhan.orchestration.cli preflight --config $CFG --run-dir $RUN --expect-gpus 2 --deep",
                  "python -m rhan.orchestration.cli blockers"),
        md("### Open blockers", "", "Facts about this project that no run can change: what is missing, and which gates they block.  Read them before reading any result."),
        code("nb.show_blockers()"),
        limits("Kaggle's own wall-clock limit and weekly GPU quota cannot be read from inside a notebook: keep `SESSION_HOURS` below your real limit by the safety margin.",
               "The NCCL / fp16 smoke test only means something on the real 2 x T4 machine (blocker B-002: it has not been run on one).",
               "A passing preflight says the machinery can start, not that anything is valid."),
        code(HANDOVER),
    ]

    n["01_data_audit"] = [
        md("# 01 · Data audit", "",
           "Before extraction time is spent: does the data have the layout the pipeline expects, is every sequence long enough to be multi-view data, what will the **sequence-level",
           "partition** look like (class coverage per split, the partition hash stage S0 will record), and what do the data-rights records say about uploading anything derived from it.", "",
           "It needs no encoder and no GPU and decodes no pixel."),
        code(SETUP),
        code('code = nb.cli(ws, "audit-data")'),
        cli_block("python -m rhan.orchestration.cli audit-data --config $CFG --run-dir $RUN"),
        md("### The audit report"),
        code('nb.show_json(ws.run_dir / "audit" / "preaudit.json", keys=["passed", "issues", "warnings", "kind", "dataset_id", "stats", "class_coverage", "partition_hash", "rights"], max_chars=3500)'),
        limits("The CO3D adapter has never been run on real data (blocker B-003): the first real audit is where layout surprises show up; read `issues` and `warnings`.",
               "The partition is by **sequence** (all views of one object stay together) and seeded by `data.split_salt`; the partition hash is what S0 will record, so a changed split is visible.",
               "Rights: derived artifacts of a dataset whose licence has not been reviewed are withheld from any upload; raw images are never uploaded."),
        code(HANDOVER),
    ]

    n["02_feature_extraction"] = [
        md("# 02 · Feature extraction (stage S0)", "",
           "Runs the **frozen** DINOv2 ViT-B/14 encoder once over every image and stores the features in a hash-verified, shard-resumable cache (`feature_cache/` in the output).",
           "Every later stage reads the cache, so the encoder runs once.  With two GPUs the shards are processed by two workers (`data.num_gpus`); a stop between shards loses nothing.", "",
           "Outputs: the cache, `audit.json` (layout and rights), `splits.json` (the sequence partition and its hash), the manifest with the encoder identity."),
        code(SETUP),
        run_cell("S0"),
        inspect_cell(("S0",), 'nb.show_json(ws.run_dir / "stages" / "S0_features" / "audit.json", max_chars=2500)'),
        cli_block("python -m rhan.orchestration.cli extract-features --config $CFG --run-dir $RUN",
                  "python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S0 --max-session-hours 5"),
        limits("Without `ENCODER_WEIGHTS` + `ENCODER_WEIGHTS_SHA256` the encoder is a **stand-in** (blocker B-005 / gate G1 BLOCKED): features are valid for mechanics only.",
               "Resuming mid-extraction is verified by hashes and tested on CPU; extraction speed and memory on T4s are unmeasured (B-002).",
               "Nothing downloads weights: attach them as a dataset."),
        code(HANDOVER),
    ]

    n["03_object_representation"] = [
        md("# 03 · Semantic head and object representation (stages S1, S2)", "",
           "**S1** trains a semantic head on the cached features (global image evidence).  **S2** builds the object-centric representation: a predicted mask head (never ground-truth masks),",
           "an optional contrastive object encoder, and the object head that produces per-object evidence.  The typed object state carries a `Provenance` on every field.", "",
           "On Kaggle the heads train on one process each by default (`ddp off`)."),
        code(SETUP),
        run_cell("S2"),
        inspect_cell(("S1", "S2")),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --upto S2 --max-session-hours 5"),
        limits("Masks are **predicted**; ground-truth masks never enter production and the evidence ledger refuses oracle-derived evidence (the S2 control `oracle_never_in_ledger` is executed, not asserted).",
               "Metrics shown are DEV measurements.  No gate result here is evidence: only a sealed-test look through the vault counts.",
               "The smoke fixture's numbers say nothing about real images."),
        code(HANDOVER),
    ]

    n["04_reliability"] = [
        md("# 04 · Reliability (stage S3)", "",
           "Per-observation reliability: a calibrator fitted on the CALIB partition, ensemble disagreement, an error predictor fitted on one half of DEV, a shift indicator and a selective-risk threshold proposal;",
           "every number is reported on the other half of DEV (disjoint sequences), and the sealed TEST partition is not opened.",
           "Results are **certificates** with a scope; nothing is called *calibrated* without a passed certificate, and a confidence is never converted into a likelihood ratio."),
        code(SETUP),
        run_cell("S3"),
        inspect_cell(("S3",)),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S3"),
        limits("Certificates are DEVELOPMENT scope with documented-default criteria: they do not validate any claim (the manifest says `registry resolves to UNVALIDATED`).",
               "`p_correct`, epistemic and shift scores are descriptors until a final-test certificate exists (gate G3 needs `certificate_scope_is_final_test`)."),
        code(HANDOVER),
    ]

    n["05_evidence_integration"] = [
        md("# 05 · Evidence integration (stage S4)", "",
           "Combines the per-observation evidence of several views into one belief: dependence-aware pooling with **long-only** information weights (dependence can discount evidence, never create it),",
           "an explicit effective-evidence count, a hash-chained `EvidenceLedger`, and the belief decision protocol **ACCEPT / RETAIN / REVISE / REQUEST_EVIDENCE / ABSTAIN**.",
           "Evidence is a score; it is never silently treated as a likelihood ratio."),
        code(SETUP),
        run_cell("S4"),
        inspect_cell(("S4",)),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S4"),
        limits("`n_eff_min` (the effective evidence an ACCEPT needs) is a documented design default, **not derived**; the accept threshold and margin are derived on DEV-fit snapshots given it.",
               "In the smoke run the head makes confident wrong ACCEPTs: the protocol's machinery works, the smoke head's evidence is poor.  That is a finding, not a bug to tune away.",
               "Dependence coefficients are heuristic unless S4 fitted them on a named DEV partition."),
        code(HANDOVER),
    ]

    n["06_world_model_passive"] = [
        md("# 06 · Predictive world model, passive (stage S5)", "",
           "A decoder-free predictive model: given the last few observations of an object and a **query camera pose**, it predicts the frozen-**feature** representation there as a Gaussian over the",
           "residual to the last observation (with an interval) plus a visibility probability, compared with baselines on identical windows.  No pixels are generated.",
           "Its outputs carry `Provenance.PREDICTED` and can **never** enter the evidence ledger; it models how a *captured* object changes with viewpoint, not what an action would cause.", "",
           "On Kaggle each ensemble member trains on both T4s (`ddp: spawn`, 2 processes, fp16 autocast)."),
        code(SETUP),
        run_cell("S5"),
        inspect_cell(("S5",)),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S5 --max-session-hours 5"),
        limits("Two-process training is tested on CPU (gloo); NCCL, fp16 and memory on real T4s are not (B-002).",
               "The model's `d_latent` read-out has no training target: it is **not** a learned latent, and nothing reads it.",
               "Skill over baselines on DEV is a development measurement (gates G6/G7 have no final-test verdict)."),
        code(HANDOVER),
    ]

    n["07_world_model_action"] = [
        md("# 07 · Action-conditioned world model (stage S6)", "",
           "The same predictor conditioned on the camera action, trained on a **simulator** (`ControlledViewWorld`) because no action-labelled real data is attached (blocker B-006).",
           "An identifiability audit checks that the action really matters in the data, and an ablation checks that the model uses it.  Outputs are `Provenance.SIMULATED` or `PREDICTED`."),
        code(SETUP),
        run_cell("S6"),
        inspect_cell(("S6",)),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S6 --max-session-hours 5"),
        limits("Simulator only: nothing here says the model predicts the effect of a real camera move.",
               "If the identifiability audit fails the stage reports it; a model that ignores the action is not an action-conditioned model."),
        code(HANDOVER),
    ]

    n["08_active_perception"] = [
        md("# 08 · Active perception (stage S7)", "",
           "Planners choose which view to observe next under a cost budget, compared **under equal conditions** (same sequences, same free first view, same offered views, same budget; the",
           "condition hash is recorded): random, greedy information gain, and the world-model-shrunk ranker.  The default planner of the public API is the model-free greedy information-gain ranker."),
        code(SETUP),
        run_cell("S7"),
        inspect_cell(("S7",)),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S7",
                  "python examples/active_observation.py --run-dir $RUN"),
        limits("In the smoke run the planners show no significant advantage over greedy information gain: the world-model ranker is opt-in because no gate result supports it.",
               "S7 and S8 are BLOCKED, with the exact reason, when the feature spaces of S4, S5 and the replay pool disagree or the data has no camera poses.  That is a refusal to compare unlike things, not a failure."),
        code(HANDOVER),
    ]

    n["09_reasoning_controller"] = [
        md("# 09 · Reasoning controller (stage S8)", "",
           "A controller **proposes** the next action as JSON that is checked against what was actually offered; the evidence engine decides.  Any failure (bad JSON, a view that was not offered, a budget violation, a timeout)",
           "falls back to a deterministic rule.  The typed controller input and the text a model reads carry identical information (the input is quantised to the precision it is serialised at)."),
        code(SETUP),
        run_cell("S8"),
        inspect_cell(("S8",)),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S8"),
        limits("No model-driven controller ships: a real open LLM has not been exercised (blocker B-010).  The default system decides with the deterministic controller (`note == \"no-primary\"`).",
               "The harness uses scripted controllers with injected faults to show that failures fall back and that proposals never become evidence."),
        code(HANDOVER),
    ]

    n["10_causal_engine"] = [
        md("# 10 · Causal experimental engine (W7)", "",
           "Experiments on **simulated, closed-space** structural causal models: the engine proposes interventions, identifies the structure among a stated set of hypotheses and **flags a truth",
           "outside that set** instead of forcing a match.  Everything it produces is `Provenance.SIMULATED`.", "",
           "The measurements are part of stage S9; the example below runs the same engine on its own, in seconds, with no run needed."),
        code(SETUP),
        code('''import subprocess, sys
r = subprocess.run([sys.executable, str(ws.repo / "examples" / "controlled_experiment.py")], cwd=str(ws.repo), capture_output=True, text=True, timeout=1800)
print(r.stdout[-6000:] or r.stderr[-3000:])'''),
        md("### The measurements recorded by the run (stage S9)"),
        run_cell("S9"),
        code('''if nb.require(ws, "S9"):
    nb.show_manifest(ws, "S9", keys=("status", "scope", "invariants", "claims"))
    nb.show_metric(ws, "S9", "causal")
    nb.show_gates(ws, "S9")'''),
        cli_block("python examples/controlled_experiment.py",
                  "python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --stages S9"),
        limits("Simulated closed spaces only (blocker B-011): this is not causal discovery on real images and says nothing about them.",
               "At the small in-space budget the out-of-space guard has **low power**: in the smoke measurement it flagged 3 of 16 foreign truths (0.19) and named a wrong in-space hypothesis for 12 of 16; "
               "with a data-rich protocol it flagged all of them.  Read the data-rich line of the example, and treat the in-space-budget line as the cost of acting on little data.",
               "The conclusion rule is an unvalidated default."),
        code(HANDOVER),
    ]

    n["11_complete_system_evaluation"] = [
        md("# 11 · Complete system evaluation (stage S9, gates, export)", "",
           "Runs the integrated system end to end (the public API driving the same environment the active-perception stage used), then **audits the run**: `validate` writes the gate",
           "reports, `evaluate` measures the integrated system on the DEV partition, `export` builds a hash-anchored bundle that withholds anything the data-rights policy does not allow,",
           "and `verify-artifacts` re-hashes it.  Uploading is a separate, explicit step (dry run shown)."),
        code(SETUP),
        run_cell("S9"),
        inspect_cell(("S9",)),
        md("### Gates", "", "`validate` writes one report per gate.  A gate is **PASS / FAIL / BLOCKED / INCONCLUSIVE**; only a final-test report that carries a vault look counts as evidence, and",
           "this notebook never takes that look.  G1 is BLOCKED (stand-in encoder) and G10 is BLOCKED by design in this build (no Stage 1B interface specification)."),
        code('code = nb.cli(ws, "validate")'),
        code('code = nb.cli(ws, "evaluate", "--partition", "dev", "--tag", "notebook-dev")'),
        md("### Export and verification"),
        code('''code = nb.cli(ws, "export", "--archive")
bundle_dirs = sorted(b for b in (ws.run_dir / "export").glob("*") if b.is_dir())
print([b.name for b in bundle_dirs])'''),
        code('''if bundle_dirs:
    code = nb.cli(ws, "verify-artifacts", "--target", str(bundle_dirs[-1]))'''),
        md("### Publishing (optional, explicit)", "", "Nothing is uploaded automatically.  The dry run shows what *would* go to a private Hugging Face repository under the data-rights policy; remove `--dry-run` and attach an `HF_TOKEN`",
           "Kaggle secret to upload."),
        code('''import json, subprocess, sys
if bundle_dirs:
    r = subprocess.run([sys.executable, str(ws.repo / "kaggle" / "artifact_storage.py"), "--bundle", str(bundle_dirs[-1]), "--hf-repo", "your-name/rhan-run", "--dry-run"],
                       cwd=str(ws.repo), capture_output=True, text=True, timeout=600)
    try:
        rep = json.loads(r.stdout)
        print(f"dry run (nothing contacted): {len(rep['uploaded'])} file(s) would be uploaded, {len(rep['refused'])} refused by the data-rights policy, complete={rep['complete']}")
        for key, why in list(rep["refused"].items())[:8]:
            print(f"  refused {key}: {why[:150]}")
    except ValueError:
        print(r.stdout[-2000:] or r.stderr[-2000:])'''),
        cli_block("python -m rhan.orchestration.cli train --config $CFG --run-dir $RUN --upto S9",
                  "python -m rhan.orchestration.cli validate --run-dir $RUN",
                  "python -m rhan.orchestration.cli evaluate --config $CFG --run-dir $RUN --partition dev --tag dev1",
                  "python -m rhan.orchestration.cli export --run-dir $RUN --archive",
                  "python -m rhan.orchestration.cli verify-artifacts --run-dir $RUN --target $RUN/export/<bundle>",
                  "python kaggle/artifact_storage.py --bundle $RUN/export/<bundle> --hf-repo owner/name --dry-run"),
        limits("Nothing in this run is TRAINED to a validated standard or SCIENTIFICALLY VALIDATED: development-scope measurements are not evidence, no final-test look has been taken, and the sealed test",
               "partition stays sealed until gate specs are frozen with `validate --template` / `--specs` and a person takes a single look through the vault.",
               "Stage 1B conformance is not evaluated (blockers B-001, B-009).  The export manifest vouches only for its own bundle; keep the hash `export` prints elsewhere to anchor it."),
        code(HANDOVER),
    ]
    return n


def render(nbk) -> str:
    nbformat.validate(nbk)
    return json.dumps(nbformat.from_dict(nbk), indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the notebooks on disk differ from what would be generated")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    bad = []
    for nid, cells in build().items():
        text = render(notebook(nid, cells))
        p = out / f"{nid}.ipynb"
        if a.check:
            if not p.exists() or p.read_text(encoding="utf-8") != text:
                bad.append(p.name)
        else:
            out.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            print(f"wrote {p}")
    if bad:
        print("out of date: " + ", ".join(bad) + " (run scripts/make_notebooks.py)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

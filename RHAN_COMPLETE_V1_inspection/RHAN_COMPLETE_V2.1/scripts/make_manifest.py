#!/usr/bin/env python3
"""Regenerate ``IMPLEMENTATION_MANIFEST.md`` (what exists, and how far each piece has got) and ``MANIFEST.sha256`` (a hash of every file of the tree).

    python scripts/make_manifest.py            # write both
    python scripts/make_manifest.py --check    # exit 1 if either file is out of date (a test does this)

Two kinds of content, kept apart on purpose.  The **inventory** (files, lines, public names, which test files import a package) is measured from the tree.  The **readiness table**
is a set of statements a person made about each subsystem, written below in ``READINESS``; nothing here computes "validated" from anything, and the words TRAINED and SCIENTIFICALLY
VALIDATED are "no" for every row because no training campaign was run and no frozen gate was passed on a sealed partition.  A test checks that every blocker the table cites exists.

``MANIFEST.sha256`` cannot contain its own hash; record that hash somewhere outside the tree (the final report of the build does) and check a copy with
``python -m rhan.orchestration.cli verify-artifacts`` or ``sha256sum -c MANIFEST.sha256``.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "IMPLEMENTATION_MANIFEST.md"
SUMS = ROOT / "MANIFEST.sha256"
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".rhan_notebooks", ".git", ".venv", "runs", "build", "dist", ".ipynb_checkpoints"}
SKIP_FILES = {"MANIFEST.sha256"}
SKIP_SUFFIX = (".pyc", ".pyo")

# Public-release allowlist policy: files that are kept out of MANIFEST.sha256 and out of the clean
# public repository.  Internal notes, work-package briefs, scratch material, historical build logs
# and a third-party-derived audit sample are not part of the research preview.
# See docs/RELEASE_2X_RESEARCH_PREVIEW.md and the publication content audit.
EXCLUDED_DIRS = {"scratchpad", "WP_BRIEF", "docs_atlas", "docs/dev"}
EXCLUDED_FILES = {
    "results5_report.md",
    "0001_g8_enforced_stop_and_resume.patch",
    "build_v2_2_tarball.py",
    "PROGRESS.md",
    "tests/fixtures/controller_audit_granite_v1_sample.jsonl",
}

# subsystem -> (what it is, packages)
PACKAGES = [
    ("foundation", "types, hashing, config, seeds, logging, hash-chained evidence ledger", ["core", "ledger"]),
    ("W0 data, encoder, feature cache", "storage, frozen-encoder adapters, datasets and splits", ["storage", "encoders", "datasets", "sensors"]),
    ("S1 semantic head", "per-view semantic head and probe (Stage-1B-style logits)", ["perception"]),
    ("W1 objects", "masks, pooling, slots, tracking, object encoder", ["objects"]),
    ("W2 reliability", "calibration, ensembles, error predictor, shift, selective risk, certificates", ["reliability"]),
    ("W3 evidence and belief", "set-mode integration, dependence model, belief engine, decisions", ["evidence", "belief"]),
    ("W4 world model", "decoder-free predictive models (passive, action-conditioned), baselines, simulator", ["world_model", "simulator"]),
    ("W5 active perception", "planners compared under equal conditions", ["active_perception"]),
    ("W6 controller", "propose-only controller harness, validator, fallback, model adapters", ["controller"]),
    ("W7 causal engine", "exact inference over closed simulated hypothesis spaces", ["causal"]),
    ("gates", "gate specs, collectors, partition vault, power, blockers register", ["evaluation"]),
    ("facade", "RHANSystem / Session / drive / dev replay", ["api"]),
    ("pipeline", "stages S0-S9, runner, CLI, preflight, export, trainers", ["orchestration", "training"]),
    ("Kaggle", "session budget, hand-over, notebook support", ["kaggle"]),
    ("V2 replay + viewer", "replay recorder, geometry backends (placeholder, point cloud, PLY, COLMAP text model, LoopMap), static three.js viewer", ["replay", "geometry"]),
    ("V2 diagnostics", "plugin registry, doctor, environment checks", ["diagnostics"]),
    ("V2 conversation", "plain-language conversation layer over recorded facts (WP02)", ["converse"]),
    ("V2 refinement", "lifelong refinement protocol (WP10)", ["refinement"]),
    ("V2 explanation", "deterministic plain-language account of a replay", ["explain"]),
    ("G12 compositional generalization (draft)", "fixture generator, combination-disjoint split builder, relation head, baselines B0-B4, local adapters, fixture harness (off by default)", ["compositional"]),
]

# subsystem -> (implemented, tested, training-ready, trained, validated, note).  Everything is a statement about THIS build.
READINESS = [
    ("W0 frozen encoder + feature cache (S0)", "yes", "yes: CPU, stand-in encoder, synthetic data", "yes, conditional", "no", "no",
     "needs a dataset (B-003, B-004), pinned weights and their hash (B-005); GPU paths unrun (B-002); gate G1 BLOCKED (B-001, B-005)"),
    ("Semantic head (S1)", "yes", "yes: synthetic", "yes, conditional", "no", "no", "Stage 1B interface unavailable, an assumed schema is implemented (B-001, B-009)"),
    ("W1 object representation (S2)", "yes", "yes: synthetic", "yes, conditional", "no", "no", "slots are seed-sensitive and unvalidated on real images (D-010); G2 has no frozen spec"),
    ("W2 reliability (S3)", "yes", "yes: synthetic", "yes, conditional", "no", "no", "certificates are development scope only; G3 also needs a final-test certificate"),
    ("W3 evidence integration + belief (S4)", "yes", "yes: invariants + synthetic", "yes, conditional", "no", "no", "dependence coefficients are priors unless fitted on a named DEV partition (D-015, D-016)"),
    ("W4 passive world model (S5)", "yes", "yes: simulated + synthetic", "yes, conditional", "no", "no", "ridge baseline comparable on fixtures; predicted spread uninformative (D-011)"),
    ("W4 action-conditioned world model (S6)", "yes", "yes: simulator only", "simulator only", "no", "no", "no action-labelled real data (B-006); `z` read-out untrained (D-024)"),
    ("W5 active perception (S7)", "yes", "yes: simulated + synthetic", "yes, conditional", "no", "no", "no planner shows a significant advantage on the smoke fixture (D-019)"),
    ("W6 controller harness (S8)", "yes", "yes: scripted stand-ins, injected faults", "deterministic controller only", "no", "no",
     "a real language model has never been run (B-010); the harness script `scripts/smoke_controller_llm.py` exists and its `--selftest` is tested"),
    ("W7 causal experimental engine", "yes", "yes: simulated closed spaces", "simulated only", "no", "no", "no real-system executor by design (B-011); out-of-space guard has low power at small budgets (D-021)"),
    ("Integrated system (S9, G10)", "yes", "yes: smoke end to end", "yes, conditional", "no", "BLOCKED", "G10 cannot pass in this build (B-001, B-009); the sealed-test path exists for G10 only"),
    ("Gate machinery G0-G10", "yes", "yes", "no frozen specs", "n/a", "no", "G0-G9 have no sealed-test evaluator, so none can yield evidence from this build (documented gap)"),
    ("Pipeline, CLI, export", "yes", "yes: smoke end to end, resume, interruption", "yes, conditional", "n/a", "n/a", "multi-GPU, NCCL and fp16 paths tested only on CPU/gloo (B-002)"),
    ("Kaggle session management + notebooks", "yes", "yes: across directories, in-process and in a real local kernel", "yes, conditional", "n/a", "n/a", "never run on Kaggle; session limit must be set by the user"),
    ("V2 open-set rejection (S10, G11)", "yes", "yes: synthetic Gaussians + smoke fixture", "yes, conditional", "no", "no", "thresholds PROPOSED not approved; cost/benefit on CO3D unknown until S10 runs; novelty = held-out categories only (D-060)"),
    ("V2 replay recorder + 3D viewer", "yes", "yes: headless Chromium, synthetic data", "n/a", "n/a", "no", "no real-GPU or RTX 4060 frame-rate check; LoopMap not run here, only its COLMAP export is read (D-061)"),
    ("V2 explanation layer", "yes", "yes", "n/a", "n/a", "no", "templates over recorded numbers; no language model (D-062)"),
    ("G12 compositional generalization harness (draft)", "yes", "yes: generated fixture on CPU only", "no", "no", "no",
     "draft spec only; no real dataset, terms unread, thresholds not frozen, fixture mechanics only (D-063)"),
]
COLUMNS = ("IMPLEMENTED", "TESTED", "TRAINING-READY", "TRAINED", "SCIENTIFICALLY VALIDATED")


def files():
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if not p.is_file() or p.is_symlink() or set(rel.parts) & SKIP_DIRS or p.name in SKIP_FILES or p.suffix in SKIP_SUFFIX or any(x.endswith(".egg-info") for x in rel.parts):
            continue
        posix = rel.as_posix()
        if any(posix == d or posix.startswith(d + "/") for d in EXCLUDED_DIRS) or posix in EXCLUDED_FILES:
            continue
        # Run artifacts / downloaded bundles are never part of the source tree.
        if any(part.startswith("results_") or part == "kaggle_outputs" for part in rel.parts):
            continue
        if p.suffix in (".tar", ".zip", ".tar.gz") or p.name.startswith("RHAN COMPLETE") or p.name.endswith(":Zone.Identifier") or p.name == "r4_full_numbers.md":
            continue
        out.append(rel.as_posix())
    return out


def sha(path):
    h = hashlib.sha256()
    with open(ROOT / path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sums_text(listing):
    return "".join(f"{sha(p)}  {p}\n" for p in listing)


def package_stats(pkg):
    n_files = n_lines = n_public = 0
    for p in sorted((ROOT / "rhan" / pkg).rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8")
        n_files += 1
        n_lines += text.count("\n") + (not text.endswith("\n") and bool(text))
        n_public += sum(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_") for n in ast.parse(text).body)
    return n_files, n_lines, n_public


def importing_test_files():
    """package -> number of test files that import it (``rhan.<pkg>`` anywhere in an import statement)."""
    counts = {}
    for p in sorted((ROOT / "tests").rglob("test_*.py")):
        seen = set()
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for m in mods:
                parts = m.split(".")
                if parts[0] == "rhan" and len(parts) > 1:
                    seen.add(parts[1])
        for s in seen:
            counts[s] = counts.get(s, 0) + 1
    return counts


def count_by(pattern_dir, glob):
    prefix = pattern_dir.rstrip("/") + "/"
    return len([p for p in files() if p.startswith(prefix) and Path(p).match(glob)])


def render():
    imports = importing_test_files()
    test_dirs = ["unit", "integration", "invariants", "leakage", "resume", "synthetic"]
    lines = [
        "# IMPLEMENTATION MANIFEST — RHAN COMPLETE v2",
        "",
        "Generated by `scripts/make_manifest.py`; do not edit by hand (`--check` fails when it is stale, and a test runs that check). The inventory is measured from the tree;",
        "the readiness table is a set of human-written statements about this build. **Nothing is TRAINED and nothing is SCIENTIFICALLY VALIDATED**: no training campaign was run (by instruction) and",
        "no frozen gate was passed on a sealed test partition. \"TESTED\" means automated tests pass on a synthetic fixture on a CPU, never that a component works on real data.",
        "",
        "## Readiness verdicts",
        "",
        "Vocabulary — IMPLEMENTED: the code exists. TESTED: automated tests pass on synthetic data and CPU. TRAINING-READY: a person could start a real run with the configs and",
        "tools provided; *conditional* means subject to the blockers in the last column (a dataset, pinned weights, a first GPU run). TRAINED: a training run on real data completed.",
        "SCIENTIFICALLY VALIDATED: a frozen gate passed on the sealed test partition. BLOCKED: a missing fact prevents the verdict.",
        "",
        "| subsystem | " + " | ".join(COLUMNS) + " | what limits it |",
        "|---|" + "---|" * len(COLUMNS) + "---|",
    ]
    for name, impl, tested, ready, trained, valid, note in READINESS:
        lines.append(f"| {name} | {impl} | {tested} | {ready} | {trained} | {valid} | {note} |")
    lines += ["", "Open blockers are listed in [`BLOCKERS.md`](BLOCKERS.md); the reasons behind the numbers and defaults are in [`IMPLEMENTATION_DECISIONS.md`](IMPLEMENTATION_DECISIONS.md).", "",
              "## Source inventory (measured)", "", "| subsystem | what | packages | files | lines | public names | test files importing it |", "|---|---|---|---|---|---|---|"]
    tot = [0, 0, 0]
    for name, what, pkgs in PACKAGES:
        stats = [package_stats(p) for p in pkgs]
        f, l, n = (sum(s[i] for s in stats) for i in range(3))
        tot = [tot[0] + f, tot[1] + l, tot[2] + n]
        lines.append(f"| {name} | {what} | {', '.join(f'`rhan/{p}`' for p in pkgs)} | {f} | {l} | {n} | {', '.join(f'{p}: {imports.get(p, 0)}' for p in pkgs)} |")
    lines += [f"| **total** | | | **{tot[0]}** | **{tot[1]}** | **{tot[2]}** | |", ""]
    known = {p for _, _, ps in PACKAGES for p in ps}
    actual = {p.name for p in (ROOT / "rhan").iterdir() if p.is_dir() and p.name != "__pycache__"}
    if known != actual:                                                      # a package nobody listed would silently drop out of the inventory
        raise SystemExit(f"error: rhan packages not covered by the inventory: {sorted(actual - known)}; listed but missing: {sorted(known - actual)}")
    lines += ["## Other deliverables (counted)", "", "| what | where | count |", "|---|---|---|",
              f"| notebooks | `notebooks/` | {count_by('notebooks', '*.ipynb')} |",
              f"| YAML configs | `configs/` | {count_by('configs', '*.yaml')} |",
              f"| command-line scripts | `scripts/` | {count_by('scripts', '*.py')} |",
              f"| examples | `examples/` | {count_by('examples', '*.py') - 1} (plus a shared helper) |",
              f"| Kaggle wrappers | `kaggle/` | {count_by('kaggle', '*.py')} |",
              f"| documents | `docs/` | {count_by('docs', '*.md')} |"]
    for d in test_dirs:
        lines.append(f"| test files | `tests/{d}/` | {count_by(f'tests/{d}', 'test_*.py')} |")
    lines += ["", "Test counts are not recorded here: a number written into a file goes stale the next time a test is added. `pytest --collect-only -q tests` prints the current count.", "",
              "## Integrity", "", "`MANIFEST.sha256` lists the SHA-256 of every file of the tree except itself and caches (`sha256sum -c MANIFEST.sha256` from the repository root). Its own hash is deliberately",
              "not stored in the tree; the final report of the build records it, so that a consistent rewrite of the tree and the file together can be detected.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if IMPLEMENTATION_MANIFEST.md or MANIFEST.sha256 is out of date")
    a = ap.parse_args(argv)
    md = render()
    listing = [p for p in files() if p not in ("IMPLEMENTATION_MANIFEST.md",)] + ["IMPLEMENTATION_MANIFEST.md"]
    listing = sorted(set(listing))
    if a.check:
        stale = []
        if not MD.exists() or MD.read_text(encoding="utf-8") != md:
            stale.append("IMPLEMENTATION_MANIFEST.md")
        if not SUMS.exists() or SUMS.read_text(encoding="utf-8") != sums_text(listing):
            stale.append("MANIFEST.sha256")
        if stale:
            print("out of date:", ", ".join(stale), "(run python scripts/make_manifest.py)", file=sys.stderr)
            return 1
        print("manifest up to date")
        return 0
    MD.write_text(md, encoding="utf-8")
    SUMS.write_text(sums_text(listing), encoding="utf-8")
    print(f"wrote {MD.name} and {SUMS.name} ({len(listing)} files)")
    print("sha256 of MANIFEST.sha256 (record it outside the tree):", hashlib.sha256(SUMS.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())

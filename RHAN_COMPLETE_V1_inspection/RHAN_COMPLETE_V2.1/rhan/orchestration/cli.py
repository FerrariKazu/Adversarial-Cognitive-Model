"""Command line: ``python -m rhan.orchestration.cli <command>`` (installed as ``rhan``).

    preflight        environment, GPU, disk, data, encoder, storage rights; ``--deep`` also runs the extraction resume self-check
    audit-data       encoder-free data audit: layout, sequence lengths, the partition S0 will record, class coverage, data rights
    extract-features stage S0 (data + frozen-encoder feature cache + audit + splits); resumable per shard
    train            stages S1..S9 (S0 first when missing); ``--stages`` / ``--upto`` select; stops cleanly at the session limit (exit 75)
    resume           the same, for an existing run directory only; the configuration is read from the run itself
    status           the stage table of a run directory
    validate         read-only audit of a run (hashes, stale stages, stored configs) + one gate report per gate at the run's scope
    evaluate         the integrated system through the inference API: ``--partition dev`` (any size) or the sealed ``--partition test`` (vault, frozen spec)
    export           an export bundle with MANIFEST.sha256; categories withheld when data rights are unreviewed
    verify-artifacts re-hash a bundle, a .tar.gz, or a run directory

Exit codes: 0 done, 1 failed or integrity problem, 2 blocked (a precondition or a gate refuses; nothing was run or claimed), 75 paused (run ``resume``).
No command downloads data, pushes anything, or touches the sealed TEST partition except ``evaluate --partition test`` with a frozen spec and an explicit
single-look confirmation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from ..core.errors import ConfigError, GateError, RHANError, StageBlocked
from ..core.hashing import atomic_write_text
from ..evaluation.blockers import BLOCKERS
from ..evaluation.collectors import evaluate_run, load_specs, spec_template, write_reports
from ..evaluation.gates import GateStatus
from ..storage.local import LocalStore
from ..training.session import EXIT_DONE, EXIT_FAILED, EXIT_PAUSED, SessionManager
from .configs import RunConfig
from .context import ALL_STAGE_ORDER, STAGE_ORDER, RunLayout, StageStatus, to_jsonable
from .export import build_export, verify_target
from .preaudit import preaudit
from .preflight import run_preflight
from .runner import EXIT_BLOCKED, PipelineRunner, StageResult


# ---------------------------------------------------------------------------------------------------------------------- configuration
def _parse_value(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(d: Dict[str, Any], sets: Sequence[str]) -> Dict[str, Any]:
    """``key.sub=value`` pairs applied to a nested dict (values parsed as YAML: numbers, booleans, lists, null)."""
    out = json.loads(json.dumps(d, default=list))
    for s in sets:
        if "=" not in s:
            raise ConfigError(f"--set expects key=value, got {s!r}")
        key, val = s.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {key}: {p!r} is not a section")
        node[parts[-1]] = _parse_value(val)
    return out


def load_run_config(args: argparse.Namespace, run_dir_required_config: bool = False) -> RunConfig:
    """--config file, else the run directory's own run_config.json, else defaults; then --name/--seed/--scope/--max-session-hours/--set."""
    run_dir = getattr(args, "run_dir", None)
    cfg_path = getattr(args, "config", None)
    if cfg_path:
        cfg = RunConfig.from_file(cfg_path)
    elif run_dir and (Path(run_dir) / "run_config.json").exists():
        cfg = RunConfig.from_run_dir(run_dir)
    elif run_dir_required_config:
        raise ConfigError(f"{run_dir} has no run_config.json: pass --config (this is not an existing run)")
    else:
        cfg = RunConfig()
        print(f"note: no --config and no run configuration in {run_dir}: using the built-in defaults (a synthetic fixture, scope=smoke: mechanics only, no scientific "
              f"weight).  Pass --config to choose a real configuration.", file=sys.stderr)
    d = cfg.to_dict()
    sets = list(getattr(args, "set", None) or [])
    if getattr(args, "name", None):
        d["name"] = args.name
    if getattr(args, "seed", None) is not None:
        d["seed"] = int(args.seed)
    if getattr(args, "scope", None):
        sets.append(f"data.scope={args.scope}")
    if getattr(args, "max_session_hours", None) is not None:
        d["max_session_seconds"] = float(args.max_session_hours) * 3600.0
    d = apply_overrides(d, sets)
    return RunConfig.from_dict(d)


def _require_run_dir(args: argparse.Namespace) -> Path:
    if not getattr(args, "run_dir", None):
        raise ConfigError("--run-dir is required")
    return Path(args.run_dir)


# ---------------------------------------------------------------------------------------------------------------------- printing
def _cell(v: Any) -> str:
    return "-" if v is None else str(v)


def _table(rows: List[Dict[str, Any]], cols: Sequence[str]) -> str:
    w = {c: max(len(c), *(len(_cell(r.get(c, ""))) for r in rows)) if rows else len(c) for c in cols}
    head = "  ".join(c.upper().ljust(w[c]) for c in cols)
    return "\n".join([head] + ["  ".join(_cell(r.get(c, "")).ljust(w[c]) for c in cols) for r in rows])


def _emit(args: argparse.Namespace, payload: Dict[str, Any], text: str) -> None:
    print(json.dumps(to_jsonable(payload), indent=2, sort_keys=True) if getattr(args, "json", False) else text)


def _results_code(results: Sequence[StageResult]) -> int:
    if any(r.status == StageStatus.PAUSED or r.exit_code == EXIT_PAUSED for r in results):
        return EXIT_PAUSED
    if any(r.status == StageStatus.FAILED for r in results):
        return EXIT_FAILED
    if any(r.exit_code == EXIT_BLOCKED for r in results):
        return EXIT_BLOCKED
    return EXIT_DONE


def _runner(args: argparse.Namespace, cfg: RunConfig) -> PipelineRunner:
    run_dir = _require_run_dir(args)
    store = None
    if getattr(args, "storage_root", None):
        store = LocalStore(args.storage_root)
    sess = SessionManager(max_seconds=cfg.max_session_seconds, safety_margin_s=cfg.session_safety_s)
    sess.install_signal_handlers()
    args._session = sess                                                                   # main() restores the previous handlers when the command ends
    return PipelineRunner(run_dir, cfg, store=store, verbose=bool(getattr(args, "verbose", False)), session=sess)


def _run_report(args: argparse.Namespace, runner: PipelineRunner, results: Sequence[StageResult]) -> int:
    code = _results_code(results)
    rows = [{"stage": r.stage_id, "status": r.status.value, "note": ("skipped (already DONE, same identity)" if r.skipped and r.exit_code == 0 else r.message)[:90]}
            for r in results]
    text = "\n" + _table(rows, ["stage", "status", "note"]) + "\n\n" + _table(runner.status_table(), ["stage", "title", "status", "scope"])
    if code == EXIT_PAUSED:
        text += f"\n\nPAUSED ({runner.session.reason or 'stage requested a pause'}): run `resume --run-dir {runner.layout.root}` to continue; nothing is lost."
    elif code == EXIT_BLOCKED:
        text += "\n\nBLOCKED: a stage refused to run or an upstream stage is not DONE (see the notes above; the stage manifest has the reason)."
    _emit(args, {"exit_code": code, "stages": rows, "table": runner.status_table()}, text)
    return code


# ---------------------------------------------------------------------------------------------------------------------- commands
def cmd_preflight(args: argparse.Namespace) -> int:
    cfg = load_run_config(args)
    rep = run_preflight(cfg, args.run_dir, expect_gpus=args.expect_gpus, deep=args.deep, network=args.network, gpu_smoke=not args.no_gpu_smoke)
    _emit(args, rep.to_dict(), rep.render())
    return EXIT_DONE if rep.ok else EXIT_BLOCKED


def cmd_audit_data(args: argparse.Namespace) -> int:
    cfg = load_run_config(args)
    rep = preaudit(cfg.data_config())
    if args.run_dir:
        d = Path(args.run_dir) / "audit"
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_text(d / "preaudit.json", json.dumps(to_jsonable(rep), indent=2, sort_keys=True, allow_nan=False))
    st = rep["stats"]
    text = [f"data audit ({rep['kind']}, dataset {rep['dataset_id']}): {'PASSED' if rep['passed'] else 'FAILED'}",
            f"  {st['n_images']} images, {st['n_sequences']} sequences, {st['n_classes']} classes; frames/sequence {st['frames_per_sequence']}",
            f"  sequences per split {st['sequences_per_split']}; images per split {st['images_per_split']}", f"  partition hash {rep['partition_hash']}",
            f"  rights: {rep['rights']['licence'] or 'NOT REVIEWED'}; raw images are never uploaded"]
    text += [f"  ISSUE: {i}" for i in rep["issues"]] + [f"  warning: {w}" for w in rep["warnings"]]
    _emit(args, rep, "\n".join(text))
    return EXIT_DONE if rep["passed"] else EXIT_BLOCKED


def cmd_extract(args: argparse.Namespace) -> int:
    cfg = load_run_config(args)
    runner = _runner(args, cfg)
    return _run_report(args, runner, runner.run_stages(["S0"], force=args.force))


def _stage_selection(args: argparse.Namespace) -> Optional[List[str]]:
    """Validate --stages / --upto BEFORE anything is created: a mistyped stage id must not leave a half-initialised run directory behind."""
    ids = None
    if getattr(args, "stages", None) is not None:                                       # an EMPTY --stages is an error, not "everything"
        ids = [s.strip() for s in args.stages.split(",") if s.strip()]
        bad = [s for s in ids if s not in ALL_STAGE_ORDER]
        if bad or not ids:
            raise ConfigError(f"unknown stage id(s) {bad or [args.stages]}; known: {list(ALL_STAGE_ORDER)}")
    if getattr(args, "upto", None) and args.upto not in STAGE_ORDER:
        raise ConfigError(f"--upto {args.upto!r} is not a stage; known: {list(STAGE_ORDER)}")
    if ids and getattr(args, "upto", None):
        raise ConfigError("--stages and --upto are alternatives: give one of them")
    return ids


def cmd_train(args: argparse.Namespace) -> int:
    ids = _stage_selection(args)
    cfg = load_run_config(args)
    runner = _runner(args, cfg)
    res = runner.run_stages(ids, force=args.force) if ids else runner.run_all(upto=args.upto, force=args.force)
    return _run_report(args, runner, res)


def cmd_resume(args: argparse.Namespace) -> int:
    run_dir = _require_run_dir(args)
    if not (run_dir / "RUN.json").exists():
        raise ConfigError(f"{run_dir} is not an existing run (no RUN.json): `resume` never starts a new run; use `train`")
    _stage_selection(args)
    cfg = load_run_config(args, run_dir_required_config=True)
    runner = _runner(args, cfg)
    if not args.json:
        print(_table(runner.status_table(), ["stage", "title", "status"]) + "\n")
    return _run_report(args, runner, runner.run_all(upto=args.upto))


def cmd_status(args: argparse.Namespace) -> int:
    run_dir = _require_run_dir(args)
    layout = RunLayout(run_dir)
    run = layout.read_run()
    if run is None:
        raise ConfigError(f"{run_dir} is not a run directory")
    cfg = load_run_config(args, run_dir_required_config=True)
    rows = PipelineRunner(run_dir, cfg).status_table()
    _emit(args, {"run": run, "stages": rows}, f"run {run.get('name')!r} seed {run.get('seed')} config {str(run.get('config_hash'))[:12]}\n\n" +
          _table(rows, ["stage", "title", "status", "scope", "reason"]))
    return EXIT_DONE


def cmd_validate(args: argparse.Namespace) -> int:
    layout = RunLayout(_require_run_dir(args))
    audit = verify_target(layout.root)
    specs = load_specs(args.specs)
    reports, inputs = evaluate_run(layout, specs, resolved_blockers=args.resolved or ())
    summary = write_reports(layout, reports, inputs, specs, resolved_blockers=args.resolved or ())
    if args.template:
        atomic_write_text(layout.gates_dir / "spec_template.json", json.dumps(to_jsonable(spec_template(inputs, specs)), indent=2, sort_keys=True, allow_nan=False))
    tag = lambda r: r.status.value + (f" ({r.scope})" if r.status in (GateStatus.PASS, GateStatus.FAIL) else "")
    rows = [{"gate": g, "title": specs[g].title[:44], "status": tag(r), "clusters": r.n_clusters,
             "why": ("; ".join(r.reasons)[:70] if r.reasons else "")} for g, r in reports.items()]
    violated = [g for g, r in reports.items() if any("violated" in x for x in r.reasons)]
    text = [f"run audit: {'OK' if audit['ok'] else 'PROBLEMS'} ({audit['checked']} output files re-hashed)"] + [f"  {i}" for i in audit["issues"][:20]]
    text += ["", f"gate reports (scope {summary['scope']}; development/smoke verdicts, counts_as_evidence = False), written to {layout.gates_dir}", _table(rows, ["gate", "title", "status", "clusters", "why"])]
    if violated:
        text.append(f"\nINVARIANT VIOLATED in: {', '.join(violated)}")
    if all(r.status in (GateStatus.BLOCKED, GateStatus.INCONCLUSIVE) for r in reports.values() if specs[r.gate_id].criteria):
        text.append("\nNo gate has a frozen spec: every gate with criteria is BLOCKED by design.  `validate --template` writes gates/spec_template.json "
                    "(DEV measurements next to null thresholds) to be filled, frozen and supplied with --specs.")
    _emit(args, {"audit": audit, "gates": summary["statuses"], "digest": summary["digest"], "violated": violated}, "\n".join(text))
    code = EXIT_DONE if audit["ok"] and not violated else EXIT_FAILED
    if args.strict and code == EXIT_DONE and any(r.status != GateStatus.PASS for r in reports.values()):
        code = EXIT_BLOCKED
    return code


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import evaluate_system
    run_dir = _require_run_dir(args)
    cfg = load_run_config(args, run_dir_required_config=True)
    res = evaluate_system(run_dir, cfg, partition=args.partition, tag=args.tag, sequences=args.sequences, budget=args.budget, max_views=args.max_views,
                          specs_path=args.specs, who=args.who, confirm_single_look=args.confirm_single_look, resolved_blockers=args.resolved or ())
    text = [f"evaluation of the integrated system on {res['partition']} ({res['n_sequences']} sequences), scope {res['scope']}",
            f"  G10 report status: {res['status']} (counts_as_evidence = {res['counts_as_evidence']})"] + [f"    {r}" for r in res["reasons"][:6]] + \
           [f"  invariants: {res['invariants']}", f"  written to {res['out_dir']}"]
    _emit(args, res, "\n".join(text))
    return EXIT_DONE


def cmd_export(args: argparse.Namespace) -> int:
    run_dir = _require_run_dir(args)
    out = Path(args.out) if args.out else run_dir / "export" / f"{(RunLayout(run_dir).read_run() or {}).get('name', 'run')}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    cats = [c.strip() for c in args.categories.split(",")] if args.categories else None
    r = build_export(run_dir, out, categories=cats, include_training_state=args.include_training_state, allow_unreviewed=args.allow_unreviewed_derived, archive=args.archive,
                     allow_failed_audit=args.allow_failed_audit)
    text = [f"export bundle: {r.out_dir}  ({r.n_files} files)", f"  MANIFEST.sha256 hash (record it outside the bundle; `verify-artifacts --expect-sha256` checks it): {r.manifest_sha256}",
            "  included: " + (", ".join(f"{k}={v}" for k, v in sorted(r.included.items())) or "nothing")]
    for k, w in sorted(r.withheld.items()):
        text.append(f"  WITHHELD {k}: {w['files']} files ({w['bytes'] / 1e6:.2f} MB): {w['reason'][:110]}")
    if r.archive:
        from ..core.hashing import sha256_file as _sha
        text.append(f"  archive: {r.archive}  sha256 {_sha(r.archive)}")
    _emit(args, {"out": str(r.out_dir), "included": r.included, "withheld": r.withheld, "n_files": r.n_files, "manifest_sha256": r.manifest_sha256,
                 "archive": None if r.archive is None else str(r.archive)}, "\n".join(text))
    return EXIT_DONE


def cmd_verify(args: argparse.Namespace) -> int:
    target = args.target or args.run_dir
    if not target:
        raise ConfigError("give --target (a bundle, a .tar.gz or a run directory)")
    r = verify_target(target, allow_extra=args.allow_extra, expect_manifest_sha256=args.expect_sha256)
    text = f"verify {r['kind']} {target}: {'OK' if r['ok'] else 'FAILED'} ({r['checked']} files checked)" + "".join(f"\n  {i}" for i in r["issues"][:30])
    _emit(args, r, text)
    return EXIT_DONE if r["ok"] else EXIT_FAILED


def cmd_blockers(args: argparse.Namespace) -> int:
    _emit(args, dict(BLOCKERS), "\n".join(f"{k}: {v}" for k, v in BLOCKERS.items()))
    return EXIT_DONE


# ---------------------------------------------------------------------------------------------------------------------- parser
def _common(p: argparse.ArgumentParser, config: bool = True) -> None:
    p.add_argument("--run-dir", help="run directory (created if missing for train/extract-features)")
    if config:
        p.add_argument("--config", help="run config (YAML/JSON, with `include:`); default: the run directory's own run_config.json")
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value, e.g. data.kind=co3d, stages.S3.ensemble_members=3")
        p.add_argument("--name"), p.add_argument("--seed", type=int)
        p.add_argument("--scope", choices=["smoke", "development"], help="shortcut for --set data.scope=...")
        p.add_argument("--max-session-hours", type=float, help="stop cleanly this long after start minus the safety margin (e.g. 5 for a 5 h Kaggle session)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rhan", description="RHAN COMPLETE v2 orchestrator (see the module docstring for exit codes)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight", help="check the environment before a run"); _common(p)
    p.add_argument("--expect-gpus", type=int, help="fail if the number of CUDA devices differs (2 for Kaggle T4x2)")
    p.add_argument("--deep", action="store_true", help="weights sha256, store verification, extraction resume self-check")
    p.add_argument("--network", action="store_true", help="probe huggingface.co (TCP connect only)")
    p.add_argument("--no-gpu-smoke", action="store_true")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("audit-data", help="encoder-free data audit and partition preview"); _common(p)
    p.set_defaults(func=cmd_audit_data)

    p = sub.add_parser("extract-features", help="stage S0: data, frozen-encoder features, audit, splits"); _common(p)
    p.add_argument("--force", action="store_true"); p.add_argument("--storage-root")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("train", help="run stages (default: all)"); _common(p)
    p.add_argument("--stages", help="comma-separated stage ids, e.g. S1,S2"); p.add_argument("--upto", help="run all stages up to and including this one")
    p.add_argument("--force", action="store_true", help="re-run a stage even if finished (only if its identity changed or it was deleted)")
    p.add_argument("--storage-root", help="mirror artifacts into this directory through the storage router")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("resume", help="continue an existing run"); _common(p)
    p.add_argument("--upto"); p.add_argument("--storage-root")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("status", help="stage table of a run"); _common(p, config=False); p.set_defaults(func=cmd_status)

    p = sub.add_parser("validate", help="audit a run and write gate reports (development/smoke scope)"); _common(p, config=False)
    p.add_argument("--specs", help="JSON with frozen gate specs {gate: {thresholds, min_clusters, derivation}}")
    p.add_argument("--resolved", action="append", metavar="B-xxx", help="declare a blocker resolved (recorded in the reports)")
    p.add_argument("--template", action="store_true", help="write gates/spec_template.json (DEV measurements beside null thresholds)")
    p.add_argument("--strict", action="store_true", help="exit 2 unless every gate PASSES")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("evaluate", help="evaluate the integrated system (dev, or the sealed test partition through the vault)"); _common(p)
    p.add_argument("--partition", choices=["dev", "test"], default="dev"); p.add_argument("--tag")
    p.add_argument("--sequences", type=int, help="number of evaluation sequences (dev only)"); p.add_argument("--budget", type=float); p.add_argument("--max-views", type=int)
    p.add_argument("--specs", help="frozen gate specs (required for --partition test)"); p.add_argument("--who", default="unknown", help="who takes the look (recorded)")
    p.add_argument("--confirm-single-look", action="store_true", help="test only: the vault allows ONE look per gate")
    p.add_argument("--resolved", action="append", metavar="B-xxx")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export", help="build an export bundle"); _common(p, config=False)
    p.add_argument("--out"); p.add_argument("--categories", help="comma-separated artifact categories (default: all derived + metadata; never raw images)")
    p.add_argument("--include-training-state", action="store_true"); p.add_argument("--archive", action="store_true")
    p.add_argument("--allow-unreviewed-derived", action="store_true", help="YOU have reviewed the dataset licence and derived uploads are allowed")
    p.add_argument("--allow-failed-audit", action="store_true", help="export a run whose own audit fails (the failure is recorded in EXPORT.json); default: refuse")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("verify-artifacts", help="re-hash a bundle / archive / run directory"); _common(p, config=False)
    p.add_argument("--target"); p.add_argument("--allow-extra", action="store_true")
    p.add_argument("--expect-sha256", help="hash recorded when the bundle was exported (the MANIFEST.sha256 hash printed by `export`; for a .tar.gz, the archive's own hash)")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("blockers", help="list the open blockers"); p.add_argument("--json", action="store_true"); p.set_defaults(func=cmd_blockers)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, StageBlocked, GateError) as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return EXIT_BLOCKED
    except RHANError as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt as e:
        print(f"INTERRUPTED: {e or 'keyboard interrupt'}; the last checkpoint is intact: run `resume --run-dir ...` to continue", file=sys.stderr)
        return 130
    finally:
        sess = getattr(args, "_session", None)
        if sess is not None:
            sess.restore_signal_handlers()


if __name__ == "__main__":
    sys.exit(main())

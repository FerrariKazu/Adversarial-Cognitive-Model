"""``evaluate``: the integrated system, through the public inference API, on a chosen partition (gate G10's evaluation, outside any stage).

``partition="dev"``   the DEV-eval half of S4 (the half no earlier stage fitted on), with any number of sequences / budget / view cap.  This is the same
                      code as stage S9's part B, so a larger evaluation needs no retraining.  Output: ``<run>/evaluation/<tag>/`` (never a stage directory).
                      The G10 report is a DEVELOPMENT verdict (``counts_as_evidence = False``).

``partition="test"``  the sealed TEST partition.  This is the one place that releases TEST ids, and only through the vault:
                        1. a FROZEN G10 spec (thresholds derived on DEV or preregistered) must be supplied; an unfrozen spec stops here, before TEST is touched;
                        2. ``--confirm-single-look`` must be given: the vault allows ONE look per gate and records it in a hash-chained ledger;
                        3. a dry run of the same code on three DEV sequences proves that the harness works, so a crash cannot waste the look;
                        4. the spec is frozen in the vault (if not already), the look is taken, and every TEST sequence with >= 4 views is evaluated;
                        5. the report is built with ``scope="final-test"`` and the look token, and its status honours the open blockers: while B-001/B-009 are open
                           (Stage 1B conformance cannot be tested) the verdict is BLOCKED, whatever the numbers.
                      Nothing here selects, tunes or refits on TEST.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..active_perception import Budget, OfflineReplayEnvironment
from ..api.pipeline import RHANSystem
from ..api.replay import ReplayWorld
from ..core.errors import ConfigError, GateError, StageBlocked
from ..core.log import JsonlLogger
from ..core.hashing import atomic_write_text
from ..evaluation.blockers import open_blockers
from ..evaluation.collectors import ci_from_dict, load_specs
from ..evaluation.gates import GateReport, GateSpec, PartitionVault, evaluate_gate
from ..ledger.events import EventLog
from .configs import IntegratedConfig, RunConfig
from .context import RunLayout, StageContext, to_jsonable
from .reader import RunReader
from .stage_active import ReplaySetup, build_replay_setup
from .stage_integrated import evaluate_integrated

DRY_RUN_SEQUENCES = 3


@dataclass
class EvalContext(StageContext):
    """A stage context whose outputs go to ``out_dir`` (an evaluation directory) instead of a stage directory; reads still go through the stage ids."""
    out_dir: Optional[Path] = None

    @property
    def dir(self) -> Path:
        assert self.out_dir is not None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir


def _ctx(layout: RunLayout, run_cfg: RunConfig, icfg: IntegratedConfig, scope: str, out_dir: Path) -> EvalContext:
    return EvalContext(layout, "S9", icfg, run_cfg.data_config(), run_cfg.seed, scope, JsonlLogger(out_dir / "log.jsonl", echo=False, name="rhan.evaluate"), None, None,
                       run_cfg.name, out_dir)


def open_vault(layout: RunLayout) -> PartitionVault:
    """The vault of this run (ledger at ``<run>/vault/ledger.jsonl``).  The TEST ids are read here and only here."""
    raw = json.loads((layout.stage_dir("S0") / "splits.json").read_text(encoding="utf-8"))
    vdir = layout.root / "vault"
    return PartitionVault(raw["roles"]["test"], raw["partition_hash"], EventLog(vdir / "ledger.jsonl", log_id="vault", anchor_path=vdir / "ledger.anchor.json"))


def _report_inputs(res: Dict[str, Any]):
    metrics = {k: ci_from_dict(v) for k, v in res["gates"].items()}
    return {k: v for k, v in metrics.items() if v is not None}, dict(res["invariants"])


def evaluate_system(run_dir: str | Path, run_cfg: RunConfig, *, partition: str = "dev", tag: Optional[str] = None, sequences: Optional[int] = None,
                    budget: Optional[float] = None, max_views: Optional[int] = None, specs_path: Optional[str | Path] = None, who: str = "unknown",
                    confirm_single_look: bool = False, resolved_blockers: Sequence[str] = ()) -> Dict[str, Any]:
    if partition not in ("dev", "test"):
        raise ConfigError("partition must be 'dev' or 'test'")
    layout = RunLayout(run_dir)
    RunReader(run_dir).require("S0", "S3", "S4", "S7")
    icfg: IntegratedConfig = run_cfg.stage_config("S9")                                   # type: ignore[assignment]
    ov = {k: v for k, v in dict(system_sequences=sequences, budget=budget, max_views=max_views).items() if v is not None}
    icfg = icfg.with_overrides(**ov) if ov else icfg
    scope = (layout.load_manifest("S0") or {}).get("scope", "smoke")
    tag = tag or ("final-test" if partition == "test" else "dev")
    out_dir = layout.root / "evaluation" / tag
    specs = load_specs(specs_path)
    spec: GateSpec = specs["G10"]
    system = RHANSystem.from_run(layout.root, seed=run_cfg.seed)
    if system.obs is None:
        raise StageBlocked("evaluate needs the planner: stage S7 must be DONE in the head's feature space (" + "; ".join(system.limitations) + ")")
    notes: list = []
    data_id = f"{(layout.load_manifest('S0') or {}).get('data_hash', '')}/{((layout.load_manifest('S0') or {}).get('metrics') or {}).get('partition_hash', '')}"

    # ---------------------------------------------------------------------------------------------------- development evaluation
    if partition == "dev":
        ctx = _ctx(layout, run_cfg, icfg, scope, out_dir)
        st = build_replay_setup(ctx, system.which, icfg.system_sequences, max(4, icfg.system_sequences // 2))
        notes += st.notes
        res = evaluate_integrated(ctx, icfg, system, st, notes)
        metrics, inv = _report_inputs(res)
        rep = evaluate_gate(spec, metrics, inv, n_clusters=res["n_sequences"], scope=scope, data_id=data_id, open_blockers=open_blockers(resolved_blockers),
                            declared_resolved=resolved_blockers)
        return _finish(ctx, partition, scope, icfg, res, rep, notes, out_dir)

    # ---------------------------------------------------------------------------------------------------- sealed final-test evaluation
    dcfg = run_cfg.data_config()
    fixture = dcfg.kind == "synthetic" or (dcfg.kind != "feature_store" and dcfg.encoder == "random-projection")
    if scope != "development" and not fixture:
        raise GateError(f"the run's scope is {scope!r} but its data is real: the sealed TEST partition is released only to development-scope runs "
                        f"(set data.scope=development), so that a look is never spent on a run that cannot count.  TEST was not touched.")
    final_scope = "final-test" if scope == "development" else scope               # a fixture run exercises the vault but its report is labelled with its own scope
    if not spec.is_frozen:
        raise GateError("G10 spec is not frozen (" + "; ".join(spec.missing()) + "): a final-test evaluation needs thresholds derived on DEV or preregistered, "
                        "supplied with --specs.  TEST was not touched.")
    if not confirm_single_look:
        raise GateError("the sealed TEST partition allows ONE look per gate, recorded irrevocably in the vault ledger: pass --confirm-single-look to proceed.  TEST was not touched.")
    dry_dir = out_dir / "_dry_run"
    dry_cfg = icfg.with_overrides(system_sequences=DRY_RUN_SEQUENCES, repro_sequences=1, n_boot=20)
    dctx = _ctx(layout, run_cfg, dry_cfg, scope, dry_dir)
    evaluate_integrated(dctx, dry_cfg, system, build_replay_setup(dctx, system.which, DRY_RUN_SEQUENCES, max(4, DRY_RUN_SEQUENCES)), [])      # DEV only: proves the harness
    shutil.rmtree(dry_dir, ignore_errors=True)
    vault = open_vault(layout)
    if not vault.is_frozen(spec):
        vault.freeze(spec, who)
    token = vault.look(spec, who=who, purpose="G10 final-test evaluation of the integrated system (CLI evaluate --partition test)")
    ctx = _ctx(layout, run_cfg, icfg, scope, out_dir)
    st = build_replay_setup(ctx, system.which, 0, max(4, icfg.system_sequences // 2), test_ids=token.test_ids)
    notes += st.notes
    res = evaluate_integrated(ctx, icfg, system, st, notes)
    metrics, inv = _report_inputs(res)
    rep = evaluate_gate(spec, metrics, inv, n_clusters=res["n_sequences"], scope=final_scope, data_id=data_id, token=token if final_scope == "final-test" else None,
                        open_blockers=open_blockers(resolved_blockers), declared_resolved=resolved_blockers)
    notes.append(f"vault look #{token.look_index} taken by {who!r} for spec {token.spec_hash[:12]}; partition {token.partition_hash}; ledger head "
                 f"{vault.state()['head'][:16]} (record it outside this directory: a ledger kept next to its data detects corruption, not deliberate truncation)")
    if final_scope != "final-test":
        notes.append(f"scope={scope}: the sealed-TEST mechanics were exercised on a fixture run (one look recorded); the report is labelled {scope!r} and cannot count as evidence")
    return _finish(ctx, partition, final_scope, icfg, res, rep, notes, out_dir, vault_state=vault.state())


def _finish(ctx: EvalContext, partition: str, scope: str, icfg: IntegratedConfig, res: Dict[str, Any], rep: GateReport, notes: list, out_dir: Path,
            vault_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    body = {"partition": partition, "scope": scope, **({"vault": vault_state} if vault_state else {}), "counts_as_evidence": rep.counts_as_evidence, "config": icfg.to_dict(), "gate_report": rep.to_dict(),
            "n_sequences": res["n_sequences"], "contrasts": res["contrasts"], "summary": res["summary"], "decisions": res["decisions"], "coverage": res["coverage"],
            "risk_among_accepted": res["risk"], "invariants": res["invariants"], "conventional_acquisition": res["conv_acq"], "conventional_pooling": res["conv_rule"],
            "notes": notes + ["stage1b_conformance is NOT evaluated (B-001/B-009)"]}
    atomic_write_text(out_dir / "evaluation.json", json.dumps(to_jsonable(body), indent=2, sort_keys=True, allow_nan=False))
    atomic_write_text(out_dir / "G10.json", json.dumps(to_jsonable(rep.to_dict()), indent=2, sort_keys=True, allow_nan=False))
    return {"out_dir": str(out_dir), **{k: body[k] for k in ("partition", "scope", "counts_as_evidence", "n_sequences", "invariants")}, "status": rep.status.value,
            "reasons": list(rep.reasons), **({"vault": vault_state} if vault_state else {})}


# ---------------------------------------------------------------------------------------------------------------------- public replay helper
@dataclass
class DevReplay:
    """Recorded DEV-eval sequences of a finished run, ready to be replayed against a system: what the examples and notebooks drive.

    ``world(key)`` is a fresh ``ReplayWorld`` (the free initial view, cost-charged acquisition, budget) for one sequence.  Only DEV-eval sequences are
    offered - the half of S4's DEV partition no earlier stage fitted on; TEST ids never pass through here (``evaluate_system`` and the vault do that)."""
    system: RHANSystem
    setup: ReplaySetup
    keys: list
    budget: Budget
    seed: int
    _tmp: Any = None

    def world(self, key: str, seed: Optional[int] = None, budget: Optional[Budget] = None) -> ReplayWorld:
        st = self.setup
        if key not in st.pools:
            raise ConfigError(f"unknown sequence {key!r}; available: {self.keys}")
        return ReplayWorld(OfflineReplayEnvironment(st.pools[key], st.score_fn, st.space_id, st.n_classes, budget or self.budget, dependence=st.dep,
                                                    integ_cfg=st.icfg), self.seed if seed is None else int(seed), key)

    @property
    def class_names(self) -> list:
        return list(self.setup.class_names)


def dev_replay(run_dir: str | Path, *, n_sequences: int = 3, budget: float = 5.0, max_views: int = 6, seed: Optional[int] = None, planner: str = "greedy_ig",
               run_cfg: Optional[RunConfig] = None) -> DevReplay:
    """Load a finished run (S0, S3, S4, S5, S7 DONE) and its DEV-eval replay pools.  Read-only: nothing is written into the run directory."""
    run_cfg = run_cfg or RunConfig.from_run_dir(run_dir)
    layout = RunLayout(run_dir)
    RunReader(run_dir).require("S0", "S3", "S4", "S5", "S7")
    system = RHANSystem.from_run(run_dir, planner=planner, seed=seed)
    if system.obs is None:
        raise StageBlocked("replaying needs the observation model of stage S7 in the head's feature space (" + "; ".join(system.limitations) + ")")
    icfg = IntegratedConfig(system_sequences=n_sequences, max_views=max_views, budget=budget)
    tmp = tempfile.TemporaryDirectory(prefix="rhan-replay-")
    ctx = EvalContext(layout, "S9", icfg, run_cfg.data_config(), run_cfg.seed if seed is None else int(seed), (layout.load_manifest("S0") or {}).get("scope", "smoke"),
                      JsonlLogger(None, echo=False, name="rhan.replay"), None, None, run_cfg.name, Path(tmp.name))
    st = build_replay_setup(ctx, system.which, n_sequences, max(4, n_sequences // 2))
    return DevReplay(system, st, list(st.eval_keys), Budget(budget, max_views - 1), ctx.seed, tmp)

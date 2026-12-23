"""Per-gate collectors: turn the stage manifests of a run into gate reports (scope = the run's scope: ``smoke`` or ``development``).

What this module does and does not do
  * It READS what the stages measured (``manifest["metrics"]["gates"][gate_id][metric]`` as a cluster-bootstrap CI, and ``manifest["invariants"]``)
    and applies a gate spec to it with ``evaluate_gate``.  It never recomputes a metric and never touches the sealed TEST partition.
  * The specs shipped in ``default_gate_specs()`` contain no numbers, so by default every gate with criteria is BLOCKED ("spec not frozen").  The
    measured values are still listed next to the missing thresholds.  A frozen spec (thresholds derived on DEV or preregistered by the user,
    ``GateSpec.freeze``) can be supplied through ``load_specs``; the verdict is then a DEVELOPMENT verdict (``counts_as_evidence=False``).
  * An invariant that no stage evaluated stays absent, which makes its gate BLOCKED.  Nothing here fills a gap with ``True``.
  * Only an executed check may produce an invariant: the G1 provenance invariants come from the S0 audit record and, for the resumable-extraction
    invariant, from the preflight self-check; with a stand-in encoder (random projection) or synthetic data they stay unevaluated on purpose.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..core.errors import ConfigError, StageBlocked
from ..core.hashing import atomic_write_text, sha256_obj
from ..orchestration.context import RunLayout, StageStatus, to_jsonable
from .blockers import BLOCKERS, open_blockers as _open_blockers
from .gates import GateReport, GateSpec, default_gate_specs, evaluate_gate
from .stats import CI

# gate -> stages whose ``metrics["gates"][gate]`` supply its criteria (several stages: first one that has the metric wins, in this order)
METRIC_SOURCES: Dict[str, Tuple[str, ...]] = {
    "G2": ("S2",), "G3": ("S3",), "G4": ("S4",), "G5": ("S4",), "G6": ("S5",), "G7": ("S7",), "G8": ("S8",), "G9": ("S9",), "G10": ("S9",), "G11": ("S10",)}
# gate -> stages whose ``invariants`` are merged (AND over the stages that report a key)
INVARIANT_SOURCES: Dict[str, Tuple[str, ...]] = {
    "G0": ("S0",), "G2": ("S2",), "G3": ("S3",), "G4": ("S4",), "G5": ("S4",), "G6": ("S5", "S6"), "G7": ("S7",), "G8": ("S8",), "G9": ("S9",),
    "G10": ("S9",), "G11": ("S10",)}
# a G0 invariant that another stage measures under its own name
INVARIANT_ALIASES: Dict[str, Tuple[str, str, str]] = {"G0:no_oracle_masks_in_production": ("G0", "S2", "gt_masks_absent_from_production")}
GATE_NOTES: Dict[str, str] = {
    "G1": "stage0a_feature_parity_abs_diff needs the Stage 0A reference extraction (B-001): it is not measured, so G1 stays BLOCKED",
    "G6": "criteria are the PASSIVE model's (S5, real-feature windows); the action-conditioned model (S6) is simulator-only (B-006): its invariants are merged, "
          "its metrics are in the S6 manifest and are not evidence about any real system",
    "G9": "SIMULATED closed-space systems only (B-011); the out-of-space metric is read at the in-space experiment budget (D-021)",
}
_CI_KEYS = ("estimate", "lo", "hi", "n_clusters")


def ci_from_dict(d: Any) -> Optional[CI]:
    """A CI from a manifest value (dict with estimate/lo/hi/n_clusters, or a bare finite number).  Non-finite or malformed -> None (= not supplied)."""
    try:
        if isinstance(d, Mapping):
            v = [float(d[k]) for k in ("estimate", "lo", "hi")]
            n = int(d.get("n_clusters", 1))
            if not all(math.isfinite(x) for x in v) or v[1] > v[2] or n < 0:
                return None                                              # an interval whose lower end is above its upper end is not an interval
            return CI(v[0], v[1], v[2], n, float(d.get("level", 0.95)))
        if isinstance(d, bool) or d is None:
            return None
        x = float(d)
        return CI(x, x, x, 0, 1.0) if math.isfinite(x) else None
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class GateInputs:
    gate_id: str
    metrics: Dict[str, CI] = field(default_factory=dict)
    invariants: Dict[str, bool] = field(default_factory=dict)
    n_clusters: int = 0
    data_id: str = ""
    sources: Dict[str, str] = field(default_factory=dict)          # metric/invariant -> "S4" etc.
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"gate_id": self.gate_id, "metrics": {k: v.to_dict() for k, v in sorted(self.metrics.items())}, "invariants": dict(sorted(self.invariants.items())),
                "n_clusters": self.n_clusters, "data_id": self.data_id, "sources": dict(sorted(self.sources.items())), "notes": list(self.notes)}


# ------------------------------------------------------------------------------------------------------------------ collection
def _manifest(layout: RunLayout, stage: str) -> Optional[Dict[str, Any]]:
    """The manifest of a stage that finished (DONE) or was BLOCKED with a recorded reason; PENDING/RUNNING/FAILED/PAUSED/STALE contribute nothing, and neither
    does a manifest whose measurements were edited after it was written (fail closed)."""
    m = layout.load_manifest(stage)
    if m is None:
        return None
    return m if layout.status(stage) in (StageStatus.DONE, StageStatus.BLOCKED) and layout.evidence_intact(stage) else None


def _why_unusable(layout: RunLayout, stage: str) -> str:
    st = layout.status(stage)
    if st in (StageStatus.DONE, StageStatus.BLOCKED) and layout.load_manifest(stage) is not None and not layout.evidence_intact(stage):
        return "has a manifest whose metrics/invariants/claims were modified after it was written"
    return f"has not finished (status {st.value})"


def g1_invariants(layout: RunLayout) -> Tuple[Dict[str, bool], List[str]]:
    """The W0 invariants that an EXECUTED check supports.  Stand-in encoders and synthetic data evaluate none of them (gate stays BLOCKED)."""
    notes: List[str] = []
    s0 = layout.stage_dir("S0") / "audit.json"
    if not s0.exists() or _manifest(layout, "S0") is None:
        return {}, ["S0 has not finished (or its manifest was modified): no W0 invariant is evaluated"]
    src = (json.loads(s0.read_text()).get("source") or {})
    enc = str(src.get("encoder_id") or "")
    if not enc or enc == "synthetic" or enc.startswith("random-projection"):
        return {}, [f"encoder {enc or 'none'!r} is a stand-in, not the pinned frozen encoder: the W0 invariants are not evaluated"]
    pinned = bool(re.fullmatch(r".+@[0-9a-f]{12}#[0-9a-f]{12}", enc))
    out = {"encoder_revision_pinned": pinned, "weights_sha256_recorded": pinned}
    out["cache_receipts_verified"] = bool(src.get("store_merkle"))        # S0 opens the store with verify=True: a mismatch would have failed the stage
    gaps = src.get("provenance_gaps")
    if gaps is not None:
        out["feature_provenance_complete"] = int(gaps) == 0
    chk = layout.root / "preflight" / "resume_check.json"
    if chk.exists():
        r = json.loads(chk.read_text())
        if r.get("encoder_id") == enc:
            out["extraction_resumable_bitexact"] = bool(r.get("bitexact"))
        else:
            notes.append("preflight resume self-check was run with a different encoder: not used")
    else:
        notes.append("extraction_resumable_bitexact is evaluated by `preflight --deep`; no self-check record exists for this run")
    return out, notes


def collect_gate_inputs(layout: RunLayout) -> Dict[str, GateInputs]:
    s0 = _manifest(layout, "S0")
    if s0 is None:
        raise StageBlocked("no finished S0 in this run directory: nothing to collect")
    scope = (s0.get("scope") if isinstance(s0, Mapping) else None) or "smoke"
    data_id = f"{s0.get('data_hash', '')}/{(s0.get('metrics') or {}).get('partition_hash', '')}"
    out: Dict[str, GateInputs] = {}
    for gid in default_gate_specs():
        gi = GateInputs(gid, data_id=data_id)
        for st in METRIC_SOURCES.get(gid, ()):
            m = _manifest(layout, st)
            if m is None:
                gi.notes.append(f"{st} {_why_unusable(layout, st)}: its metrics are not supplied")
                continue
            for name, raw in ((m.get("metrics") or {}).get("gates", {}).get(gid, {})).items():
                ci = ci_from_dict(raw)
                if ci is None:
                    gi.notes.append(f"{st}: metric {name!r} is not a finite number: not supplied")
                elif name not in gi.metrics:
                    gi.metrics[name] = ci
                    gi.sources[name] = st
        merged: Dict[str, bool] = {}
        for st in INVARIANT_SOURCES.get(gid, ()):
            m = _manifest(layout, st)
            if m is None:
                gi.notes.append(f"{st} {_why_unusable(layout, st)}: its invariants are not evaluated")
                continue
            for k, v in (m.get("invariants") or {}).items():
                merged[k] = bool(v) if k not in merged else (merged[k] and bool(v))
                gi.sources[k] = st if k not in gi.sources else f"{gi.sources[k]}+{st}"
        for key, (g, st, name) in INVARIANT_ALIASES.items():
            if g == gid:
                m = _manifest(layout, st)
                if m is not None and name in (m.get("invariants") or {}):
                    merged[key.split(":")[1]] = bool(m["invariants"][name])
                    gi.sources[key.split(":")[1]] = f"{st}:{name}"
        if gid == "G1":
            inv, notes = g1_invariants(layout)
            for k, v in inv.items():
                merged[k] = v
                gi.sources[k] = "S0 audit / preflight"
            gi.notes += notes
        if gid == "G10" and scope == "smoke":
            # A smoke run has no real Stage 1B interface spec to conform against (B-001/B-009): the bundled-fixture
            # conformance check is plumbing only and must not turn G10 into a PASS.
            merged.pop("stage1b_conformance", None)
            gi.notes.append("stage1b_conformance is NOT evaluated in smoke scope (B-001/B-009): G10 stays BLOCKED")
        gi.invariants = merged
        gi.n_clusters = min((c.n_clusters for c in gi.metrics.values() if c.n_clusters > 0), default=0)
        if gid in GATE_NOTES:
            gi.notes.append(GATE_NOTES[gid])
        out[gid] = gi
    return out


# ------------------------------------------------------------------------------------------------------------------ specs
def load_specs(path: Optional[str | Path]) -> Dict[str, GateSpec]:
    """Frozen specs from a JSON file ``{gate_id: {"thresholds": {metric: number}, "min_clusters": n, "derivation": "preregistered:<id>" | "dev-derived:<id>"}}``.
    Gates absent from the file keep their unfrozen template.  ``GateSpec.freeze`` validates exactly-the-criteria and the derivation prefix."""
    specs = default_gate_specs()
    if path is None:
        return specs
    try:
        raw = json.loads(Path(path).read_text())
    except OSError as e:
        raise ConfigError(f"cannot read the gate spec file {path}: {e.strerror or e}") from e
    except ValueError as e:                                                             # json.JSONDecodeError and bad encodings
        raise ConfigError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: expected a JSON object {{gate_id: {{thresholds, min_clusters, derivation}}}}, got {type(raw).__name__}")
    unknown = set(raw) - set(specs)
    if unknown:
        raise ConfigError(f"unknown gate id(s) in {path}: {sorted(unknown)}")
    for gid, d in raw.items():
        if not isinstance(d, Mapping):
            raise ConfigError(f"{gid}: spec entry must be an object with thresholds, min_clusters and derivation")
        missing = {"thresholds", "min_clusters", "derivation"} - set(d)
        if missing:
            raise ConfigError(f"{gid}: spec entry needs {sorted(missing)}")
        if not isinstance(d["thresholds"], Mapping):
            raise ConfigError(f"{gid}: 'thresholds' must be a {{metric: number}} object")
        specs[gid] = specs[gid].freeze(d["thresholds"], d["min_clusters"], str(d["derivation"]))
    return specs


def spec_template(inputs: Mapping[str, GateInputs], specs: Optional[Mapping[str, GateSpec]] = None) -> Dict[str, Any]:
    """What a researcher fills in to freeze a gate: every criterion with its DEV measurement beside a null threshold.  Thresholds are NOT proposed here:
    a threshold derived from the number it is later compared with is exactly the tuning the gates exist to prevent."""
    specs = specs or default_gate_specs()
    out: Dict[str, Any] = {}
    for gid, sp in specs.items():
        if not sp.criteria:
            continue
        gi = inputs.get(gid)
        out[gid] = {"title": sp.title, "comparison": sp.comparison, "min_clusters": None, "derivation": "preregistered:<id> | dev-derived:<id>",
                    "criteria": {c.metric: {"op": c.op, "meaning": c.description,
                                            "dev_measurement": None if gi is None or c.metric not in gi.metrics else gi.metrics[c.metric].to_dict()}
                                 for c in sp.criteria},
                    "thresholds": {c.metric: None for c in sp.criteria}}
    return out


# ------------------------------------------------------------------------------------------------------------------ evaluation and output
def evaluate_run(layout: RunLayout, specs: Optional[Mapping[str, GateSpec]] = None, resolved_blockers: Sequence[str] = (), now: Optional[str] = None,
                 ) -> Tuple[Dict[str, GateReport], Dict[str, GateInputs]]:
    """One report per gate at the run's scope.  ``final-test`` is never produced here (that needs the vault: ``cli evaluate --partition test``)."""
    specs = dict(specs or default_gate_specs())
    inputs = collect_gate_inputs(layout)
    scope = (layout.load_manifest("S0") or {}).get("scope", "smoke")
    if scope == "final-test":
        raise ConfigError("run scope 'final-test' is reserved for the vault path; use scope smoke or development for validate")
    blockers = _open_blockers(resolved_blockers)
    reports: Dict[str, GateReport] = {}
    for gid, sp in specs.items():
        gi = inputs[gid]
        rep = evaluate_gate(sp, gi.metrics, gi.invariants, n_clusters=gi.n_clusters, scope=scope, data_id=gi.data_id, open_blockers=blockers, now=now,
                            declared_resolved=_declared(resolved_blockers))
        extra = tuple(f"collector: {n}" for n in gi.notes)
        reports[gid] = GateReport(**{**{k: getattr(rep, k) for k in rep.__dataclass_fields__}, "notes": tuple(rep.notes) + extra})
    return reports, inputs


def _declared(resolved: Iterable[str]) -> Tuple[str, ...]:
    return tuple(sorted({str(r).strip() for r in resolved if str(r).strip()}))


def render_markdown(reports: Mapping[str, GateReport], inputs: Mapping[str, GateInputs], specs: Mapping[str, GateSpec], resolved: Sequence[str] = ()) -> str:
    lines = ["# Gate reports (this run)", "",
             "Every verdict below is a **development/smoke** verdict (`counts_as_evidence = False`): no sealed TEST partition was read.",
             "A gate with criteria is BLOCKED until a spec with derived/preregistered thresholds is supplied (`validate --specs`).", "",
             "| gate | title | status | clusters | measured (CI) | reasons |", "|---|---|---|---|---|---|"]
    for gid, r in reports.items():
        gi = inputs[gid]
        meas = "; ".join(f"{k} = {v.estimate:.4g} [{v.lo:.4g}, {v.hi:.4g}]" for k, v in sorted(gi.metrics.items())) or "none"
        why = "; ".join(r.reasons)[:300].replace("|", "/")
        lines.append(f"| {gid} | {specs[gid].title} | **{r.status.value}** | {r.n_clusters} | {meas} | {why} |")
    lines += ["", "## Invariants", ""]
    for gid, r in reports.items():
        if r.invariants:
            lines.append(f"- **{gid}**: " + ", ".join(f"{k}={'?' if v is None else v}" for k, v in sorted(r.invariants.items())))
    declared = _declared(resolved)
    lines += ["", "## Open blockers (BLOCKERS.md)", ""] + [f"- {b}: {t}" for b, t in BLOCKERS.items() if b not in declared]
    if declared:
        lines += ["", "## Declared resolved by the operator (NOT verified by this tool)", ""] + [f"- {b}: {BLOCKERS[b]}" for b in declared]
    return "\n".join(lines) + "\n"


def write_reports(layout: RunLayout, reports: Mapping[str, GateReport], inputs: Mapping[str, GateInputs], specs: Optional[Mapping[str, GateSpec]] = None,
                  subdir: str = "", resolved_blockers: Sequence[str] = ()) -> Dict[str, Any]:
    specs = specs or default_gate_specs()
    d = layout.gates_dir / subdir if subdir else layout.gates_dir
    d.mkdir(parents=True, exist_ok=True)
    digests: Dict[str, str] = {}
    for gid, r in reports.items():
        body = {"report": r.to_dict(), "spec": specs[gid].to_dict(), "inputs": inputs[gid].to_dict(), "report_digest": r.digest()}
        atomic_write_text(d / f"{gid}.json", json.dumps(to_jsonable(body), indent=2, sort_keys=True, allow_nan=False))
        digests[gid] = r.digest()
    atomic_write_text(d / "GATES.md", render_markdown(reports, inputs, specs, resolved_blockers))
    declared = _declared(resolved_blockers)
    summary = {"statuses": {g: r.status.value for g, r in reports.items()}, "digests": digests, "digest": sha256_obj(digests)[:24],
               "scope": next(iter(reports.values())).scope if reports else None,
               "open_blockers": [b for b in sorted(BLOCKERS) if b not in declared], "declared_resolved": list(declared)}
    atomic_write_text(d / "SUMMARY.json", json.dumps(summary, indent=2, sort_keys=True))
    return summary

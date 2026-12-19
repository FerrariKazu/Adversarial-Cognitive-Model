"""G8 at scale (D-037): the SAME S8 comparison, with a real language model, on many DEV-eval episodes, under margins fixed BEFORE the run
(``configs/prereg/g8_margins_v1.json``).  Each model gets its own output directory under ``<run>/evaluation/g8_<tag>/<model>``; nothing in a stage directory
is touched and no sealed partition is involved.

Verdicts (defined in the pre-registration file, applied mechanically here; v2 = D-040):
    NONINFERIOR  every criterion (NLL, accuracy, spend) met, positive control passed, negative control flagged, episodes >= minimum, power at an equal gap >= 0.8,
                 fallback rate <= maximum
    NOT_SHOWN    powered and controlled, but a criterion was not met (the verdict lists which, with estimate, bound and limit; not a finding of inferiority)
    UNDERPOWERED too few episodes, low power, positive control not passed, negative control not flagged, or too many fallbacks
Changing a margin makes the run EXPLORATORY: it is still run, and the report is labelled so, with the hash of the pre-registration it departs from."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.hashing import atomic_write_text, sha256_bytes
from ..core.log import JsonlLogger
from .configs import ControllerConfig, RunConfig
from .context import RunLayout
from .evaluate import EvalContext
from .stage_active import run_s8

PREREG = Path(__file__).resolve().parents[2] / "configs" / "prereg" / "g8_margins_v2.json"      # v1 stays on record (D-037); v2 is D-040


def load_prereg(path: Optional[str | Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else PREREG
    raw = p.read_bytes()
    d = json.loads(raw)
    d["_sha256"] = sha256_bytes(raw)
    return d


def verdict(comp: Dict[str, Any], prereg: Dict[str, Any], exploratory: bool) -> Dict[str, Any]:
    gate = comp["noninferiority"]
    neg = comp["negative_control"]
    n = int(comp["n_episodes"])
    fb = comp["fallback"]["fallback_used"] / max(comp["fallback"]["decisions"], 1)
    reasons: List[str] = []
    powered = True
    if n < prereg["minimum_episodes"]:
        powered = False
        reasons.append(f"only {n} episodes (minimum {prereg['minimum_episodes']})")
    if not neg["flagged_by_the_gate"]:
        powered = False
        reasons.append("the negative control was not flagged at these margins and this sample size")
    pos = comp.get("positive_control")                                           # absent in v1-era comparison files
    pw = (comp.get("power") or {}).get("truly_equal")
    if pos is not None and not pos["passed_by_the_gate"]:
        powered = False
        reasons.append("the near-equivalent positive control was not passed by the gate at this sample size and these margins")
    need = (prereg.get("power_requirement") or {}).get("joint_power_at_equal_gap_must_be_at_least")
    if pw is not None and need is not None and pw["joint_power"] < need:
        powered = False
        reasons.append(f"power to pass a truly equal controller is {pw['joint_power']:.2f} at {n} episodes (needs {need}); about {pw['required_episodes']:.0f} episodes would be needed")
    if fb is not None and fb > prereg["maximum_fallback_rate"]:
        powered = False
        reasons.append(f"fallback rate {fb:.3f} above the maximum {prereg['maximum_fallback_rate']}")
    criteria = gate.get("criteria") or []
    unmet = [c for c in criteria if not c["met"]]
    if not powered:
        v = "UNDERPOWERED"
    elif gate["passed"]:
        v = "NONINFERIOR"
    else:
        v = "NOT_SHOWN"
        for c in unmet:
            reasons.append(f"{c['name']}: estimate {c['estimate']:+.4f}, {c['bound_kind']} bound {c['bound']:+.4f}, limit {c['limit']:+.4f} -> not met")
    return {"verdict": v, "reasons": reasons, "exploratory": exploratory, "episodes": n, "fallback_rate": fb, "gate_passed": bool(gate["passed"]),
            "negative_control_flagged": bool(neg["flagged_by_the_gate"]), "positive_control_passed": None if pos is None else bool(pos["passed_by_the_gate"]),
            "power_if_equal": None if pw is None else pw["joint_power"], "episodes_needed_for_80pct_power": None if pw is None else pw["required_episodes"],
            "criteria": criteria, "paired_spend": comp.get("paired_challenger_minus_deterministic", {}).get("spent")}


def run_g8(run_dir: str | Path, run_cfg: RunConfig, models: Sequence[Dict[str, str]], *, tag: str = "scale", n_episodes: Optional[int] = None,
           margin_nll: Optional[float] = None, margin_acc: Optional[float] = None, device: str = "cuda", dtype: str = "float16", local_files_only: bool = False,
           prereg_path: Optional[str | Path] = None, prompt_version: str = "v1", max_new_tokens: int = 160,
           enable_thinking: Optional[bool] = None, stop_rule: str = "model") -> Dict[str, Any]:
    """``models``: dicts with ``id`` (hub id or local path), ``revision`` (pinned commit) and optionally ``name``, ``prompt_version``, ``max_new_tokens``,
    ``enable_thinking`` (per-model values override the run-wide ones)."""
    layout = RunLayout(run_dir)
    prereg = load_prereg(prereg_path)
    nll = prereg["margins"]["nll"] if margin_nll is None else margin_nll
    acc = prereg["margins"]["accuracy"] if margin_acc is None else margin_acc
    spend = float(prereg["margins"].get("spend", 0.0))
    pc_rate = float((prereg.get("positive_control") or {}).get("rate", 0.10))
    exploratory = (nll != prereg["margins"]["nll"]) or (acc != prereg["margins"]["accuracy"]) or stop_rule == "enforced" or any(m.get("stop_rule") == "enforced" for m in models)
    frozen_copy = layout.root / "prereg" / Path(prereg_path or PREREG).name
    frozen_in_run = bool(frozen_copy.exists() and sha256_bytes(frozen_copy.read_bytes()) == prereg["_sha256"])
    base = run_cfg.stage_config("S8")
    ne = n_episodes if n_episodes is not None else max(base.n_episodes, prereg["minimum_episodes"])
    scope = (layout.load_manifest("S0") or {}).get("scope", "smoke")
    out_root = layout.root / "evaluation" / f"g8_{tag}"
    summary: Dict[str, Any] = {"prereg": {"id": prereg["id"], "sha256": prereg["_sha256"]}, "margins_used": {"nll": nll, "accuracy": acc, "spend": spend}, "exploratory": exploratory,
                               "prereg_frozen_in_this_run": frozen_in_run,
                               "scope": scope, "models": {}, "reading": "development evidence about one controller on one partition; says nothing about the sealed test"}
    for m in models:
        name = m.get("name") or (m.get("stand_in") or m["id"]).split("/")[-1]
        if m.get("stand_in"):                                                    # harness check without weights: rule_based | scripted
            cfg = base.with_overrides(model=m["stand_in"], n_episodes=int(ne), margin_nll=float(nll), margin_acc=float(acc), margin_spend=spend,
                                       positive_control_rate=pc_rate, stop_rule=m.get("stop_rule", stop_rule))      # type: ignore[assignment]
        else:
            cfg = base.with_overrides(model="local_lm", local_model_path=m["id"], local_model_revision=m["revision"], n_episodes=int(ne),
                                      margin_nll=float(nll), margin_acc=float(acc), margin_spend=spend, positive_control_rate=pc_rate, local_device=device, local_dtype=dtype,
                                      local_files_only=local_files_only, prompt_version=m.get("prompt_version", prompt_version),
                                      max_new_tokens=int(m.get("max_new_tokens", max_new_tokens)),
                                      enable_thinking=m.get("enable_thinking", enable_thinking),
                                      stop_rule=m.get("stop_rule", stop_rule))   # type: ignore[assignment]
        out = out_root / name
        ctx = EvalContext(layout, "S8", cfg, run_cfg.data_config(), run_cfg.seed, scope, JsonlLogger(out / "log.jsonl", echo=False, name=f"rhan.g8.{name}"), None, None,
                          run_cfg.name, out)
        try:
            outcome = run_s8(ctx)
            comp = json.loads((out / "controller_comparison.json").read_text(encoding="utf-8"))
            v = verdict(comp, prereg, exploratory)
            v["model_fingerprint"] = comp.get("model_fingerprint")
            v["status"] = getattr(outcome.status, "value", str(outcome.status))
            v["notes"] = list(outcome.notes)[:6]
        except Exception as e:  # noqa: BLE001 — one model failing must not hide the others
            v = {"verdict": "ERROR", "error": f"{type(e).__name__}: {e}"}
        summary["models"][name] = v
    atomic_write_text(out_root / "g8_summary.json", json.dumps(summary, indent=2, sort_keys=True))
    return summary

"""Build a ``rhan-replay/1`` document from a FINISHED ``Session`` (D-061).

A replay is a recording of what the system did, not a simulation of what it might do: every belief vector, decision, spend figure and ledger entry in it was produced by the
session.  Nothing in it is invented.  Geometry is decoration with an explicit provenance label (see ``geometry.py``).

The ledger section ships, for each entry, the exact string that was hashed (``prev|kind|index|canonical_json(body)``) so the viewer can recompute every SHA-256 in the browser and
re-check the chain.  The recorder re-verifies this itself and refuses to write a replay whose preimages do not reproduce their hashes.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.errors import RHANError
from ..core.hashing import canonical_json, sha256_bytes, sha256_obj
from .geometry import GeometryBackend, GeometryLayer, NullBackend, recenter

FORMAT = "rhan-replay/1"
MAX_STEPS_FOR_MASK = 30                    # coverage is stored as an int bitmask per point

AUTHORITY = [
    "REPLAY: a recording of one finished RHAN session. Nothing on this page is computed live.",
    "Belief, decision, spend and ledger entries are the session's own outputs. The decision comes from the belief rule, never from the planner or the language model.",
    "Geometry is decoration. It is never evidence, never enters the ledger and never changes a belief; its provenance is printed on the layer.",
    "Candidate views and the planner's choice are INFERRED audit records. Forecasts (if any) are PREDICTED. Only OBSERVED views are evidence.",
    "Confidence values are UNVALIDATED unless a calibration certificate is attached; this build ships none.",
]


class ReplayError(RHANError):
    """The session cannot be turned into a faithful replay."""


def _num(x: Any) -> Any:
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _frustum_mask(points: np.ndarray, center: Sequence[float], axis: Sequence[float], fov_deg: float) -> np.ndarray:
    c, a = np.asarray(center, np.float64), np.asarray(axis, np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    d = points.astype(np.float64) - c
    depth = d @ a
    cos = depth / (np.linalg.norm(d, axis=1) + 1e-12)
    return (depth > 1e-6) & (cos >= math.cos(math.radians(fov_deg / 2.0)))


def _ledger_section(session) -> Dict[str, Any]:
    led = session.ledger
    rep = led.verify()
    entries = []
    for e in led.entries:
        pre = f"{e['prev']}|{e['kind']}|{e['i']}|{canonical_json(e['body'])}"
        if sha256_bytes(pre.encode("utf-8")) != e["hash"]:
            raise ReplayError(f"ledger entry {e['i']}: the preimage does not reproduce its hash; refusing to write a replay that could not be verified")
        entries.append({"i": e["i"], "kind": e["kind"], "prev": e["prev"], "hash": e["hash"], "preimage": pre})
    return {"genesis": led.genesis, "head": led.head, "count": len(entries), "verified_by_recorder": bool(rep.ok), "entries": entries}


def _layer_cameras(layer):
    cams = getattr(layer, "cameras", None)
    if not cams:
        return None
    out = {}
    for k, v in (cams.items() if isinstance(cams, dict) else {}.items()):
        try:
            out[k] = np.asarray(v).tolist()
        except Exception:  # noqa: BLE001
            out[k] = v
    return out


def build_replay(session, decision: Any = None, *, title: str = "RHAN replay", geometry: Optional[GeometryBackend] = None, fov_deg: float = 45.0, budget: Optional[float] = None,
                 scope: str = "development", note: str = "", max_points: int = 12000) -> Dict[str, Any]:
    """``decision`` is the session's terminal decision (``session.finalize()`` result or ``DriveResult.decision``); it is computed here when omitted."""
    if session.n_observations == 0:
        raise ReplayError("the session has no observations")
    d = decision if decision is not None else session.finalize()
    sysm = session.system
    names = list(sysm.classes.names)
    hist = session.engine.history
    ev_entries = [e for e in session.ledger.entries if e["kind"] == "evidence"]
    if len(ev_entries) != session.n_observations:
        raise ReplayError("the ledger holds a different number of evidence entries than the session has observations")
    ledger = _ledger_section(session)

    steps: List[Dict[str, Any]] = []
    for st, ent in zip(session.step_log, ev_entries):
        snap = hist[st["snapshot_index"]]
        ctr = snap.contradiction if isinstance(snap.contradiction, dict) else {}
        osv = session.open_set_audit[st["k"]] if st["k"] < len(session.open_set_audit) else None
        steps.append({"k": st["k"], "frame_id": st["frame_id"], "cid": st["cid"], "cost": _num(st["cost"]), "spent": _num(st["spent"]), "camera": st["camera"],
                      "visibility": _num(st["visibility"]), "quality": _num(st["quality"]), "belief": [_num(v) for v in np.asarray(snap.belief, np.float64)],
                      "top": names[snap.top_class], "p_top": _num(snap.p_top), "n_eff": _num(snap.n_eff), "decision": snap.decision.value, "reasons": list(snap.decision_reasons),
                      "contradiction": (None if str(ctr.get("kind", "")).upper() in ("", "NONE", "CONSISTENT") else ctr.get("kind")), "reliability": snap.reliability.value, "open_set": osv, "ledger_entry": ent["i"], "belief_hash": snap.belief_hash})

    layer: Optional[GeometryLayer] = (geometry or NullBackend()).layer()
    geo: Dict[str, Any] = {"layers": [], "fov_deg": fov_deg}
    centres = np.array([st["camera"]["center"] for st in steps if st["camera"] is not None], np.float64).reshape(-1, 3)
    if layer is not None and layer.provenance != "SYNTHETIC_PLACEHOLDER":
        layer, c0, k0 = recenter(layer.downsample(max_points))      # real geometry fixes the frame; the cameras follow it
    elif len(centres):                                               # no geometry, or a placeholder: the cameras fix the frame
        c0 = centres.mean(0)
        k0 = 1.0 / (float(np.median(np.linalg.norm(centres - c0, axis=1))) or 1.0)
    else:
        c0, k0 = np.zeros(3), 1.0
    geo["camera_frame"] = {"centre": [round(float(v), 6) for v in c0], "scale": round(float(k0), 6), "note": "cameras and points are drawn in one normalised frame: (x - centre) * scale"}
    tf = lambda ctr: [round(float(v), 5) for v in (np.asarray(ctr, np.float64) - c0) * k0]
    for st in steps:
        if st["camera"] is not None:
            st["camera"] = {"center": tf(st["camera"]["center"]), "axis": [round(float(v), 5) for v in st["camera"]["axis"]]}
    cand_log = copy.deepcopy(session.candidate_log)            # never mutate the session's own audit
    for c in cand_log:
        for cd in c["candidates"]:
            if cd["center"] is not None:
                cd["center"] = tf(cd["center"])
    if layer is not None:
        pts = np.asarray(layer.points, np.float32)
        mask = np.zeros(len(pts), np.int64)
        for st in steps[:MAX_STEPS_FOR_MASK]:
            cam = st["camera"]
            if cam is not None:
                mask |= _frustum_mask(pts, cam["center"], cam["axis"], fov_deg).astype(np.int64) << st["k"]
        geo["layers"].append({"id": "L0", "label": layer.label, "provenance": layer.provenance, "backend": layer.backend, "note": layer.note, "n": int(len(pts)),
                              "points": [round(float(v), 4) for v in pts.reshape(-1)], "colors": None if layer.colors is None else [int(v) for v in np.asarray(layer.colors).reshape(-1)],
                              "coverage_mask": [int(m) for m in mask], "is_evidence": False,
                              "license_tag": layer.license_tag,
                              "cameras": _layer_cameras(layer)})

    final = {"decision": d.decision.value, "accepted_class": None if d.accepted_class is None else names[d.accepted_class] if isinstance(d.accepted_class, (int, np.integer)) else str(d.accepted_class),
             "reasons": list(d.reasons), "spent": _num(session.spent), "belief_hash": d.belief_hash, "ledger_head": session.ledger.head}
    cands = [{"step": c["step"], "proposed": c["proposed"], "kind": c["kind"], "candidates": c["candidates"]} for c in cand_log]
    doc = {"format": FORMAT, "badge": "REPLAY", "title": title, "scope": scope, "note": note,
           "source": {"session": session.id, "system": sysm.fingerprint_, "ledger_id": session.ledger.ledger_id},
           "classes": names, "budget": None if budget is None else _num(budget), "steps": steps, "candidates": cands, "final": final, "ledger": ledger, "geometry": geo,
           "authority": AUTHORITY, "limits": ["development scope: no gate has passed and the sealed test set was never opened",
                                              "the geometry layer, if any, is not part of the evidence"] + ([] if layer is None or layer.provenance != "SYNTHETIC_PLACEHOLDER"
                                                                                                          else ["the geometry shown is a SYNTHETIC PLACEHOLDER shape, not the object"])}
    from ..explain import explain_replay
    doc["explanation"] = explain_replay(doc)
    doc["content_sha256"] = sha256_obj({k: v for k, v in doc.items() if k != "content_sha256"})
    return doc


def validate_replay(doc: Dict[str, Any]) -> None:
    """Structural check used by tests and by the exporter; raises ReplayError."""
    if doc.get("format") != FORMAT:
        raise ReplayError(f"format must be {FORMAT!r}")
    for k in ("steps", "ledger", "final", "classes", "geometry", "authority", "badge"):
        if k not in doc:
            raise ReplayError(f"missing {k!r}")
    if doc["badge"] != "REPLAY":
        raise ReplayError("badge must be REPLAY")
    n = len(doc["classes"])
    for s in doc["steps"]:
        if len(s["belief"]) != n or abs(sum(v for v in s["belief"]) - 1.0) > 1e-3:
            raise ReplayError(f"step {s['k']}: belief must be a distribution over the classes")
    prev = doc["ledger"]["genesis"]
    for e in doc["ledger"]["entries"]:
        if e["prev"] != prev or sha256_bytes(e["preimage"].encode()) != e["hash"] or not e["preimage"].startswith(f"{e['prev']}|{e['kind']}|{e['i']}|"):
            raise ReplayError(f"ledger entry {e['i']} does not chain")
        prev = e["hash"]
    if prev != doc["ledger"]["head"]:
        raise ReplayError("ledger head mismatch")
    for L in doc["geometry"]["layers"]:
        if L.get("is_evidence") or "provenance" not in L:
            raise ReplayError("a geometry layer is never evidence and must carry a provenance")
    if doc.get("content_sha256") != sha256_obj({k: v for k, v in doc.items() if k != "content_sha256"}):
        raise ReplayError("content_sha256 does not match")

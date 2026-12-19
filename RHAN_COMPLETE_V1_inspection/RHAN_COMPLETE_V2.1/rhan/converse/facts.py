from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_ABSTAIN_DECISIONS = {"ABSTAIN", "REQUEST_EVIDENCE"}


@dataclass(frozen=True)
class Facts:
    decision: str
    accepted_class: Optional[str] = None
    top_class: str = ""
    belief: Dict[str, float] = field(default_factory=dict)
    n_eff: float = 0.0
    contradiction_views: List[int] = field(default_factory=list)
    unfamiliar_views: List[int] = field(default_factory=list)
    unfamiliar_part: bool = False
    views_taken: int = 0
    spent: float = 0.0
    budget: Optional[float] = None
    abstain_reasons: List[str] = field(default_factory=list)
    ledger_head: str = ""
    ledger_count: int = 0
    class_names: List[str] = field(default_factory=list)
    source_doc: Optional[dict] = None
    reliability: str = "UNVALIDATED"
    scope: str = "development"
    preregistration_status: str = "none"


def _is_session(source: Any) -> bool:
    return hasattr(source, "snapshot") and hasattr(source, "system")


def build_facts(source: Any) -> Facts:
    if _is_session(source):
        return _from_session(source)
    if isinstance(source, dict):
        return _from_replay(source)
    raise TypeError("build_facts expects a replay doc (dict) or a Session")


def _accepted_name(raw: Any, class_names: List[str]) -> Optional[str]:
    if raw is None or raw == "None":
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int) and 0 <= raw < len(class_names):
        return class_names[raw]
    return str(raw)


def _from_replay(doc: dict) -> Facts:
    final = doc.get("final", {}) or {}
    steps = doc.get("steps", []) or []
    last = steps[-1] if steps else {}
    belief_raw = last.get("belief", []) or []
    class_names = list(doc.get("classes", []) or [])
    belief: Dict[str, float] = {}
    for i, name in enumerate(class_names):
        if i < len(belief_raw):
            try:
                belief[name] = float(belief_raw[i])
            except (TypeError, ValueError):
                belief[name] = 0.0
    contradiction_views: List[int] = []
    unfamiliar_views: List[int] = []
    for s in steps:
        kind = s.get("contradiction")
        if kind and str(kind).upper() not in ("NONE", "CONSISTENT"):
            contradiction_views.append(int(s.get("k", 0)) + 1)
        osv = s.get("open_set")
        if isinstance(osv, dict):
            if osv.get("state") == "UNFAMILIAR" or osv.get("unfamiliar"):
                unfamiliar_views.append(int(s.get("k", 0)) + 1)
    top_class = last.get("top", "")
    if not top_class and class_names and belief:
        top_class = max(belief, key=lambda k: belief[k])
    accepted = _accepted_name(final.get("accepted_class"), class_names)
    decision = str(final.get("decision", last.get("decision", "ABSTAIN")))
    abstain = final.get("reasons", []) or []
    if not isinstance(abstain, list):
        abstain = [str(abstain)]
    # Reasons are abstain reasons only when the decision withholds.
    if decision not in _ABSTAIN_DECISIONS:
        abstain = []
    ledger = doc.get("ledger") or {}
    return Facts(
        decision=decision,
        accepted_class=accepted,
        top_class=str(top_class or ""),
        belief=belief,
        n_eff=float(last.get("n_eff", 0.0) or 0.0),
        contradiction_views=contradiction_views,
        unfamiliar_views=unfamiliar_views,
        unfamiliar_part=bool(last.get("unfamiliar_part", False)),
        views_taken=len(steps),
        spent=float(final.get("spent", last.get("spent", 0.0)) or 0.0),
        budget=(None if doc.get("budget") is None else float(doc.get("budget"))),
        abstain_reasons=[str(x) for x in abstain],
        ledger_head=str(ledger.get("head", final.get("ledger_head", "")) or ""),
        ledger_count=int(ledger.get("count", 0) or 0),
        class_names=class_names,
        source_doc=doc,
        reliability=str(doc.get("reliability", "UNVALIDATED")),
        scope=str(doc.get("scope", "development")),
        preregistration_status=str(doc.get("preregistration_status", "none")),
    )


def _from_session(session: Any) -> Facts:
    """Read facts from the real ``rhan.api.pipeline.Session`` attributes.

    Real Session fields used: ``system.classes.names``, ``ledger.head``,
    ``ledger.entries``, ``step_log``, ``spent``, ``engine.history``,
    ``open_set_audit``, ``snapshot``, and ``decide()``.  We call ``decide()``
    (read-only) rather than ``finalize()`` so a conversation can never append
    an integration note to the ledger.
    """
    system = session.system
    classes = getattr(system, "classes", None)
    class_names = list(getattr(classes, "names", []) or [])
    ledger = session.ledger
    ledger_head = str(getattr(ledger, "head", "") or "")
    ledger_count = int(len(getattr(ledger, "entries", []) or []))
    step_log = list(getattr(session, "step_log", []) or [])
    spent = float(getattr(session, "spent", 0.0) or 0.0)
    decision = session.decide()
    dec_str = str(getattr(getattr(decision, "decision", decision), "value", getattr(decision, "decision", "ABSTAIN")))
    accepted = getattr(decision, "accepted_class", None)
    accepted_str = _accepted_name(accepted, class_names)
    reasons = list(getattr(decision, "reasons", []) or [])
    if dec_str not in _ABSTAIN_DECISIONS:
        reasons = []
    top_class = str(getattr(decision, "top_class", "") or "")
    n_eff = float(getattr(decision, "n_eff", 0.0) or 0.0)
    belief: Dict[str, float] = {}
    snapshot = getattr(session, "snapshot", None)
    history = list(getattr(getattr(session, "engine", None), "history", []) or [])
    if snapshot is None and history:
        snapshot = history[-1]
    if snapshot is not None:
        b = getattr(snapshot, "belief", None)
        if b is not None:
            for i, name in enumerate(class_names):
                if i < len(b):
                    belief[name] = float(b[i])
        if not top_class:
            top_idx = getattr(snapshot, "top_class", None)
            if isinstance(top_idx, int) and 0 <= top_idx < len(class_names):
                top_class = class_names[top_idx]
    # Contradiction / unfamiliar view indices from the session's own logs.
    contradiction_views: List[int] = []
    unfamiliar_views: List[int] = []
    open_set_audit = list(getattr(session, "open_set_audit", []) or [])
    for st in step_log:
        k = int(st.get("k", 0))
        idx = st.get("snapshot_index")
        snap = history[idx] if isinstance(idx, int) and 0 <= idx < len(history) else None
        if snap is not None:
            ctr = getattr(snap, "contradiction", None)
            kind = ctr.get("kind") if isinstance(ctr, dict) else ctr
            if kind and str(kind).upper() not in ("NONE", "CONSISTENT"):
                contradiction_views.append(k + 1)
        if k < len(open_set_audit):
            if str(open_set_audit[k].get("state", "")).upper() == "UNFAMILIAR":
                unfamiliar_views.append(k + 1)
    source_doc = None
    try:
        if getattr(session, "n_observations", 0) > 0:
            from ..replay.recorder import build_replay
            source_doc = build_replay(session, decision)
    except Exception:
        source_doc = None
    return Facts(
        decision=dec_str,
        accepted_class=accepted_str,
        top_class=top_class,
        belief=belief,
        n_eff=n_eff,
        contradiction_views=contradiction_views,
        unfamiliar_views=unfamiliar_views,
        unfamiliar_part=bool(getattr(snapshot, "unfamiliar_part", False)) if snapshot is not None else False,
        views_taken=len(step_log),
        spent=spent,
        budget=None,
        abstain_reasons=[str(x) for x in reasons],
        ledger_head=ledger_head,
        ledger_count=ledger_count,
        class_names=class_names,
        source_doc=source_doc,
        reliability=str(getattr(decision, "reliability", "UNVALIDATED") or "UNVALIDATED"),
        scope="development",
        preregistration_status="none",
    )

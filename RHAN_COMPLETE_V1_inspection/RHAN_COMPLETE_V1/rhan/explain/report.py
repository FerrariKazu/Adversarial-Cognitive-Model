"""Deterministic plain-language account of a replay document.

Every sentence is a template filled from numbers already in the replay (belief, spend, decision, reasons, ledger head, open-set flags).  The text adds no knowledge; it exists so a
person who does not read belief vectors can see what happened and why.  A language model can be placed on top later for conversation, but this layer is the faithful one: it can be
diffed against the replay and is reproducible bit for bit.
"""
from __future__ import annotations

from typing import Any, Dict, List

NOTICE = "Generated from templates over the recorded session; it contains nothing that is not in the replay."

_DECISION_TEXT = {
    "ACCEPT": "The system accepted the identification: the evidence agreed strongly enough, and was reliable enough, to commit to one answer.",
    "ABSTAIN": "The system declined to commit to an answer. Abstaining is a valid outcome: the evidence did not meet the bar for a reliable identification.",
    "REVISE": "The system revised an earlier conclusion because later evidence disagreed with it.",
    "RETAIN": "The system kept its earlier conclusion because the new evidence did not give it a reason to change.",
    "REQUEST_EVIDENCE": "The system wanted more evidence before deciding.",
}


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def explain_replay(doc: Dict[str, Any]) -> Dict[str, Any]:
    steps, fin, names = doc["steps"], doc["final"], doc["classes"]
    first, last = steps[0], steps[-1]
    facts: List[Dict[str, Any]] = []
    para: List[str] = []

    def fact(key: str, value: Any) -> None:
        facts.append({"key": key, "value": value})

    ranked = sorted(range(len(names)), key=lambda i: -last["belief"][i])
    top, second = ranked[0], ranked[1] if len(ranked) > 1 else None
    para.append(f"The system looked at the part from {len(steps)} view{'s' if len(steps) != 1 else ''}. After the first view its leading answer was '{first['top']}' "
                f"({_pct(first['p_top'])}); after the last it was '{last['top']}' ({_pct(last['p_top'])})"
                + (f", with '{names[second]}' next at {_pct(last['belief'][second])}." if second is not None else "."))
    fact("views", len(steps)); fact("p_top_first", first["p_top"]); fact("p_top_last", last["p_top"]); fact("top_last", last["top"])
    moved = [s["k"] for s in steps[1:] if s["top"] != steps[s["k"] - 1]["top"]]
    if moved:
        para.append("The leading answer changed at view " + ", ".join(str(k + 1) for k in moved) + ": the extra views were not just confirming the first impression.")
    fact("leader_changes", len(moved))
    flashes = [s["k"] for s in steps if s.get("contradiction")]
    if flashes:
        para.append("At view " + ", ".join(str(k + 1) for k in flashes) + " the new evidence contradicted what had been seen before. The system treats that as a reason for caution, not as noise to average away.")
    fact("contradiction_views", flashes)
    unfam = [s["k"] for s in steps if s.get("open_set") and s["open_set"].get("state") == "UNFAMILIAR"]
    if unfam:
        para.append(f"{len(unfam)} of {len(steps)} views looked unlike anything the system was trained on, which blocks a confident identification of a part it may not know.")
    fact("unfamiliar_views", unfam)
    budget = doc.get("budget")
    para.append(f"Looking cost {last['spent']:.2f} units" + (f" of a budget of {budget}" if budget else "") + ".")
    fact("spent", last["spent"])
    para.append(_DECISION_TEXT.get(fin["decision"], f"Final decision: {fin['decision']}.")
                + (f" The accepted class is '{fin['accepted_class']}'." if fin.get("accepted_class") else ""))
    if fin.get("reasons"):
        para.append("Recorded reason(s): " + "; ".join(fin["reasons"]) + ".")
    para.append(f"Every piece of evidence is recorded in a hash-chained ledger of {doc['ledger']['count']} entries (head {doc['ledger']['head'][:12]}…); altering any entry breaks the chain, which this page can show.")
    para.append("These confidence figures are not yet validated against held-out test data" + (f"; this replay comes from {doc['scope']} scope" if doc.get("scope") else "") + ".")
    fact("decision", fin["decision"])
    headline = (f"ACCEPT: {fin['accepted_class']}" if fin["decision"] == "ACCEPT" and fin.get("accepted_class") else fin["decision"]) + f" after {len(steps)} view{'s' if len(steps) != 1 else ''}"
    return {"headline": headline, "paragraphs": para, "facts": facts, "notice": NOTICE}


def render_markdown(doc: Dict[str, Any]) -> str:
    e = doc.get("explanation") or explain_replay(doc)
    return "\n\n".join([f"# {doc['title']}", f"**{e['headline']}**", *e["paragraphs"], f"_{e['notice']}_"]) + "\n"

"""Behaviour summary of a controller audit log (``controller_audit.jsonl``).

The audit is a hash-chained event log: one line per controller decision.  This module answers the question the G8 spend criterion raises but
does not explain: *what does the model actually do?*  On the v4 run Granite 4.2 3B proposed ``observe`` 1,237 times and ``stop`` never; this
report makes that visible in one table (stop-proposal rate, how often an ``ACCEPT`` was ignored, fallback and parse-error counts).

Robust by construction: older audit files have no ``state`` block (the ``ignored ACCEPT`` rate is then ``None``, not 0), and a decision whose
primary proposal failed has ``primary: null``.  Nothing here reads labels; it is a read-only view of what the controller was shown and chose.
"""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _bodies(path: str | Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            body = rec.get("body", rec)
            if body.get("event", "controller_decision") == "controller_decision":
                out.append(body)
    return out


def summarize_records(bodies: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(bodies)
    n = len(rows)
    primary = [r for r in rows if r.get("primary")]
    chosen_kind = Counter(r["chosen"]["kind"] for r in rows)
    primary_kind = Counter(r["primary"]["kind"] for r in primary)
    sources = Counter(r["chosen"]["source"] for r in rows)
    reasons = [str(r.get("reason") or "") for r in rows]
    parse_err = sum(x.startswith("parse-error") for x in reasons)
    truncated = sum(x.startswith("parse-error") and ("unbalanced" in x or "no JSON object" in x or "still thinking" in x) for x in reasons)
    invalid = sum(x.startswith("invalid") for x in reasons)
    eps: "OrderedDict[str, List[str]]" = OrderedDict()
    for r in rows:
        eps.setdefault(r.get("episode", "?"), []).append(r["chosen"]["kind"])
    obs = [sum(k == "observe" for k in v) for v in eps.values()]
    with_state = [r for r in primary if isinstance(r.get("state"), dict)]
    accepted = [r for r in with_state if r["state"].get("decision") == "ACCEPT"]
    ignored = sum(r["primary"]["kind"] != "stop" for r in accepted)
    n_primary = len(primary)
    return {
        "decisions": n,
        "episodes": len(eps),
        "chosen_by_kind": dict(chosen_kind),
        "primary_proposals_by_kind": dict(primary_kind),
        "chosen_by_source": dict(sources),
        "stop_proposal_rate": (primary_kind.get("stop", 0) / n_primary) if n_primary else None,
        "fallback_used": sum(bool(r.get("fallback_used")) for r in rows),
        "fallback_rate": (sum(bool(r.get("fallback_used")) for r in rows) / n) if n else None,
        "parse_errors": parse_err,
        "truncated_replies": truncated,
        "invalid_proposals": invalid,
        "circuit_opened": any(bool(r.get("circuit_open")) for r in rows),
        "mean_observes_per_episode": (sum(obs) / len(obs)) if obs else None,
        "observes_per_episode_histogram": dict(sorted(Counter(obs).items())),
        "episodes_ending_in_stop": sum(v[-1] == "stop" for v in eps.values()),
        "decisions_with_state": len(with_state),
        "accept_states_seen": len(accepted) if with_state else None,
        "ignored_accept_rate": (ignored / len(accepted)) if accepted else None,
        "prompt_versions": dict(Counter(str(r.get("prompt_version")) for r in rows)),
    }


def summarize_audit(path: str | Path) -> Dict[str, Any]:
    """Summary of one audit file (see ``summarize_records``)."""
    return summarize_records(_bodies(path))


def format_summary(s: Dict[str, Any]) -> str:
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"
    lines = [f"decisions {s['decisions']} over {s['episodes']} episodes; chosen {s['chosen_by_kind']}; primary proposals {s['primary_proposals_by_kind']}",
             f"stop proposed in {pct(s['stop_proposal_rate'])} of primary proposals; episodes ending in a stop: {s['episodes_ending_in_stop']}/{s['episodes']}",
             f"observes per episode: mean {s['mean_observes_per_episode']}, histogram {s['observes_per_episode_histogram']}",
             f"ignored-ACCEPT rate: {pct(s['ignored_accept_rate'])} (ACCEPT states seen: {s['accept_states_seen']}; decisions with a state block: {s['decisions_with_state']})",
             f"fallbacks {s['fallback_used']} ({pct(s['fallback_rate'])}); parse errors {s['parse_errors']} (cut-off replies {s['truncated_replies']}); invalid {s['invalid_proposals']}; "
             f"circuit opened: {s['circuit_opened']}; prompt versions {s['prompt_versions']}"]
    return "\n".join(lines)

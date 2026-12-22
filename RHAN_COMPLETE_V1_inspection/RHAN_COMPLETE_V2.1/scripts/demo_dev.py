#!/usr/bin/env python3
"""Offline development demo: walk a few development sequences and the conversation layer.

Nothing here is a validated result. All facts come from the run files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List, Optional

QUESTIONS = [
    "What do you see?",
    "Why did the system accept or abstain?",
    "What would change your mind?",
]


def _banner() -> None:
    print("=" * 72)
    print("development scope: nothing here is a validated result")
    print("=" * 72)


def _find_system_eval(run_dir: Path) -> Optional[Path]:
    candidates = [
        run_dir / "evaluation" / "dev" / "system_eval.json",
        run_dir / "stages" / "S9_integrated" / "system_eval.json",
        run_dir / "system_eval.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    for p in run_dir.rglob("system_eval.json"):
        return p
    return None


def _find_traces_dir(run_dir: Path) -> Optional[Path]:
    candidates = [
        run_dir / "evaluation" / "dev" / "traces",
        run_dir / "stages" / "S9_integrated" / "traces",
        run_dir / "traces",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    for p in run_dir.rglob("traces"):
        if p.is_dir():
            return p
    return None


def _load_chat_model(key: Optional[str], cpu: bool) -> Any:
    if key is None:
        return None
    try:
        from rhan.converse.models import CHAT_MODELS, make_chat_model
    except Exception as e:
        print("WARN: cannot import converse models: %s" % e)
        return None
    spec = CHAT_MODELS.get(key)
    if spec is None:
        print("WARN: unknown chat model %s" % key)
        return None
    device = "cpu"
    if not cpu:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    try:
        return make_chat_model(spec, offline=True, device=device)
    except Exception as e:
        print("WARN: could not load chat model %s: %s" % (key, e))
        return None


def _class_names(run_dir: Path) -> List[str]:
    """Class names of the run (needed by the checker); empty when the system cannot be loaded."""
    try:
        from rhan.api.pipeline import RHANSystem
        return [str(c) for c in RHANSystem.from_run(run_dir).classes.names]
    except Exception as e:  # noqa: BLE001
        print("WARN: class names unavailable (%s); the checker cannot test class names" % type(e).__name__)
        return []


def facts_from_trace(doc: dict, class_names: List[str]):
    """Facts from a ``rhan-trace/1`` session trace (what the integrated stage writes).

    Only recorded values are used. A trace stores the top class and its probability, not the full belief
    vector, so the belief fact is just ``{top_class: p_top}``. Nothing is invented.
    """
    from rhan.converse.facts import Facts
    snaps = list(doc.get("snapshots") or [])
    last = snaps[-1] if snaps else {}
    decision = str(last.get("decision", "ABSTAIN"))
    top = str(last.get("top_class", "") or "")
    p_top = last.get("p_top")
    ledger = doc.get("ledger") or {}
    return Facts(
        decision=decision,
        accepted_class=top if decision == "ACCEPT" and top else None,
        top_class=top,
        belief=({top: float(p_top)} if top and p_top is not None else {}),
        n_eff=float(last.get("n_eff", 0.0) or 0.0),
        views_taken=len(doc.get("evidence") or []),
        spent=float(doc.get("spent", 0.0) or 0.0),
        abstain_reasons=[str(r) for r in (last.get("reasons") or [])] if decision != "ACCEPT" else [],
        ledger_head=str(ledger.get("head", "") or ""),
        ledger_count=int(ledger.get("count", 0) or 0),
        class_names=list(class_names),
        source_doc=doc,
        reliability=str(last.get("reliability", "UNVALIDATED") or "UNVALIDATED"),
        scope="development",
    )


def _obs_order(doc: Any) -> str:  # frame ids in the order they were observed
    if isinstance(doc, dict) and doc.get("format") == "rhan-trace/1":
        fr = [str(e.get("frame_id")) for e in (doc.get("evidence") or []) if isinstance(e, dict)]
        return ", ".join(fr) if fr else "(none)"
    if isinstance(doc, dict) and isinstance(doc.get("steps"), list):
        ks = [str(s.get("k")) for s in doc["steps"] if isinstance(s, dict)]
        return ", ".join(ks) if ks else "(none)"
    return "(not available)"


def run_demo(run_dir: Path, n: int, chat_key: Optional[str], cpu: bool) -> int:
    _banner()
    print("run_dir: %s" % run_dir)
    print("sequences: %d" % n)
    print("")

    from rhan.converse.facts import build_facts
    from rhan.converse.session import ConversationSession

    traces_dir = _find_traces_dir(run_dir)
    if traces_dir is None:
        print("ERROR: no traces directory found under %s" % run_dir)
        return 1

    trace_files = sorted(traces_dir.glob("*.json"))
    if not trace_files:
        print("ERROR: no trace files in %s" % traces_dir)
        return 1

    names = _class_names(run_dir)
    model = _load_chat_model(chat_key, cpu)
    print("chat model: %s" % (chat_key + " (experimental: the checker is heuristic and has let invented details through)" if model is not None else "none (deterministic templates only)"))

    shown = 0
    for tf in trace_files:
        if shown >= n:
            break
        try:
            doc = json.loads(tf.read_text(encoding="utf-8"))
        except Exception as e:
            print("SKIP %s: %s" % (tf.name, e))
            continue
        try:
            facts = facts_from_trace(doc, names) if doc.get("format") == "rhan-trace/1" else build_facts(doc)
        except Exception as e:
            print("SKIP %s: cannot build facts (%s)" % (tf.name, e))
            continue

        shown += 1
        print("-" * 72)
        print("sequence: %s" % tf.stem)
        print("observation order: %s" % _obs_order(doc))
        print("top class and its probability (the trace stores no full belief vector): %s" % ", ".join("%s=%.4f" % (k, v) for k, v in facts.belief.items()))
        print("views taken: %d | spent: %.3f | n_eff: %.3f" % (facts.views_taken, facts.spent, facts.n_eff))
        if facts.abstain_reasons:
            print("reasons: %s" % "; ".join(facts.abstain_reasons))
        print("decision: %s" % facts.decision)
        print("unfamiliar-part flag: not recorded in this trace (the open-set rule is evaluated in S10, not per session)")
        print("ledger head: %s" % facts.ledger_head)
        print("reliability: %s (scope=%s, prereg=%s)" % (
            facts.reliability, facts.scope, facts.preregistration_status))
        print("")

        session = ConversationSession(facts, model=model)
        for q in QUESTIONS:
            turn = session.ask(q)
            status = "PASSED THE HEURISTIC CHECKER (not a guarantee of truth)" if (turn.grounded and not turn.used_fallback) else "USED FALLBACK TEMPLATE"
            if getattr(turn, "model_error", False):
                status += " (the model call failed)"
            print("  Q: %s" % q)
            print("  -> %s" % status)
            txt = turn.text
            if len(txt) > 240:
                txt = txt[:240] + "..."
            print("     %s" % txt)
        print("")

    if shown == 0:
        print("ERROR: no usable sequences")
        return 1
    print("done: %d sequences" % shown)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="demo_dev")
    ap.add_argument("--run-dir", required=True, help="run directory")
    ap.add_argument("--sequences", type=int, default=3, help="number of development sequences")
    ap.add_argument("--chat", default=None, help="chat model key (optional)")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print("ERROR: run-dir not found: %s" % run_dir)
        return 1
    return run_demo(run_dir, args.sequences, args.chat, args.cpu)


if __name__ == "__main__":
    raise SystemExit(main())

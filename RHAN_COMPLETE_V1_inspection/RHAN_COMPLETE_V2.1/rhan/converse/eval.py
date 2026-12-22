"""Report-only "talk better" evaluation for the conversation layer (WP02).

30 questions x 5 decisions, per model.  Reports the fraction of replies that pass
the grounding checker unchanged vs the fraction that fall back to the template.
No threshold, no gate: this script only reports numbers.  Deterministic decoding
is the adapters' responsibility.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Sequence

from .facts import build_facts
from .checker import check_reply
from .session import ConversationSession
from .models import CHAT_MODELS, ChatModel, make_chat_model

DECISIONS = ("ACCEPT", "RETAIN", "REVISE", "REQUEST_EVIDENCE", "ABSTAIN")

QUESTIONS: List[str] = [
    # see (6)
    "What do you see?",
    "What is the top class?",
    "Describe the part.",
    "Tell me what you see in the evidence.",
    "What do you see: which class is leading?",
    "What does the evidence show?",
    # why (6)
    "Why was this decision made?",
    "What is the reason for the decision?",
    "Why did the system abstain or accept?",
    "Explain the reason behind this outcome.",
    "Why is the top class the leading one?",
    "Why? Give me the reasons recorded in the replay.",
    # change (6)
    "What would change your mind?",
    "What would change the decision? Which evidence would change it?",
    "What would change the outcome?",
    "What could change your mind here?",
    "What new evidence would change your mind?",
    "What would change the decision and make it different?",
    # next (6)
    "What should I do next?",
    "What is the next step?",
    "What next?",
    "What do you recommend?",
    "What to do after this decision?",
    "Recommend the next step.",
    # term (6)
    "What does n_eff mean?",
    "What does tau_accept mean?",
    "What does the term ledger head mean?",
    "Give me a definition of abstain.",
    "What does decision mean?",
    "What does the term belief mean?",
]


def _make_doc(decision: str, accepted_class: Optional[str]) -> Dict[str, Any]:
    classes = ["widget", "gadget", "bracket"]
    reasons = ["evidence disagrees"] if decision in ("ABSTAIN", "REQUEST_EVIDENCE") else []
    steps = [
        {"k": 0, "belief": [0.5, 0.3, 0.2], "top": "widget", "p_top": 0.5, "spent": 0.5,
         "contradiction": None, "open_set": None},
        {"k": 1, "belief": [0.62, 0.23, 0.15], "top": "widget", "p_top": 0.62, "spent": 1.0,
         "contradiction": None, "open_set": None},
        {"k": 2, "belief": [0.72, 0.18, 0.10], "top": "widget", "p_top": 0.72, "spent": 1.5,
         "contradiction": None, "open_set": None},
    ]
    return {
        "format": "rhan-replay/1",
        "badge": "REPLAY",
        "title": "eval replay",
        "scope": "development",
        "classes": classes,
        "budget": 5.0,
        "steps": steps,
        "final": {"decision": decision, "accepted_class": accepted_class,
                  "reasons": reasons, "spent": 1.5, "ledger_head": "a" * 64,
                  "belief_hash": "b" * 32},
        "ledger": {"head": "a" * 64, "count": 3, "genesis": "0" * 64, "entries": []},
        "reliability": "UNVALIDATED",
        "preregistration_status": "none",
    }


def build_eval_facts():
    out = []
    for dec in DECISIONS:
        accepted = "widget" if dec in ("ACCEPT", "RETAIN", "REVISE") else None
        out.append(build_facts(_make_doc(dec, accepted)))
    return out


def _other_decision(decision: str) -> str:
    for d in ("ACCEPT", "RETAIN", "REVISE", "REQUEST_EVIDENCE", "ABSTAIN"):
        if d != decision:
            return d
    return "ABSTAIN"


def _other_known_class(facts) -> Optional[str]:
    accepted = (str(facts.accepted_class).casefold() if facts.accepted_class is not None else None)
    for c in facts.class_names:
        if str(c).casefold() != accepted:
            return str(c)
    return None


def _planted_variants(facts, text: str) -> Dict[str, str]:
    variants: Dict[str, str] = {}
    # wrong decision
    wrong_dec = _other_decision(str(facts.decision))
    variants["wrong_decision"] = text + " The final decision is %s." % wrong_dec
    # wrong known class
    oc = _other_known_class(facts)
    if oc is not None:
        variants["wrong_known_class"] = text + " It is a %s." % oc
    # invented number
    variants["invented_number"] = text + " We used 999 samples."
    # invented view index
    variants["invented_view_index"] = text + " View 7 was taken."
    return variants


def _planted_catch(facts, text: str) -> Dict[str, bool]:
    out: Dict[str, bool] = {}
    for kind, variant in _planted_variants(facts, text).items():
        res = check_reply(variant, facts)
        out[kind] = not res.ok
    return out


def evaluate(models: Dict[str, ChatModel], facts_list=None, questions: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    facts_list = list(build_eval_facts() if facts_list is None else facts_list)
    questions = list(QUESTIONS if questions is None else questions)
    report: Dict[str, Any] = {"models": {}}
    for name, model in models.items():
        total = passed = fallback = 0
        generation_errors = 0
        lengths: List[int] = []
        planted_totals: Dict[str, int] = {}
        planted_caught: Dict[str, int] = {}
        planted_totals_model: Dict[str, int] = {}
        planted_caught_model: Dict[str, int] = {}
        for facts in facts_list:
            session = ConversationSession(facts, model=model)
            for q in questions:
                turn = session.ask(q)
                total += 1
                lengths.append(len(turn.text))
                if turn.used_fallback:
                    fallback += 1
                elif turn.grounded:
                    passed += 1
                if getattr(turn, "model_error", False):
                    generation_errors += 1
                # planted-error check on the reply actually shown (model reply or fallback text)
                catches = _planted_catch(facts, turn.text)
                for kind, caught in catches.items():
                    planted_totals[kind] = planted_totals.get(kind, 0) + 1
                    if caught:
                        planted_caught[kind] = planted_caught.get(kind, 0) + 1
                # planted-error check on raw model replies only
                raw = getattr(turn, "raw_reply", "") or ""
                if raw:
                    catches_m = _planted_catch(facts, raw)
                    for kind, caught in catches_m.items():
                        planted_totals_model[kind] = planted_totals_model.get(kind, 0) + 1
                        if caught:
                            planted_caught_model[kind] = planted_caught_model.get(kind, 0) + 1
        planted_report = {}
        for kind in planted_totals:
            t = planted_totals[kind]
            planted_report[kind] = {
                "total": t,
                "caught": planted_caught.get(kind, 0),
                "catch_fraction": (planted_caught.get(kind, 0) / t) if t else 0.0,
            }
        planted_report_model = {}
        for kind in planted_totals_model:
            t = planted_totals_model[kind]
            planted_report_model[kind] = {
                "total": t,
                "caught": planted_caught_model.get(kind, 0),
                "catch_fraction": (planted_caught_model.get(kind, 0) / t) if t else 0.0,
            }
        report["models"][name] = {
            "total": total,
            "passed_unchanged": passed,
            "fallback": fallback,
            "pass_fraction": (passed / total) if total else 0.0,
            "fallback_fraction": (fallback / total) if total else 0.0,
            "mean_length": (sum(lengths) / len(lengths)) if lengths else 0.0,
            "generation_errors": generation_errors,
            "generation_error_fraction": (generation_errors / total) if total else 0.0,
            "planted": planted_report,
            "planted_on_model_replies": planted_report_model,
        }
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rhan.converse.eval")
    ap.add_argument("--model", action="append", default=[], help="chat model key (repeatable)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--device", default="cpu", help="device for chat models (cpu or cuda)")
    args = ap.parse_args(argv)
    models: Dict[str, ChatModel] = {}
    for key in args.model:
        spec = CHAT_MODELS.get(key)
        if spec is None:
            print("ERROR: unknown model %s" % key, file=sys.stderr)
            return 1
        try:
            models[key] = make_chat_model(spec, offline=args.offline, device=args.device)
        except Exception as e:
            print("ERROR: %s" % e, file=sys.stderr)
            return 1
    if not models:
        print("ERROR: give --model KEY at least once", file=sys.stderr)
        return 1
    rep = evaluate(models)
    for name, r in rep["models"].items():
        if r["total"] > 0 and r.get("generation_errors", 0) == r["total"]:
            print("ERROR: every generation errored for model %s (%d/%d). "
                  "Not reporting as pass/fallback result." % (name, r["generation_errors"], r["total"]),
                  file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        for name, r in rep["models"].items():
            print("%s: pass=%.3f fallback=%.3f total=%d mean_len=%.1f" % (
                name, r["pass_fraction"], r["fallback_fraction"], r["total"], r["mean_length"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

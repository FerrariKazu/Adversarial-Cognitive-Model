#!/usr/bin/env python3
"""Exercise a small open language model as the W6 controller on a finished run's DEV replay sequences (blocker B-010).

What this does: loads the model you name (pinned to a revision), lets it *propose* the next action at every step of a few recorded DEV-eval sequences through the same guarded path
the system uses (strict JSON parsing, validator, circuit breaker, deterministic fallback), and reports how often it produced a usable proposal, how often the fallback had to step in,
what it proposed, and the model fingerprint. It writes nothing into the run directory.

What this does NOT do, and does not replace: it does not decide whether a model-driven controller may be used. That is the pre-registered non-inferiority gate (G8,
``rhan.controller.noninferiority_gate``) against the deterministic controller, with margins you fix in advance. Nothing here was run against real weights when it was written: this
workspace has no ``transformers`` and no model (B-010). Choose the model and check its licence yourself.

    python scripts/smoke_controller_llm.py --run-dir RUN --model-id ORG/NAME --revision COMMIT_HASH [--device cuda] [--dtype float16] [--local-files-only]
    python scripts/smoke_controller_llm.py --run-dir RUN --selftest         # a scripted stand-in model: checks this harness, says nothing about any real model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="a finished run (S0, S3, S4, S5, S7 DONE)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model-id", help="Hugging Face model id of a small open causal language model (you choose it and check its licence)")
    g.add_argument("--selftest", action="store_true", help="use a scripted stand-in model that answers with garbage then a valid proposal: tests this harness only")
    ap.add_argument("--revision", help="the exact model revision (commit hash); required with --model-id, so that the run is reproducible")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default=None, help="a torch dtype name, e.g. float16")
    ap.add_argument("--local-files-only", action="store_true", help="never contact the network (the weights must already be on this machine)")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--sequences", type=int, default=3, help="how many DEV-eval sequences to replay")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--max-views", type=int, default=6)
    ap.add_argument("--no-chat-template", action="store_true", help="disable the model's chat template (feed the prompt as plain text)")
    ap.add_argument("--out", default=None, help="write the report here as JSON (default: print only)")
    return ap


def make_model(a):
    if a.selftest:
        from rhan.controller.adapter import ScriptedModel
        return ScriptedModel(["this is not json", '{"kind": "observe", "target": 0, "rationale": "selftest"}', '{"kind": "stop", "rationale": "selftest"}'], name="selftest-scripted")
    from rhan.controller.adapter import HFCausalLMAdapter
    from rhan.core.errors import DependencyUnavailable
    try:
        return HFCausalLMAdapter(a.model_id, a.revision, device=a.device, dtype=a.dtype, local_files_only=a.local_files_only,
                                 use_chat_template=not a.no_chat_template)
    except DependencyUnavailable as e:
        raise SystemExit(f"error: {e}") from None


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.model_id and not a.revision:
        ap.error("--revision (an exact commit hash) is required with --model-id: an unpinned model makes the run irreproducible")
    from rhan.api.replay import drive
    from rhan.controller import GuardedController
    from rhan.controller.adapter import TextPromptController
    from rhan.core.errors import RHANError
    from rhan.orchestration.evaluate import dev_replay

    try:                                                              # the run is checked before a (possibly multi-gigabyte) model is loaded
        dr = dev_replay(a.run_dir, n_sequences=a.sequences, budget=a.budget, max_views=a.max_views)
    except RHANError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    model = make_model(a)
    controllers = []
    def _factory():
        c = TextPromptController(model, max_new_tokens=a.max_new_tokens)
        controllers.append(c)
        return GuardedController(c)
    dr.system.controller_factory = _factory
    episodes, proposals = [], []
    for key in dr.keys:
        res = drive(dr.system, dr.world(key), "plan")
        props = list(res.session.proposals)
        proposals += props
        episodes.append({"sequence": key, "acquired": res.cids, "spent": round(res.spent, 6), "stop": res.stop_reason, "decision": res.decision.decision.value,
                         "condition_hash": res.condition_hash, "n_proposals": len(props), "n_fallback": sum(bool(p["fallback_used"]) for p in props)})
    n = len(proposals)
    fb = sum(bool(p["fallback_used"]) for p in proposals)
    from collections import Counter
    why_fb = Counter(p.get("note", "") for p in proposals if p.get("fallback_used"))
    all_rej = []
    for c in controllers:
        all_rej.extend(getattr(c, "rejections", []))
    first_rej = [r.get("output_head") for r in all_rej[:5]]
    report = {"model": getattr(model, "fingerprint", lambda: {"name": model.name})(), "selftest": bool(a.selftest), "run_dir": str(a.run_dir), "sequences": len(episodes),
              "proposals": n, "fallbacks": fb, "fallback_rate": (fb / n) if n else None,
              "model_calls": getattr(model, "calls", None),
              "why_fallback": dict(why_fb), "first_rejections": first_rej,
              "sources": sorted({p["source"] for p in proposals}), "episodes": episodes,
              "reading": ("harness check only: the model is a scripted stand-in" if a.selftest else
                          "descriptive. Whether this model may drive the system is decided by the pre-registered non-inferiority gate (G8), not by this report"),
              "claims_nothing_about": "task performance, safety or non-inferiority"}
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

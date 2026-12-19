from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .facts import build_facts
from .session import ConversationSession
from .models import CHAT_MODELS, make_chat_model


def _force_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _turn_json(turn) -> str:
    return json.dumps({"text": turn.text, "grounded": turn.grounded,
                       "violations": turn.violations, "used_fallback": turn.used_fallback},
                      ensure_ascii=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _force_utf8_streams()
    ap = argparse.ArgumentParser(prog="python -m rhan.converse")
    ap.add_argument("replay", help="path to replay json")
    ap.add_argument("--model", default=None, help="chat model key")
    ap.add_argument("--ask", default=None, help="question to ask")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--offline", action="store_true", help="never touch the network")
    args = ap.parse_args(argv)

    path = Path(args.replay)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    facts = build_facts(doc)

    model = None
    if args.model:
        spec = CHAT_MODELS.get(args.model)
        if spec is None:
            print("ERROR: unknown model %s" % args.model, file=sys.stderr)
            return 1
        try:
            model = make_chat_model(spec, offline=args.offline)
        except Exception as e:
            print("ERROR: %s" % e, file=sys.stderr)
            return 1

    session = ConversationSession(facts, model=model)

    if args.ask:
        turn = session.ask(args.ask)
        if args.json:
            print(_turn_json(turn))
        else:
            sys.stdout.write(turn.text + "\n")
        return 0

    if args.json:
        print(json.dumps({"decision": facts.decision, "top_class": facts.top_class}, ensure_ascii=False))
        return 0

    if sys.stdin.isatty():
        while True:
            try:
                q = input("ask> ")
            except EOFError:
                break
            if q.strip().lower() in ("quit", "exit", "q"):
                break
            turn = session.ask(q)
            sys.stdout.write(turn.text + "\n")
            sys.stdout.flush()
        return 0

    print("decision=%s top=%s (use --ask)" % (facts.decision, facts.top_class))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

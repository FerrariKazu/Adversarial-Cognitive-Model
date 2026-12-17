#!/usr/bin/env python3
"""Print what a controller did, from its audit log:  python scripts/controller_audit_report.py <controller_audit.jsonl> [--json]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhan.controller.report import format_summary, summarize_audit  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audit")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    s = summarize_audit(a.audit)
    print(json.dumps(s, indent=2, sort_keys=True) if a.json else format_summary(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())

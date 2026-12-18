"""The audit trail: a session's hash-chained evidence ledger, its JSON trace, and what tampering looks like.

An episode is driven by the system's own planner against a recorded sequence, with the ledger persisted to disk.  Then
  * the ledger is re-opened from the file and verified (chain intact);
  * the JSON trace is written (evidence ids, belief hashes, ledger head, proposals);
  * one stored belief value is altered and the same verification FAILS - integrity is checkable by anyone holding the file (chain-only level: it detects
    edits, it does not by itself prove who wrote the file - an anchor or an authentication key adds that).

    python examples/evidence_trace.py --run-dir runs/smoke --out trace.json
"""
import json
import tempfile
from pathlib import Path

from _common import load, parse
from rhan.api.replay import drive
from rhan.ledger.ledger import EvidenceLedger


def main() -> None:
    args = parse(__doc__, sequences=3, extra=[(["--out"], dict(default=None, help="write the JSON trace here"))])
    dr = load(args.run_dir, args.sequences)
    key = dr.keys[0]
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "ledger.jsonl"
        res = drive(dr.system, dr.world(key), "plan", ledger_path=path)
        s = res.session
        print(f"episode {key}: acquired {res.cids} | {res.stop_reason} | final: {res.decision.decision.value}")
        reopened = EvidenceLedger(path, ledger_id=s.ledger.ledger_id).verify()
        print(f"re-opened from disk: ok={reopened.ok} entries={reopened.count} level={reopened.level} head={reopened.head[:16]}")
        trace = s.trace()
        print("trace format:", trace["format"], "| evidence:", len(trace["evidence"]), "| snapshots:", len(trace["snapshots"]), "| proposals:", len(trace["proposals"]))
        for e in trace["evidence"][:3]:
            print("  evidence", e["evidence_id"][:12], "frame", e["frame_id"], "provenance", e["provenance"], "| post-hoc probability vector:",
                  e["calibrated_vector_attached"], "| reliability status:", e["calibration_status"])
        if args.out:
            Path(args.out).write_text(json.dumps(trace, indent=2, sort_keys=True))
            print("trace written to", args.out)

        lines = path.read_text().splitlines()
        i = next(k for k, ln in enumerate(lines) if json.loads(ln)["kind"] == "integration")
        row = json.loads(lines[i])
        row["body"]["p_top"] = round(min(0.999999, float(row["body"]["p_top"]) + 0.05), 6)       # an edit nobody should be able to make unnoticed
        lines[i] = json.dumps(row, sort_keys=True, separators=(",", ":"))
        path.write_text("\n".join(lines) + "\n")
        bad = EvidenceLedger(path, ledger_id=s.ledger.ledger_id).verify()
        print(f"after editing entry {i}: ok={bad.ok}; first issue: {bad.issues[0] if bad.issues else None}")


if __name__ == "__main__":
    main()

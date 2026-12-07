"""Hash-chained, typed event log that can NEVER hold evidence.

Used for audit trails that must be tamper-evident but are not evidence: controller proposals (W6) and causal-experiment events (W7).
It is an ``EvidenceLedger`` constructed with ``allowed=()``: every ``append_evidence`` is refused by the provenance check, so a proposal
log cannot be mistaken for, or merged into, an evidence ledger.  Chain verification, anchors and optional HMAC are inherited.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .ledger import EvidenceLedger


class EventLog(EvidenceLedger):
    def __init__(self, path: Optional[str | Path] = None, log_id: str = "events", auth_key: Optional[bytes] = None,
                 anchor_path: Optional[str | Path] = None):
        super().__init__(path=path, ledger_id=f"events:{log_id}", allowed=(), auth_key=auth_key, anchor_path=anchor_path)

    def append_event(self, event_type: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if not event_type or not isinstance(event_type, str):
            raise ValueError("event_type must be a non-empty string")
        return self.append_note({"event": event_type, **body})

    def events(self, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
        out = [e["body"] for e in self.entries if e["kind"] == "note" and "event" in e["body"]]
        return [b for b in out if event_type is None or b["event"] == event_type]

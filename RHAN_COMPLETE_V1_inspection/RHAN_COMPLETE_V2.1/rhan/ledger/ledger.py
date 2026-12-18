"""Append-only, hash-chained evidence ledger.

Guarantees and their limits (read this before trusting a ledger):

* Each entry stores ``hash = sha256(prev_hash | kind | index | canonical_json(body))``.  Editing or
  deleting an entry in the middle breaks the chain: **accidental-corruption detection**.
* A chain stored next to its data does not authenticate it: an attacker who can write the file can
  recompute every hash ("re-chaining").  Truncation (dropping the newest entries) leaves a valid chain.
  Both are detected only against (a) an *anchor* (record count + head hash) stored somewhere the
  attacker cannot write, or (b) per-entry HMACs created with a secret key (**authentication**).
* ``verify()`` reports which level of assurance was actually achieved.
* Image bytes are verified against ``meta.image_sha256`` at append time when supplied, and can be
  re-verified later with a resolver; entries appended without bytes are marked ``binding=unverified``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import numpy as np

from ..core.errors import IntegrityError, LeakageError, ProvenanceError
from ..core.hashing import (atomic_write_text, canonical_json, constant_time_eq, hmac_sha256, sha256_bytes)
from ..core.provenance import Provenance
from ..core.types import EvidenceRecord
from .binding import ImageResolver, verify_binding

LEDGER_FORMAT = "rhan-ledger/1"


@dataclass(frozen=True)
class LedgerAnchor:
    ledger_id: str
    count: int
    head: str
    mac: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"ledger_id": self.ledger_id, "count": self.count, "head": self.head, "mac": self.mac}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "LedgerAnchor":
        return LedgerAnchor(d["ledger_id"], int(d["count"]), d["head"], d.get("mac"))


@dataclass
class VerificationReport:
    ok: bool
    count: int
    head: str
    level: str                       # "chain-only" | "anchored" | "authenticated"
    issues: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unverified_image_bindings: int = 0

    def raise_if_bad(self) -> None:
        if not self.ok:
            raise IntegrityError(f"ledger verification failed: {self.issues[:3]}")


def _entry_hash(prev: str, kind: str, index: int, body: Dict[str, Any]) -> str:
    return sha256_bytes(f"{prev}|{kind}|{index}|{canonical_json(body)}".encode("utf-8"))


class EvidenceLedger:
    """In-memory list of entries optionally mirrored to a JSONL file (fsync'd append)."""

    def __init__(self, path: Optional[str | Path] = None, ledger_id: str = "ledger",
                 allowed: Iterable[Provenance] = (Provenance.OBSERVED,), auth_key: Optional[bytes] = None,
                 require_image_binding: bool = False, anchor_path: Optional[str | Path] = None,
                 allow_oracle_masks: bool = False):
        self.allow_oracle_masks = allow_oracle_masks      # True only for a clearly separate oracle-ablation ledger
        self.path = Path(path) if path else None
        self.anchor_path = Path(anchor_path) if anchor_path else None
        self.ledger_id = ledger_id
        self.allowed: Set[Provenance] = set(allowed)
        if self.allowed - {Provenance.OBSERVED, Provenance.SIMULATED}:
            raise ProvenanceError("a ledger may only admit OBSERVED and/or SIMULATED records")
        self.auth_key = auth_key
        self.require_image_binding = require_image_binding
        self.entries: List[Dict[str, Any]] = []
        self.genesis = sha256_bytes(f"{LEDGER_FORMAT}|{ledger_id}".encode())
        if self.path and self.path.exists() and self.path.stat().st_size > 0:
            self._load_file()

    # ------------------------------------------------------------------ basics
    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else self.genesis

    def __len__(self) -> int:
        return len(self.entries)

    def anchor(self) -> LedgerAnchor:
        mac = hmac_sha256(self.auth_key, f"{self.ledger_id}|{len(self)}|{self.head}") if self.auth_key else None
        return LedgerAnchor(self.ledger_id, len(self), self.head, mac)

    # ------------------------------------------------------------------ appends
    def _append(self, kind: str, body: Dict[str, Any]) -> Dict[str, Any]:
        idx = len(self.entries)
        prev = self.head
        e = {"i": idx, "kind": kind, "prev": prev, "body": json.loads(canonical_json(body)),
             "hash": _entry_hash(prev, kind, idx, body)}
        if self.auth_key:
            e["mac"] = hmac_sha256(self.auth_key, e["hash"])
        self.entries.append(e)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
        if self.anchor_path:
            atomic_write_text(self.anchor_path, json.dumps(self.anchor().to_dict(), sort_keys=True))
        return e

    def append_evidence(self, record: EvidenceRecord, *, image_bytes: Optional[bytes] = None,
                        image_array: Optional[np.ndarray] = None) -> EvidenceRecord:
        """Append an evidence record; returns the canonical (ledger-resident) record."""
        if record.provenance not in self.allowed:
            raise ProvenanceError(f"ledger {self.ledger_id!r} admits {sorted(p.value for p in self.allowed)}; "
                                  f"refusing {record.provenance.value} record")
        if not self.allow_oracle_masks and record.meta.extra.get("mask_source") == "GROUND_TRUTH_ORACLE":
            raise LeakageError(f"ledger {self.ledger_id!r} refuses a record derived from ground-truth oracle masks "
                               f"(production ledgers never contain oracle-derived evidence)")
        binding = "unverified"
        if image_bytes is not None or image_array is not None:
            verify_binding(record.meta, image_bytes=image_bytes, image_array=image_array)
            binding = "verified_at_append"
        elif self.require_image_binding and record.provenance == Provenance.OBSERVED:
            raise IntegrityError("this ledger requires image bytes to bind each OBSERVED record")
        canon = record.canonical()
        self._append("evidence", {"record": canon.to_dict(), "binding": binding})
        return canon

    def append_integration(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """Log a belief revision (which evidence ids were integrated, rule id, resulting belief hash)."""
        return self._append("integration", event)

    def append_note(self, note: Dict[str, Any]) -> Dict[str, Any]:
        return self._append("note", note)

    # ------------------------------------------------------------------ reads
    def evidence_records(self, upto: Optional[int] = None) -> List[EvidenceRecord]:
        out = []
        for e in self.entries[: (upto if upto is not None else len(self.entries))]:
            if e["kind"] == "evidence":
                out.append(EvidenceRecord.from_dict(_restore_nd(e["body"]["record"])))
        return out

    def evidence_count(self, upto: Optional[int] = None) -> int:
        return sum(1 for e in self.entries[: (upto if upto is not None else len(self.entries))] if e["kind"] == "evidence")

    def integration_events(self) -> List[Dict[str, Any]]:
        return [e["body"] for e in self.entries if e["kind"] == "integration"]

    def integration_history_of(self, evidence_id: str) -> List[int]:
        """Indices of integration events that used ``evidence_id``."""
        return [i for i, e in enumerate(self.integration_events()) if evidence_id in e.get("evidence_ids", [])]

    # ------------------------------------------------------------------ persistence
    def _load_file(self) -> None:
        with open(self.path, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    self.entries.append(json.loads(line))
                except json.JSONDecodeError as ex:
                    raise IntegrityError(f"ledger file line {ln} is not valid JSON: {ex}") from ex

    @classmethod
    def load(cls, path: str | Path, ledger_id: str = "ledger", **kw) -> "EvidenceLedger":
        return cls(path=path, ledger_id=ledger_id, **kw)

    # ------------------------------------------------------------------ verification
    def verify(self, anchor: Optional[LedgerAnchor] = None, auth_key: Optional[bytes] = None,
               resolver: Optional[ImageResolver] = None) -> VerificationReport:
        issues: List[Dict[str, Any]] = []
        prev = self.genesis
        unverified = 0
        for i, e in enumerate(self.entries):
            if e.get("i") != i:
                issues.append({"type": "index_gap", "index": i, "found": e.get("i")})
            if e.get("prev") != prev:
                issues.append({"type": "chain_break", "index": i})
            h = _entry_hash(e.get("prev", ""), e.get("kind", ""), e.get("i", -1), e.get("body", {}))
            if not constant_time_eq(h, e.get("hash", "")):
                issues.append({"type": "hash_mismatch", "index": i})
            if auth_key is not None:
                if "mac" not in e or not constant_time_eq(hmac_sha256(auth_key, e.get("hash", "")), e["mac"]):
                    issues.append({"type": "mac_invalid", "index": i})
            prev = e.get("hash", "")
            if e.get("kind") == "evidence":
                if e["body"].get("binding") != "verified_at_append":
                    unverified += 1
                if resolver is not None:
                    rec = EvidenceRecord.from_dict(_restore_nd(e["body"]["record"]))
                    try:
                        b, arr = resolver(rec.meta)
                        if b is None and arr is None:
                            issues.append({"type": "image_unavailable", "index": i})
                        else:
                            verify_binding(rec.meta, image_bytes=b, image_array=arr)
                            if e["body"].get("binding") != "verified_at_append":
                                unverified -= 1
                    except IntegrityError as ex:
                        issues.append({"type": "image_hash_mismatch", "index": i, "detail": str(ex)})
        warnings: List[str] = []
        level = "chain-only"
        if anchor is not None:
            level = "anchored"
            if anchor.ledger_id != self.ledger_id:
                issues.append({"type": "anchor_ledger_id_mismatch"})
            if anchor.count != len(self.entries):
                issues.append({"type": "record_count_mismatch", "anchor": anchor.count, "ledger": len(self.entries),
                               "hint": "truncation or extension after the anchor was taken"})
            if not constant_time_eq(anchor.head, self.head):
                issues.append({"type": "head_hash_mismatch"})
            if auth_key is not None and anchor.mac is not None:
                if not constant_time_eq(hmac_sha256(auth_key, f"{anchor.ledger_id}|{anchor.count}|{anchor.head}"), anchor.mac):
                    issues.append({"type": "anchor_mac_invalid"})
        if auth_key is not None:
            level = "authenticated"
        if level == "chain-only":
            warnings.append("no anchor and no key: detects accidental corruption only; truncation and "
                            "re-chaining by a writer of the file are NOT detectable")
        if unverified:
            warnings.append(f"{unverified} evidence entries have image bytes that were never verified against the recorded hash")
        return VerificationReport(ok=not issues, count=len(self.entries), head=self.head, level=level,
                                  issues=issues, warnings=warnings, unverified_image_bindings=max(unverified, 0))


def _restore_nd(o: Any) -> Any:
    return o  # arrays are stored as {"__nd__": shape, "v": [...]} and parsed by ScoreSet.from_dict

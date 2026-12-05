"""Append-only audit JSONL with a SHA-256 hash chain and SQLite index."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhan_atlas.contracts import AuditEntry
from rhan_atlas.errors import IntegrityError, SchemaError
from rhan_atlas.observation.manager import RHAN_NAMESPACE
from rhan_atlas.serialization.canonical import (
    canonical_json_bytes,
    iter_jsonl,
    sha256_bytes,
    write_jsonl_line,
)


def audit_hash(prev_hash: str | None, entry_without_hash: Mapping[str, Any]) -> str:
    """``sha256(prev_hash || canonical_json(entry_without_hash))``."""

    prefix = (prev_hash or "").encode("ascii")
    return sha256_bytes(prefix + canonical_json_bytes(entry_without_hash))


@dataclass(frozen=True)
class AuditVerification:
    ok: bool
    entries: int
    last_hash: str | None
    error: str | None


class AuditLog:
    """Single-writer append-only audit log.

    The JSONL file is authoritative.  The SQLite database is a query index and
    never overrides the chain.  Any mismatch is an integrity error.
    """

    def __init__(self, path: str | Path, index_path: str | Path | None = None):
        self.path = Path(path)
        self.index_path = Path(index_path) if index_path is not None else self.path.with_suffix(".sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash: str | None = None
        self._next_sequence = 0
        self._db = sqlite3.connect(str(self.index_path))
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_index (
                sequence INTEGER PRIMARY KEY,
                audit_id TEXT NOT NULL UNIQUE,
                episode_id TEXT NOT NULL,
                entry_type TEXT NOT NULL,
                belief_version INTEGER,
                timestamp_ns INTEGER NOT NULL,
                hash TEXT NOT NULL,
                prev_hash TEXT,
                payload_json TEXT NOT NULL
            )
            """
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS audit_episode_idx ON audit_index(episode_id)")
        self._db.execute("CREATE INDEX IF NOT EXISTS audit_type_idx ON audit_index(entry_type)")
        self._db.commit()
        self._load_state()

    def _load_state(self) -> None:
        if not self.path.exists():
            return
        entries = list(iter_jsonl(self.path))
        if entries:
            last = entries[-1]
            self._next_sequence = int(last["sequence"]) + 1
            self._last_hash = last["hash"]

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "AuditLog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def append_event(
        self,
        entry_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        episode_id: str,
        timestamp_ns: int = 0,
        belief_version: int | None = None,
        audit_id: str | None = None,
    ) -> AuditEntry:
        sequence = self._next_sequence
        body = {
            "sequence": sequence,
            "timestamp_ns": timestamp_ns,
            "episode_id": episode_id,
            "entry_type": entry_type,
            "belief_version": belief_version,
            "payload": dict(payload or {}),
            "prev_hash": self._last_hash,
        }
        if audit_id is None:
            audit_id = str(
                uuid.uuid5(
                    RHAN_NAMESPACE,
                    "audit|"
                    + episode_id
                    + "|"
                    + str(sequence)
                    + "|"
                    + entry_type
                    + "|"
                    + str(timestamp_ns)
                    + "|"
                    + sha256_bytes(canonical_json_bytes(body["payload"])),
                )
            )
        body["audit_id"] = audit_id
        body["hash"] = audit_hash(self._last_hash, body)
        entry = AuditEntry.from_dict(body)
        self._write(entry)
        return entry

    def append(self, entry: AuditEntry | Mapping[str, Any]) -> AuditEntry:
        if isinstance(entry, Mapping) and "hash" not in entry:
            return self.append_event(
                str(entry.get("entry_type", "")),
                entry.get("payload"),
                episode_id=str(entry.get("episode_id", "")),
                timestamp_ns=int(entry.get("timestamp_ns", 0)),
                belief_version=entry.get("belief_version"),
                audit_id=entry.get("audit_id"),
            )
        record = entry if isinstance(entry, AuditEntry) else AuditEntry.from_dict(entry)
        if not isinstance(record, AuditEntry):
            raise SchemaError("append accepts AuditEntry or mapping")
        if record.sequence != self._next_sequence:
            raise IntegrityError(
                f"audit sequence {record.sequence} does not follow {self._next_sequence - 1}"
            )
        if record.prev_hash != self._last_hash:
            raise IntegrityError("audit prev_hash does not match the current chain head")
        body = record.to_dict()
        expected = body.pop("hash")
        if audit_hash(record.prev_hash, body) != expected:
            raise IntegrityError("audit entry hash mismatch")
        self._write(record)
        return record

    def _write(self, entry: AuditEntry) -> None:
        with self.path.open("ab") as handle:
            write_jsonl_line(handle, entry.to_dict())
        self._db.execute(
            "INSERT INTO audit_index VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry.sequence,
                entry.audit_id,
                entry.episode_id,
                entry.entry_type,
                entry.belief_version,
                entry.timestamp_ns,
                entry.hash,
                entry.prev_hash,
                canonical_json_bytes(entry.payload).decode("utf-8"),
            ),
        )
        self._db.commit()
        self._last_hash = entry.hash
        self._next_sequence = entry.sequence + 1

    def verify(self) -> AuditVerification:
        try:
            entries = list(iter_jsonl(self.path))
        except ValueError as exc:
            return AuditVerification(False, 0, None, str(exc))
        previous: str | None = None
        for index, raw in enumerate(entries):
            try:
                record = AuditEntry.from_dict(raw)
            except Exception as exc:
                return AuditVerification(False, len(entries), previous, f"invalid entry {index}: {exc}")
            if record.sequence != index:
                return AuditVerification(False, len(entries), previous, f"non-contiguous sequence at {index}")
            if record.prev_hash != previous:
                return AuditVerification(False, len(entries), previous, f"broken prev_hash at {index}")
            body = record.to_dict()
            expected = body.pop("hash")
            if audit_hash(previous, body) != expected:
                return AuditVerification(False, len(entries), previous, f"hash mismatch at {index}")
            previous = record.hash
        indexed = self._db.execute("SELECT COUNT(*) FROM audit_index").fetchone()[0]
        if indexed != len(entries):
            return AuditVerification(
                False, len(entries), previous, f"index count {indexed} != log count {len(entries)}"
            )
        for raw in entries:
            row = self._db.execute(
                "SELECT hash, payload_json FROM audit_index WHERE sequence = ?", (raw["sequence"],)
            ).fetchone()
            if row is None or row[0] != raw["hash"]:
                return AuditVerification(False, len(entries), previous, "index hash mismatch")
            if row[1] != canonical_json_bytes(raw["payload"]).decode("utf-8"):
                return AuditVerification(False, len(entries), previous, "index payload mismatch")
        return AuditVerification(True, len(entries), previous, None)

    def query(
        self,
        *,
        episode_id: str | None = None,
        entry_type: str | None = None,
    ) -> tuple[AuditEntry, ...]:
        clauses: list[str] = []
        params: list[Any] = []
        if episode_id is not None:
            clauses.append("episode_id = ?")
            params.append(episode_id)
        if entry_type is not None:
            clauses.append("entry_type = ?")
            params.append(entry_type)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = self._db.execute(
            "SELECT sequence FROM audit_index" + where + " ORDER BY sequence", params
        ).fetchall()
        by_sequence = {entry.sequence: entry for entry in map(AuditEntry.from_dict, iter_jsonl(self.path))}
        return tuple(by_sequence[row[0]] for row in rows)


__all__ = ["AuditLog", "AuditVerification", "audit_hash"]

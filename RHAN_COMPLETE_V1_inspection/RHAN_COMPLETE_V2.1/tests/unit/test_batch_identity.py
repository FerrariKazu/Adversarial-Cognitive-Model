"""Deterministic batch identity and backwards compatibility for stored refinement batches.

``make_batch`` records the identity scheme (``batch-identity/2``) and excludes the wall-clock
``created`` field from the id and content hash.  Artifacts written before the scheme existed
(``batch-identity/1``, and untagged ones produced by the earlier change) must remain readable and
verifiable, and their recorded batch ids must never be rewritten or silently reinterpreted.
"""
from __future__ import annotations

import json
from pathlib import Path


from rhan.orchestration.context import RunLayout
from rhan.refinement import (
    BATCH_IDENTITY_SCHEME,
    LEGACY_BATCH_IDENTITY_SCHEME,
    compute_batch_id,
    compute_content_hash,
    make_batch,
    plan_child,
    verify_batch,
)
from rhan.refinement import batch as B
from rhan.refinement.types import RefinementBatch

ROWS = [{"id": "r1", "sequence_id": "newseq", "label": "a"},
        {"id": "r2", "sequence_id": "newseq2", "label": "a"},
        {"id": "r3", "sequence_id": "newseq3", "label": "b"},
        {"id": "r4", "sequence_id": "newseq4", "label": "b"},
        {"id": "r5", "sequence_id": "newseq5", "label": "b"}]


def _make_parent(tmp_path: Path) -> Path:
    d = tmp_path / "run"
    d.mkdir()
    RunLayout(d).write_run({"name": "t"}, "cfg", 1, "t")
    (d / "stages").mkdir(exist_ok=True)
    (d / "splits.json").write_text(json.dumps({"TRAIN": ["s1"], "DEV": ["s2"], "CALIB": ["s3"], "TEST": ["s4"]}))
    return d


def test_same_spec_gives_same_id_at_different_times(tmp_path, monkeypatch):
    d = _make_parent(tmp_path)
    spec = {"rows": ROWS, "source": "unit-test", "rights": "cleared"}

    monkeypatch.setattr(B, "now_iso", lambda: "2026-12-23T10:00:00Z")
    b1 = make_batch(d, spec)
    monkeypatch.setattr(B, "now_iso", lambda: "2026-12-24T23:59:59Z")
    b2 = make_batch(d, spec)

    assert b1.source["created"] != b2.source["created"]
    assert b1.batch_id == b2.batch_id
    assert b1.content_hash == b2.content_hash
    assert b1.partition_hash_value == b2.partition_hash_value
    assert b1.identity_scheme == BATCH_IDENTITY_SCHEME == "batch-identity/2"
    assert verify_batch(b1)["ok"]


def test_new_batch_round_trips_through_json(tmp_path):
    d = _make_parent(tmp_path)
    b = make_batch(d, {"rows": ROWS, "source": "unit-test"})
    payload = b.to_dict()
    assert payload["identity_scheme"] == BATCH_IDENTITY_SCHEME
    loaded = RefinementBatch.from_dict(json.loads(json.dumps(payload)))
    assert loaded.batch_id == b.batch_id and loaded.content_hash == b.content_hash
    assert loaded.identity_scheme == BATCH_IDENTITY_SCHEME
    res = verify_batch(loaded)
    assert res["ok"] and res["identity_scheme"] == BATCH_IDENTITY_SCHEME
    assert res["batch_id_matches_computed"] is True


def test_legacy_scheme_1_artifact_stays_readable_and_verifiable(tmp_path):
    """An artifact written by the old code: 'created' included in both hashes, no scheme field."""
    d = _make_parent(tmp_path)
    old_source = {"source": "unit-test", "created": "2026-12-22T08:00:00Z"}
    rows = [{"id": "r1", "sequence_id": "newseq", "label": "a"},
            {"id": "r2", "sequence_id": "newseq2", "label": "a"},
            {"id": "r3", "sequence_id": "newseq3", "label": "b"},
            {"id": "r4", "sequence_id": "newseq4", "label": "b"},
            {"id": "r5", "sequence_id": "newseq5", "label": "b"}]
    # Build the legacy artifact with the legacy scheme, using the same partition as make_batch.
    current = make_batch(d, {"rows": rows, "source": "unit-test", "rights": "cleared"})
    legacy_id = compute_batch_id(old_source, "cleared", rows, scheme=LEGACY_BATCH_IDENTITY_SCHEME)
    legacy_content = compute_content_hash(old_source, "cleared", rows, current.splits,
                                          scheme=LEGACY_BATCH_IDENTITY_SCHEME)
    legacy_payload = {
        "batch_id": legacy_id,
        "parent_run_identity": current.parent_run_identity,
        "source": old_source,
        "rights_tag": "cleared",
        "rows": rows,
        "splits": current.splits,
        "salt": current.salt,
        "fractions": current.fractions,
        "partition_hash": current.partition_hash_value,
        "content_hash": legacy_content,
    }
    assert "identity_scheme" not in legacy_payload                       # old file shape
    loaded = RefinementBatch.from_dict(json.loads(json.dumps(legacy_payload)))
    assert loaded.batch_id == legacy_id and loaded.identity_scheme is None
    res = verify_batch(loaded)
    assert res["ok"], res
    assert res["identity_scheme"] == LEGACY_BATCH_IDENTITY_SCHEME
    # The new scheme would give a different id; the stored id is kept and not reinterpreted.
    assert res["expected_batch_id"] == legacy_id
    assert res["current_scheme_batch_id"] == compute_batch_id(old_source, "cleared", rows)
    assert res["current_scheme_batch_id"] != loaded.batch_id
    assert loaded.batch_id == legacy_id


def test_untagged_scheme_2_artifact_verifies_as_scheme_2(tmp_path):
    """A batch written by the 2.2.0 candidate: 'created' excluded, no scheme field."""
    d = _make_parent(tmp_path)
    b = make_batch(d, {"rows": ROWS, "source": "unit-test"})
    payload = b.to_dict()
    payload.pop("identity_scheme")
    loaded = RefinementBatch.from_dict(payload)
    res = verify_batch(loaded)
    assert res["ok"] and res["identity_scheme"] == BATCH_IDENTITY_SCHEME
    assert res["batch_id_matches_computed"] is True
    assert loaded.batch_id == b.batch_id


def test_explicit_batch_id_is_kept_and_verifies(tmp_path):
    d = _make_parent(tmp_path)
    b = make_batch(d, {"batch_id": "my-explicit-id", "rows": ROWS, "source": "unit-test"})
    assert b.batch_id == "my-explicit-id"
    res = verify_batch(RefinementBatch.from_dict(b.to_dict()))
    assert res["ok"] and res["batch_id"] == "my-explicit-id"
    assert res["batch_id_matches_computed"] is False
    assert res["current_scheme_batch_id"] == compute_batch_id(b.source, b.rights_tag, b.rows)
    assert res["current_scheme_batch_id"] != "my-explicit-id"


def test_declared_scheme_mismatch_is_rejected(tmp_path):
    d = _make_parent(tmp_path)
    b = make_batch(d, {"rows": ROWS, "source": "unit-test"})
    payload = b.to_dict()
    payload["identity_scheme"] = LEGACY_BATCH_IDENTITY_SCHEME        # false declaration
    res = verify_batch(RefinementBatch.from_dict(payload))
    assert res["ok"] is False and res["content_hash_ok"] is False
    payload = b.to_dict()
    payload["identity_scheme"] = "batch-identity/99"
    res = verify_batch(RefinementBatch.from_dict(payload))
    assert res["ok"] is False and "unknown" in res["reason"]


def test_tampered_content_is_rejected(tmp_path):
    d = _make_parent(tmp_path)
    b = make_batch(d, {"rows": ROWS, "source": "unit-test"})
    payload = b.to_dict()
    payload["rows"][0]["label"] = "changed"
    res = verify_batch(RefinementBatch.from_dict(payload))
    assert res["ok"] is False and res["content_hash_ok"] is False


def test_plan_child_writes_versioned_batch_and_reloads(tmp_path):
    d = _make_parent(tmp_path)
    child = plan_child(d, {"rows": ROWS, "source": "unit-test"}, margins=None)
    p = Path(str(d) + ".refinements") / child.child_run_id / "batches" / child.batches[0]["batch_id"] / "batch.json"
    saved = json.loads(p.read_text(encoding="utf-8"))
    assert saved["identity_scheme"] == BATCH_IDENTITY_SCHEME
    loaded = RefinementBatch.from_dict(saved)
    assert loaded.batch_id == child.batches[0]["batch_id"]
    assert verify_batch(loaded)["ok"]

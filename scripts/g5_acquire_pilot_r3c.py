"""Acquire images, masks and derived boxes for the R3c fresh (future) pilot."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import g5_acquire_development_supervision as acq

BASE = REPO_ROOT / "RHAN-ATLAS/14_VALIDATION"
PILOT_MANIFEST = BASE / "G5_RHAN_R3_FUTURE_PILOT_MANIFEST.json"
OUT_ACQ = BASE / "G5_R3C_PILOT_ACQUISITION.json"
OUT_ANN = BASE / "G5_R3C_PILOT_ANNOTATION_MANIFEST.json"

manifest = json.loads(PILOT_MANIFEST.read_text())
fetched_at = datetime.now(timezone.utc).isoformat()

all_seq_results = []
all_records = []
failures = []
for i, entry in enumerate(manifest["sequences"]):
    row = {
        "category": entry["category"],
        "sequence_id": entry["sequence_id"],
        "image_archive": entry["image_archive"],
        "split": "pilot",
    }
    try:
        res = acq.acquire_sequence(row, fetched_at=fetched_at, max_frames=8, include_images=True)
    except Exception as e:
        failures.append({"sequence_id": entry["sequence_id"], "error": str(e)})
        print(f"[{i+1}/100] FAIL {entry['sequence_id']}: {e}", flush=True)
        continue
    if "error" in res:
        failures.append({"sequence_id": entry["sequence_id"], "error": res["error"]})
        print(f"[{i+1}/100] ERR {entry['sequence_id']}: {res['error']}", flush=True)
        continue
    all_seq_results.append(res)
    for r in res["records"]:
        all_records.append(r)
    print(f"[{i+1}/100] {entry['sequence_id']}: frames={res['frame_count']} boxes={res['box_count']} empty={res['empty_masks']}", flush=True)

acq_manifest = {
    "schema": "rhan-atlas/g5-r3c-pilot-acquisition/v1",
    "status": "DEVELOPMENT_ONLY",
    "fetched_at_utc": fetched_at,
    "sequences": all_seq_results,
    "failures": failures,
    "totals": {
        "sequences": len(all_seq_results),
        "frames": len(all_records),
    },
}
OUT_ACQ.write_text(json.dumps(acq_manifest, indent=2, sort_keys=True) + "\n")

ann_records = []
for r in all_records:
    box = tuple(r["box_normalized"])
    ann_records.append({
        "sequence_id": r["sequence_id"],
        "frame_id": r["frame_id"],
        "category": r["category"],
        "partition": "pilot",
        "box": [float(x) for x in box],
        "box_provenance": "derived",
        "source": "mask-bbox-v1",
        "annotation_sha256": r.get("mask_sha256", "") or r.get("image_sha256", ""),
        "mask_sha256": r.get("mask_sha256"),
        "rule_sha256": None,
    })

import hashlib, json as J
from rhan_atlas.data.annotation_pipeline import BOX_DERIVATION_RULE, sha256_bytes, canonical_json_bytes
rule_sha = sha256_bytes(canonical_json_bytes(BOX_DERIVATION_RULE.to_dict()))
for ar in ann_records:
    ar["rule_sha256"] = rule_sha
    if not ar["annotation_sha256"]:
        ar["annotation_sha256"] = ar["mask_sha256"] or ""
    if not (len(ar["annotation_sha256"]) == 64):
        ar["annotation_sha256"] = hashlib.sha256(J.dumps(ar, sort_keys=True).encode()).hexdigest()

ann_manifest = {
    "schema": "rhan-atlas/g5-r3c-pilot-annotation-manifest/v1",
    "status": "DEVELOPMENT_ONLY",
    "records": ann_records,
    "record_count": len(ann_records),
    "sequence_count": len(set(r["sequence_id"] for r in ann_records)),
}
OUT_ANN.write_text(json.dumps(ann_manifest, indent=2, sort_keys=True) + "\n")
print("ACQUISITION DONE: sequences=", len(all_seq_results), "frames=", len(all_records), "failures=", len(failures))
PY
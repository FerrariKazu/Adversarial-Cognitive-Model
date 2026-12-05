"""Content-addressed manifest for the G5-v2 evaluator (F-13).

The preregistration must be able to name, by hash, the exact code that will
compute the gate, the tests that establish its conformance, the dependency set
it runs against, and the frame population it evaluates.  Before F-13 only the
first of those existed, as a field the owner had to fill in by hand.

This module builds a manifest over four components and verifies it:

* **evaluator sources** — the metric, matching, aggregation, bootstrap,
  acceptance, calibration, power and preregistration modules, the canonical
  serialization code they depend on, and the 64-query provenance/emission path;
* **conformance and oracle tests** — the test files that must pass for the
  evaluator to be considered conformant;
* **dependency lock** — an exact, pinned package list;
* **build configuration** — ``pyproject.toml``.

The manifest is deliberately *unfrozen*: adding the evaluator hash to the
preregistration is a separate step that may only happen once the source and
dependency set stop changing.  ``status`` records that distinction so a hash
computed today cannot be mistaken for a frozen one.

Manifest format
---------------
``G5_EVALUATOR_MANIFEST.sha256`` is a plain ``sha256sum`` file (paths relative to
the repository root, ``LC_ALL=C`` byte order), so ``sha256sum -c`` verifies it
without this module.  ``G5_EVALUATOR_MANIFEST.json`` carries the component
grouping, per-group root hashes, counts and status, and
``manifest_root_sha256`` over the canonical JSON of the entry list.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

EVALUATOR_MANIFEST_SCHEMA = "rhan-g5-evaluator-manifest/v1"
EVALUATOR_MANIFEST_STATUS = "UNFROZEN"

EVALUATOR_SOURCES: tuple[str, ...] = (
    "rhan_atlas/evaluation/acceptance.py",
    "rhan_atlas/evaluation/aggregation.py",
    "rhan_atlas/evaluation/ap_conventions.py",
    "rhan_atlas/evaluation/bootstrap.py",
    "rhan_atlas/evaluation/detection.py",
    "rhan_atlas/evaluation/detection_calibration.py",
    "rhan_atlas/evaluation/evaluator_manifest.py",
    "rhan_atlas/evaluation/g5_contract.py",
    "rhan_atlas/evaluation/power.py",
    "rhan_atlas/evaluation/preregistration.py",
    "rhan_atlas/evaluation/result_serialization.py",
    "rhan_atlas/inference/emission.py",
    "rhan_atlas/inference/provenance.py",
    "rhan_atlas/serialization/canonical.py",
    "rhan_atlas/serialization/checkpoint.py",
)

CONFORMANCE_TESTS: tuple[str, ...] = (
    "tests/test_rhan_atlas_g5_aggregation_reconciliation.py",
    "tests/test_rhan_atlas_g5_approved_contract.py",
    "tests/test_rhan_atlas_g5_category_balanced_bootstrap.py",
    "tests/test_rhan_atlas_g5_contract_remediation.py",
    "tests/test_rhan_atlas_g5_query_emission.py",
    "tests/test_rhan_atlas_g5_query_provenance.py",
    "tests/test_rhan_atlas_g5_tied_matching_oracle.py",
    "tests/test_rhan_atlas_g5_v2_evaluation.py",
    "tests/test_rhan_atlas_g5_v2_independent_audit.py",
    "tests/test_rhan_atlas_g5_v2_semantics_reference.py",
    "tests/test_rhan_atlas_oracle.py",
    "tests/test_rhan_atlas_preregistration_v2.py",
)

DEPENDENCY_LOCK = (
    "RHAN-ATLAS/13_AUDIT_AND_REPRODUCIBILITY/G5_EVALUATOR_DEPENDENCY_LOCK.json"
)
BUILD_CONFIG = "pyproject.toml"

MANIFEST_SHA_FILE = "RHAN-ATLAS/14_VALIDATION/G5_EVALUATOR_MANIFEST.sha256"
MANIFEST_JSON_FILE = "RHAN-ATLAS/14_VALIDATION/G5_EVALUATOR_MANIFEST.json"
FRAME_MANIFEST_SLOT = "frame_manifest_sha256"


class EvaluatorManifestError(ValueError):
    """Raised when the evaluator manifest is incomplete, stale or unreadable."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _require_file(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise EvaluatorManifestError(f"evaluator manifest component is missing: {relative}")
    return path


def _group_root(entries: Iterable[Mapping[str, str]]) -> str:
    payload = [dict(entry) for entry in entries]
    return sha256_bytes(canonical_json_bytes(payload))


@dataclass(frozen=True)
class EvaluatorEntry:
    path: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


def build_manifest(
    *, frame_manifest_sha256: str | None = None, root: str | Path | None = None
) -> dict:
    """Hash every manifest component and return the manifest payload.

    ``frame_manifest_sha256`` is recorded when a frame population is already
    fixed; it is intentionally allowed to be absent while the holdout is not
    constructed.  A frozen preregistration must supply it (see
    :mod:`rhan_atlas.evaluation.preregistration`).
    """

    base = Path(root) if root is not None else _repository_root()

    groups: dict[str, list[EvaluatorEntry]] = {}
    for name, paths in (
        ("evaluator_sources", EVALUATOR_SOURCES),
        ("conformance_tests", CONFORMANCE_TESTS),
        ("dependency_lock", (DEPENDENCY_LOCK,)),
        ("build_config", (BUILD_CONFIG,)),
    ):
        entries: list[EvaluatorEntry] = []
        for relative in paths:
            digest = sha256_bytes(_require_file(base, relative).read_bytes())
            entries.append(EvaluatorEntry(relative, digest))
        groups[name] = entries

    all_entries = [
        entry.to_dict()
        for name in sorted(groups)
        for entry in sorted(groups[name], key=lambda item: item.path)
    ]

    payload = {
        "schema": EVALUATOR_MANIFEST_SCHEMA,
        "status": EVALUATOR_MANIFEST_STATUS,
        "status_note": (
            "UNFROZEN. The evaluator hash may only be recorded as frozen in a "
            "preregistration once the source and dependency set stop changing "
            "and the conformance suite passes on the final bytes."
        ),
        "root": ".",
        "groups": {
            name: {
                "count": len(entries),
                "root_sha256": _group_root(
                    entry.to_dict() for entry in sorted(entries, key=lambda i: i.path)
                ),
                "entries": [entry.to_dict() for entry in entries],
            }
            for name, entries in sorted(groups.items())
        },
        "entry_count": len(all_entries),
        "manifest_root_sha256": sha256_bytes(canonical_json_bytes(all_entries)),
        FRAME_MANIFEST_SLOT: frame_manifest_sha256,
    }
    return payload


def manifest_sha256(payload: Mapping) -> str:
    return sha256_bytes(canonical_json_bytes(dict(payload)))


def render_sha256_file(payload: Mapping) -> str:
    """Render the ``sha256sum``-compatible form, sorted by path bytes."""

    entries = [
        entry
        for group in payload["groups"].values()
        for entry in group["entries"]
    ]
    lines = [
        f"{entry['sha256']}  {entry['path']}"
        for entry in sorted(entries, key=lambda item: item["path"].encode("utf-8"))
    ]
    return "\n".join(lines) + "\n"


def write_manifest(
    payload: Mapping,
    *,
    sha_path: str | Path = MANIFEST_SHA_FILE,
    json_path: str | Path = MANIFEST_JSON_FILE,
    root: str | Path | None = None,
) -> dict:
    base = Path(root) if root is not None else _repository_root()
    sha_file = base / sha_path
    json_file = base / json_path
    sha_file.parent.mkdir(parents=True, exist_ok=True)
    sha_file.write_text(render_sha256_file(payload), encoding="utf-8", newline="\n")
    json_file.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "sha256_file": str(sha_path),
        "json_file": str(json_path),
        "sha256_file_sha256": sha256_bytes(sha_file.read_bytes()),
        "manifest_root_sha256": payload["manifest_root_sha256"],
    }


def verify_manifest(
    payload: Mapping, *, root: str | Path | None = None
) -> dict:
    """Re-hash every component and compare against the recorded payload."""

    base = Path(root) if root is not None else _repository_root()
    problems: list[str] = []
    checked = 0
    for name, group in sorted(payload.get("groups", {}).items()):
        for entry in group["entries"]:
            relative, expected = entry["path"], entry["sha256"]
            path = base / relative
            if not path.is_file():
                problems.append(f"{name}: missing {relative}")
                continue
            actual = sha256_bytes(path.read_bytes())
            if actual != expected:
                problems.append(f"{name}: {relative} {actual} != {expected}")
            checked += 1
    rebuilt = build_manifest(
        frame_manifest_sha256=payload.get(FRAME_MANIFEST_SLOT), root=base
    )
    if rebuilt["manifest_root_sha256"] != payload.get("manifest_root_sha256"):
        problems.append(
            "manifest root mismatch: "
            f"{rebuilt['manifest_root_sha256']} != {payload.get('manifest_root_sha256')}"
        )
    return {
        "checked": checked,
        "problems": problems,
        "ok": not problems,
        "manifest_root_sha256": rebuilt["manifest_root_sha256"],
    }


__all__ = [
    "BUILD_CONFIG",
    "CONFORMANCE_TESTS",
    "DEPENDENCY_LOCK",
    "EVALUATOR_MANIFEST_SCHEMA",
    "EVALUATOR_MANIFEST_STATUS",
    "EVALUATOR_SOURCES",
    "EvaluatorEntry",
    "EvaluatorManifestError",
    "MANIFEST_JSON_FILE",
    "MANIFEST_SHA_FILE",
    "build_manifest",
    "manifest_sha256",
    "render_sha256_file",
    "verify_manifest",
    "write_manifest",
]

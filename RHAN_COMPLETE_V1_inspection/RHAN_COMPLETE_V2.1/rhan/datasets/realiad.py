"""Real-IAD dataset adapter (reader only)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.errors import DataAuditError, LeakageError

KNOWN_RESOLUTIONS = ("realiad_raw", "realiad_1024", "realiad_512", "realiad_256")

SAMPLE_KEY_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_")


class RealIADError(DataAuditError, LeakageError):
    """Typed error for Real-IAD reading/validation problems."""


@dataclass
class RealIADEntry:
    category: str
    sample_key: str
    camera: str
    path: str
    mask_path: Optional[str]
    status: str
    defect_code: Optional[str]
    split: str


@dataclass
class RealIADIndex:
    root: Path
    resolution: str
    setting: str
    json_dir: Path
    prefix: str
    entries: List[RealIADEntry] = field(default_factory=list)

    @classmethod
    def from_json_dir(cls, root, resolution, setting) -> "RealIADIndex":
        root = Path(root)
        if not root.exists() or not root.is_dir():
            raise RealIADError(f"root does not exist: {root}")
        if resolution not in KNOWN_RESOLUTIONS:
            raise RealIADError(f"unknown resolution: {resolution!r}")
        json_dir = _resolve_json_dir(root, setting)
        if not json_dir.exists() or not json_dir.is_dir():
            raise RealIADError(f"json dir not found: {json_dir}")
        json_files = sorted(json_dir.glob("*.json"))
        if not json_files:
            raise RealIADError(f"no category json files in {json_dir}")

        noisy = _is_noisy_fuiad(setting, json_dir)
        entries: List[RealIADEntry] = []
        prefix_seen: Optional[str] = None
        for jf in json_files:
            before = len(entries)
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                raise RealIADError(f"bad JSON {jf}: {e}")
            if not isinstance(data, dict):
                raise RealIADError(f"bad JSON {jf}: expected object")
            meta = data.get("meta")
            if not isinstance(meta, dict):
                raise RealIADError(f"missing meta in {jf}")
            prefix = meta.get("prefix")
            if prefix is None:
                raise RealIADError(f"missing meta.prefix in {jf}")
            if prefix != resolution:
                raise RealIADError(f"prefix {prefix!r} != resolution {resolution!r} in {jf}")
            if prefix_seen is None:
                prefix_seen = prefix
            normal_class = meta.get("normal_class", "OK")

            for split_name in ("train", "test"):
                rows = data.get(split_name)
                if rows is None:
                    continue
                if not isinstance(rows, list):
                    raise RealIADError(f"{split_name} is not a list in {jf}")
                for row in rows:
                    if not isinstance(row, dict):
                        raise RealIADError(f"entry is not an object in {jf}")
                    category = row.get("category")
                    image_path = row.get("image_path")
                    if not category:
                        raise RealIADError(f"empty category in {jf}")
                    if not image_path:
                        raise RealIADError(f"missing image_path in {jf}")
                    norm_path = str(image_path).replace("\\", "/")
                    full = root / prefix / norm_path
                    if not full.is_file():
                        raise RealIADError(f"missing image file: {full}")
                    mask_raw = row.get("mask_path", None)
                    norm_mask = None
                    if mask_raw is not None:
                        norm_mask = str(mask_raw).replace("\\", "/")
                        if not (root / prefix / norm_mask).is_file():
                            raise RealIADError(f"missing mask file: {root / prefix / norm_mask}")
                    anomaly_class = row.get("anomaly_class", normal_class)
                    m = SAMPLE_KEY_RE.search(norm_path)
                    if not m:
                        raise RealIADError(f"cannot parse sample key from {norm_path}")
                    sample_key = m.group(1)
                    cam_match = re.search(r"_C(\d+)_", norm_path)
                    camera = f"C{cam_match.group(1)}" if cam_match else ""
                    status = "OK" if anomaly_class == normal_class else "NG"
                    defect_code = None if status == "OK" else str(anomaly_class)

                    if split_name == "train" and status == "NG" and not noisy:
                        raise RealIADError(f"normal-only violation: NG entry in train ({norm_path})")

                    entries.append(RealIADEntry(
                        category=str(category),
                        sample_key=sample_key,
                        camera=camera,
                        path=norm_path,
                        mask_path=norm_mask,
                        status=status,
                        defect_code=defect_code,
                        split=split_name,
                    ))

            if len(entries) == before:
                raise RealIADError(f"empty category: {jf}")

        if not entries:
            raise RealIADError("no entries found")

        by_sample: Dict[str, set] = {}
        for e in entries:
            by_sample.setdefault(e.sample_key, set()).add(e.split)
        for sk, splits in by_sample.items():
            if len(splits) > 1:
                raise RealIADError(f"sample {sk!r} leaks across splits: {sorted(splits)}")

        cats = sorted({e.category for e in entries})
        for c in cats:
            if not any(e.category == c for e in entries):
                raise RealIADError(f"empty category: {c}")

        return cls(
            root=root,
            resolution=resolution,
            setting=str(setting),
            json_dir=json_dir,
            prefix=prefix_seen or resolution,
            entries=entries,
        )

    def categories(self) -> List[str]:
        return sorted({e.category for e in self.entries})

    def samples(self, category: str) -> dict:
        out: Dict[str, List[RealIADEntry]] = {}
        for e in self.entries:
            if e.category != category:
                continue
            out.setdefault(e.sample_key, []).append(e)
        return {k: sorted(v, key=lambda x: (x.camera, x.path)) for k, v in sorted(out.items())}

    def view_paths(self, sample) -> List[str]:
        if isinstance(sample, str):
            src = [e for e in self.entries if e.sample_key == sample]
        elif isinstance(sample, (list, tuple)):
            src = list(sample)
        else:
            src = [sample]
        out = []
        for item in src:
            if isinstance(item, RealIADEntry):
                out.append(item.path)
            elif isinstance(item, str):
                out.append(item)
        return out


def _resolve_json_dir(root: Path, setting) -> Path:
    s = str(setting)
    if (root / s).is_dir():
        return root / s
    aliases = {"mv": "realiad_jsons", "multi": "realiad_jsons", "sv": "realiad_jsons_sv",
               "single": "realiad_jsons_sv"}
    if s in aliases:
        return root / aliases[s]
    if s in ("0.0", "0.1", "0.2", "0.4"):
        return root / f"realiad_jsons_fuiad_{s}"
    if s.startswith("fuiad"):
        return root / f"realiad_jsons_{s}"
    cand = root / f"realiad_jsons_{s}"
    if cand.is_dir():
        return cand
    return root / s


def _is_noisy_fuiad(setting, json_dir: Path) -> bool:
    text = f"{setting} {json_dir.name}"
    m = re.search(r"fuiad[_-]?(\d+\.\d+)", text)
    if m:
        try:
            return float(m.group(1)) > 0.0
        except ValueError:
            return False
    return False


def iter_category_batches(index: "RealIADIndex", category: str, batch: int, resume_from=None):
    if batch <= 0:
        raise RealIADError("batch must be positive")
    entries = sorted(
        (e for e in index.entries if e.category == category),
        key=lambda e: (e.sample_key, e.camera, e.path),
    )
    start = 0
    if resume_from is not None:
        start = int(resume_from) * int(batch)
    i = start
    n = len(entries)
    while i < n:
        yield entries[i:i + batch]
        i += batch
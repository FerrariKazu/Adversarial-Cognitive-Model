#!/usr/bin/env python3
"""Owner-facing Kaggle runner for the G12 DINOv2 integration smoke (WP12b).

The owner supplies or approves a local ``.safetensors`` DINOv2 ViT-B/14
checkpoint and its expected SHA-256.  This runner validates the local file and
digest, records the pinned encoder revision / checkpoint metadata, and invokes
``scripts/g12_dinov2_smoke.py``.  It never downloads weights, never chooses a
checkpoint on the owner's behalf, and never starts the Kaggle pilot
automatically.  All outputs remain non-evidence; the G12 gate stays BLOCKED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rhan.core.errors import ConfigError, IntegrityError  # noqa: E402
from rhan.encoders.adapters import DINOV2_B14_REVISION  # noqa: E402

SMOKE_SCRIPT = ROOT / "scripts" / "g12_dinov2_smoke.py"


def _is_sha256(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())


def preflight_checkpoint(weights_path: str, expected_sha256: str) -> Dict[str, Any]:
    """Fail closed unless an explicit local .safetensors checkpoint and expected SHA are supplied."""
    if not weights_path:
        raise ConfigError("--weights is required: supply an owner-approved local .safetensors checkpoint")
    p = Path(weights_path)
    if not p.is_file():
        raise ConfigError(f"local checkpoint not found: {p}")
    if p.suffix.lower() != ".safetensors":
        raise ConfigError("only a local .safetensors checkpoint is accepted")
    expected = str(expected_sha256 or "").lower()
    if not _is_sha256(expected):
        raise ConfigError("--weights-sha256 must be a 64-character hex SHA-256 digest")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise IntegrityError(f"checkpoint SHA-256 mismatch: expected {expected}, got {actual}")
    return {
        "path": str(p),
        "resolved_path": str(p.resolve()),
        "size_bytes": int(p.stat().st_size),
        "sha256": actual,
        "expected_sha256": expected,
        "pinned_revision": DINOV2_B14_REVISION,
        "weights_downloaded_by_runner": False,
        "counts_as_evidence": False,
        "gate_status": "BLOCKED",
    }


def build_smoke_command(weights_path: str, *, expected_sha256: str, device: str = "auto",
                        image_size: int = 224, n_scenes: int = 2, min_coverage: float = 0.5,
                        seed: int = 7, cache_dir: Optional[str] = None,
                        out: Optional[str] = None) -> List[str]:
    """Validate the owner-supplied checkpoint and build the explicit smoke-script command."""
    preflight = preflight_checkpoint(weights_path, expected_sha256)
    if not SMOKE_SCRIPT.is_file():
        raise ConfigError(f"smoke script not found: {SMOKE_SCRIPT}")
    if int(image_size) < 14 or int(image_size) % 14 != 0:
        raise ConfigError("image_size must be a positive multiple of 14")
    if int(n_scenes) < 1:
        raise ConfigError("n_scenes must be at least 1")
    cmd: List[str] = [
        sys.executable,
        str(SMOKE_SCRIPT),
        "--weights", preflight["path"],
        "--weights-sha256", preflight["sha256"],
        "--device", str(device),
        "--image-size", str(int(image_size)),
        "--n-scenes", str(int(n_scenes)),
        "--min-coverage", str(float(min_coverage)),
        "--seed", str(int(seed)),
    ]
    if cache_dir is not None:
        cmd += ["--cache-dir", str(cache_dir)]
    if out is not None:
        cmd += ["--out", str(out)]
    return cmd


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True, default=None,
                    help="path to the owner-approved local .safetensors DINOv2 ViT-B/14 checkpoint")
    ap.add_argument("--weights-sha256", required=True, default=None,
                    help="expected 64-character SHA-256 of the owner-supplied checkpoint")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--image-size", type=int, default=224, help="square input size; multiple of 14")
    ap.add_argument("--n-scenes", type=int, default=2, help="number of generated toy scenes for the smoke")
    ap.add_argument("--min-coverage", type=float, default=0.5, help="low-coverage threshold in patches")
    ap.add_argument("--seed", type=int, default=7, help="toy scene generation seed")
    ap.add_argument("--cache-dir", default=None, help="optional persistent FeatureCache directory")
    ap.add_argument("--out", default=None, help="write the smoke JSON report here")
    ap.add_argument("--print-command-only", action="store_true",
                    help="print the validated smoke command and preflight metadata without executing it")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    try:
        preflight = preflight_checkpoint(args.weights, args.weights_sha256)
        cmd = build_smoke_command(
            args.weights, expected_sha256=args.weights_sha256, device=args.device,
            image_size=args.image_size, n_scenes=args.n_scenes, min_coverage=args.min_coverage,
            seed=args.seed, cache_dir=args.cache_dir, out=args.out)
    except (ConfigError, IntegrityError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("preflight: " + json.dumps({
        "checkpoint_path": preflight["path"],
        "checkpoint_sha256": preflight["sha256"],
        "expected_sha256": preflight["expected_sha256"],
        "pinned_revision": preflight["pinned_revision"],
        "weights_downloaded_by_runner": False,
        "counts_as_evidence": False,
        "gate_status": "BLOCKED",
    }, sort_keys=True))
    if args.print_command_only:
        print("command: " + " ".join(cmd))
        return 0
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    sys.exit(main())

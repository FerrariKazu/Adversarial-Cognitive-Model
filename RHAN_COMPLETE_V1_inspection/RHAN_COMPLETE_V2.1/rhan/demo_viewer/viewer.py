from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

from ..session_schema import Session, validate_session

ASSETS = Path(__file__).parent / "assets"
FILES = ("index.html", "style.css", "app.js", "replay.js", "three.module.js", "three.core.js",
         "three.webgpu.js", "three.tsl.js", "three.nodes.js",
         "gaussian-splat-lite.module.min.js",
         "THREE_LICENSE.txt", "GAUSSIAN_SPLAT_LITE_LICENSE.txt")


def export_viewer(session: Any, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = ASSETS / f
        if src.exists():
            shutil.copyfile(src, out / f)
    for sub in ("addons",):
        src_dir = ASSETS / sub
        if src_dir.exists():
            shutil.copytree(src_dir, out / sub, dirs_exist_ok=True)
    doc = session.to_dict() if hasattr(session, "to_dict") else session
    validate_session(doc)
    (out / "session.json").write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return out / "index.html"


"""Export a replay as a self-contained static page: ``index.html`` + vendored three.js + ``replay_data.js`` (the replay embedded, so the page works by double-click from disk).

three.js r149 (MIT, ``viewer_assets/THREE_LICENSE.txt``) is vendored as a classic script because ES modules cannot be loaded from ``file://``.  No network access is needed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

from .recorder import validate_replay

ASSETS = Path(__file__).parent / "viewer_assets"
FILES = ("index.html", "app.js", "style.css", "three.min.js", "THREE_LICENSE.txt")


def export_viewer(replay: Dict[str, Any], out_dir: str | Path) -> Path:
    validate_replay(replay)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copyfile(ASSETS / f, out / f)
    blob = json.dumps(replay, separators=(",", ":"), allow_nan=False)
    (out / "replay.json").write_text(blob, encoding="utf-8")
    (out / "replay_data.js").write_text("window.RHAN_REPLAY = " + blob.replace("</", "<\\/") + ";\n", encoding="utf-8")
    return out / "index.html"

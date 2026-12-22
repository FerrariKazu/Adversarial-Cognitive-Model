from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .control import read_json, write_json


class Registry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / "registry.json"

    def load(self) -> Dict[str, Any]:
        d = read_json(self.path)
        if not d:
            return {"active": {}, "history": []}
        d.setdefault("active", {})
        d.setdefault("history", [])
        return d

    def save(self, d: Dict[str, Any]) -> None:
        write_json(self.path, d)

    def active_child(self, parent_identity: str) -> Optional[str]:
        return self.load().get("active", {}).get(parent_identity)

    def set_active(self, parent_identity: str, child_id: Optional[str]) -> None:
        d = self.load()
        d["active"][parent_identity] = child_id
        d.setdefault("history", []).append({"parent": parent_identity, "child": child_id, "time": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())})
        self.save(d)

    def history(self, parent_identity: Optional[str] = None) -> List[Dict[str, Any]]:
        d = self.load()
        h = d.get("history", [])
        if parent_identity is not None:
            h = [x for x in h if x.get("parent") == parent_identity]
        return h

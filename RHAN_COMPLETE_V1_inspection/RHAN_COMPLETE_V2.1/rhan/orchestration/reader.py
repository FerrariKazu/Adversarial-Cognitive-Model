"""Read-only access to a run directory, with the helper names a stage context offers (``upstream_dir``, ``read_json``, ``load_npy``).

Everything that consumes a finished run (the inference API, the CLI's ``evaluate`` / ``export`` / ``verify-artifacts``, the examples) goes
through this class, so a stage that is STALE, FAILED or missing is refused in exactly one place and nothing here can change a run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from ..core.errors import StageBlocked
from ..core.types import ClassSpace
from .context import STAGE_ORDER, RunLayout, StageStatus


class RunReader:
    stage_id = "READER"

    def __init__(self, run_dir: str | Path):
        self.layout = RunLayout(run_dir)
        if not (self.layout.root / "stages").exists():
            raise StageBlocked(f"{run_dir} is not a run directory (no stages/ inside)")

    # ------------------------------------------------------------------ status
    def status(self, stage_id: str) -> StageStatus:
        return self.layout.status(stage_id)

    def is_done(self, stage_id: str) -> bool:
        return self.status(stage_id) == StageStatus.DONE

    def summary(self) -> Dict[str, str]:
        return {s: self.status(s).value for s in STAGE_ORDER}

    def require(self, *stage_ids: str) -> None:
        bad = {s: self.status(s).value for s in stage_ids if not self.is_done(s)}
        if bad:
            raise StageBlocked(f"these stages are not DONE in {self.layout.root}: {bad}")

    # ------------------------------------------------------------------ products (same names as StageContext)
    def upstream_dir(self, stage_id: str) -> Path:
        st = self.status(stage_id)
        if st != StageStatus.DONE:
            raise StageBlocked(f"stage {stage_id} is {st.value}, not DONE")
        return self.layout.stage_dir(stage_id)

    def read_json(self, stage_id: str, rel: str) -> Any:
        return json.loads((self.upstream_dir(stage_id) / rel).read_text(encoding="utf-8"))

    def load_npy(self, stage_id: str, rel: str) -> np.ndarray:
        return np.load(self.upstream_dir(stage_id) / rel)

    def stage_config(self, stage_id: str) -> Dict[str, Any]:
        return self.read_json(stage_id, "stage_config.json")

    # ------------------------------------------------------------------ data description (no feature arrays are loaded)
    def data_meta(self) -> Tuple[ClassSpace, Dict[str, Any]]:
        meta = json.loads((self.upstream_dir("S0") / "viewdata" / "viewdata.json").read_text(encoding="utf-8"))
        return ClassSpace(tuple(meta["classes"])), {"source": meta["source"], "encoder_id": meta["encoder_id"], "side": meta["side"],
                                                    "content_hash": meta["content_hash"], "n_rows": len(meta["seq_ids"])}

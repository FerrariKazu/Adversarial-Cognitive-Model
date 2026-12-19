"""A set of trained ``WorldModel`` members behind one ``predict`` (and its on-disk form).

One member gives the predicted (aleatoric) spread only; two or more add the disagreement between member means as the epistemic part.
``epistemic_available`` says which case you are in so that nothing downstream reports an epistemic number that does not exist.  The
CALIB-fitted ``scale`` (``ResidualScale``) multiplies the TOTAL predictive std; it stays UNVALIDATED until its coverage has been checked on
data it was not fitted on.  All outputs are PREDICTED quantities: plain arrays, never evidence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch

from ..core.hashing import atomic_write_text
from .data import Windows
from .predictor import PredictorConfig, WorldModel


class ModelSet:
    def __init__(self, members: Sequence[WorldModel], scale: float = 1.0, scale_fit_id: str = ""):
        if not members:
            raise ValueError("a ModelSet needs at least one trained member")
        self.members = list(members)
        self.scale, self.scale_fit_id = float(scale), scale_fit_id

    @property
    def cfg(self) -> PredictorConfig:
        return self.members[0].cfg

    @property
    def epistemic_available(self) -> bool:
        return len(self.members) > 1

    def predict(self, w: Windows, scaled: bool = False) -> Dict[str, Any]:
        outs = [m.predict_np(w) for m in self.members]
        means = np.stack([o[0] for o in outs])
        stds = np.stack([o[1] for o in outs])
        aleatoric_var = (stds ** 2).mean(0)
        epistemic_var = means.var(0) if len(outs) > 1 else np.zeros_like(aleatoric_var)
        total = np.sqrt(aleatoric_var + epistemic_var) * (self.scale if scaled else 1.0)
        return {"mean": means.mean(0), "std": total, "aleatoric_std": np.sqrt(aleatoric_var), "epistemic_std": np.sqrt(epistemic_var),
                "vis": np.mean([o[2] for o in outs], 0), "z": np.mean([o[3] for o in outs], 0), "epistemic_available": self.epistemic_available}

    # ------------------------------------------------------------------ persistence
    @property
    def predictor_kind(self) -> str:
        from .looped import LoopedPredictorConfig          # lazy: avoid import cost/cycles until needed
        return "looped" if isinstance(self.cfg, LoopedPredictorConfig) else "world_model"

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(self.members):
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, d / f"member_{i}.pt")
        atomic_write_text(d / "world_set.json", json.dumps({"predictor_kind": self.predictor_kind, "predictor": self.cfg.to_dict(),
                                                           "n_members": len(self.members), "scale": self.scale,
                                                           "scale_fit_id": self.scale_fit_id,
                                                           "provenance": "PREDICTED outputs only; reliability UNVALIDATED until intervals are checked on unseen data"},
                                                          indent=2, sort_keys=True))

    @staticmethod
    def load(directory: str | Path) -> "ModelSet":
        d = Path(directory)
        meta = json.loads((d / "world_set.json").read_text(encoding="utf-8"))
        kind = meta.get("predictor_kind", "world_model")          # old runs have no field -> world_model
        if kind == "world_model":
            cfg = PredictorConfig.from_dict(meta["predictor"])
            factory = WorldModel
        elif kind == "looped":
            from .looped import LoopedPredictor, LoopedPredictorConfig
            cfg = LoopedPredictorConfig.from_dict(meta["predictor"])
            factory = LoopedPredictor
        else:
            raise ValueError(f"unknown predictor_kind {kind!r} in world_set.json")
        members = []
        for i in range(int(meta["n_members"])):
            m = factory(cfg)
            m.load_state_dict(torch.load(d / f"member_{i}.pt", map_location="cpu", weights_only=True))
            members.append(m.eval())
        return ModelSet(members, meta["scale"], meta.get("scale_fit_id", ""))

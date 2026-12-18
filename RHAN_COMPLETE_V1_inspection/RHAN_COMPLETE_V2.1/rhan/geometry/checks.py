"""Environment check for the LoopMap backend (WP03)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..core.errors import RHANError


def check_loopmap() -> dict:
    name = "loopmap"
    detail_parts = []
    status = "ok"
    fix = ""

    # python version
    py = "%d.%d.%d" % sys.version_info[:3]
    detail_parts.append("python=%s" % py)

    # torch + cuda
    torch = None
    try:
        import torch as _t
        torch = _t
        detail_parts.append("torch=%s" % getattr(_t, "__version__", "?"))
    except Exception as e:  # noqa: BLE001
        detail_parts.append("torch=MISSING")
        return {"name": name, "status": "fail",
                "detail": "; ".join(detail_parts), "fix": "pip install torch (CUDA build)"}

    cuda_ok = False
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        cuda_ok = False
    detail_parts.append("cuda=%s" % cuda_ok)
    if not cuda_ok:
        status = "fail"
        fix = "install a CUDA build of torch or run on a GPU machine"

    # free VRAM
    free_mb = None
    if cuda_ok:
        try:
            free = torch.cuda.get_device_properties(0).total_memory
            used = torch.cuda.memory_allocated(0)
            free_mb = (free - used) // (1024 * 1024)
        except Exception:  # noqa: BLE001
            free_mb = None
    if free_mb is not None:
        detail_parts.append("free_vram_mb=%d" % free_mb)
        if free_mb < 2048 and status != "fail":
            status = "warn"
            if not fix:
                fix = "free GPU memory; LoopMap needs ~2.2 GB peak"

    # loopmap importable + version
    lm = None
    try:
        import loopmap as _lm
        lm = _lm
        ver = getattr(_lm, "__version__", "unknown")
        detail_parts.append("loopmap=%s" % ver)
    except Exception:  # noqa: BLE001
        detail_parts.append("loopmap=MISSING")
        if status != "fail":
            status = "skip"
        if not fix:
            fix = ("pip install the gated LoopMap package (facebook/loopmap) and run `rhan doctor`; "
                   "see https://github.com/facebookresearch/loopmap")
    # weights reachable (local path or HF cache; never downloads)
    weights_ok = False
    ckpt_env = os.environ.get("RHAN_TEST_LOOPMAP_CKPT") or os.environ.get("LOOPMAP_CHECKPOINT")
    if ckpt_env:
        if Path(ckpt_env).exists():
            weights_ok = True
            detail_parts.append("weights=local:%s" % Path(ckpt_env).name)
        else:
            detail_parts.append("weights=MISSING(local)")
    else:
        # check HF cache without downloading
        try:
            from huggingface_hub import try_to_load_from_cache  # noqa: WPS433
            res = try_to_load_from_cache("facebook/loopmap", "model.safetensors")
            if res is not None and not isinstance(res, Exception) and Path(res).exists():
                weights_ok = True
                detail_parts.append("weights=hf-cache")
            else:
                detail_parts.append("weights=not-cached")
        except Exception:  # noqa: BLE001
            detail_parts.append("weights=unknown (huggingface_hub not available)")
    if not weights_ok and lm is not None:
        if status not in ("fail",):
            status = "warn" if status == "ok" else status
        if not fix:
            fix = "download weights via huggingface-cli (gated; needs HF token) or set LOOPMAP_CHECKPOINT"

    # HF token present (boolean only)
    hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    detail_parts.append("hf_token_present=%s" % hf_token)
    if not hf_token and not weights_ok:
        if not fix:
            fix = "set HF_TOKEN (token value never printed)"

    # quantised mode selected
    detail_parts.append("memory_efficient=auto")

    if status == "ok" and not fix:
        fix = "none"
    return {"name": name, "status": status, "detail": "; ".join(detail_parts), "fix": fix}
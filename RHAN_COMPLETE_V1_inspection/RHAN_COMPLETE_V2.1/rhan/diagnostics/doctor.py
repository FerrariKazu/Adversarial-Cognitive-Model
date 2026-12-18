"""``rhan doctor``: environment and component checks (WP04).

A check is any callable returning a dict ``{name, status, detail, fix}``
with ``status`` in ``{ok, warn, fail, skip}``.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

__all__ = ["run_doctor", "run_checks", "collect_checks", "doctor_main",
           "render_table", "CORE_CHECKS"]

_STATUS = {"ok", "warn", "fail", "skip"}


def _norm(r: Any, fallback_name: str = "check") -> Dict[str, Any]:
    if not isinstance(r, dict):
        r = {"name": fallback_name, "status": "fail",
             "detail": f"check returned {type(r).__name__}", "fix": ""}
    out = {
        "name": str(r.get("name", fallback_name)),
        "status": str(r.get("status", "fail")),
        "detail": str(r.get("detail", "")),
        "fix": str(r.get("fix", "")),
    }
    if out["status"] not in _STATUS:
        out["status"] = "fail"
    return out


# ---------------------------------------------------------------------------
# core checks
# ---------------------------------------------------------------------------

def _check_python() -> Dict[str, Any]:
    return {"name": "python", "status": "ok",
            "detail": "python=%d.%d.%d" % sys.version_info[:3],
            "fix": "none"}


def _check_os() -> Dict[str, Any]:
    return {"name": "os", "status": "ok",
            "detail": "system=%s release=%s" % (platform.system(), platform.release()),
            "fix": "none"}


def _check_numpy() -> Dict[str, Any]:
    try:
        import numpy as np  # noqa: WPS433
        return {"name": "numpy", "status": "ok", "detail": "numpy=%s" % np.__version__, "fix": "none"}
    except Exception as e:  # noqa: BLE001
        return {"name": "numpy", "status": "fail", "detail": "numpy=MISSING", "fix": f"pip install numpy ({e})"}


def _check_torch() -> Dict[str, Any]:
    try:
        import torch  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        return {"name": "torch", "status": "fail", "detail": "torch=MISSING", "fix": "pip install torch"}
    detail = "torch=%s" % getattr(torch, "__version__", "?")
    cuda = False
    try:
        cuda = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        cuda = False
    detail += "; cuda=%s" % cuda
    status = "ok" if True else "ok"
    if not cuda:
        status = "warn"
    free_mb = None
    if cuda:
        try:
            prop = torch.cuda.get_device_properties(0)
            used = torch.cuda.memory_allocated(0)
            free_mb = (prop.total_memory - used) // (1024 * 1024)
            detail += "; free_vram_mb=%d" % free_mb
        except Exception:  # noqa: BLE001
            pass
    fix = "none"
    if not cuda:
        fix = "install a CUDA build of torch for GPU features; CPU-only is fine for smoke"
    return {"name": "torch", "status": status, "detail": detail, "fix": fix}


def _check_disk() -> Dict[str, Any]:
    try:
        usage = shutil.disk_usage(os.getcwd())
        free_gb = usage.free / (1024 ** 3)
        status = "ok" if free_gb >= 1.0 else "warn"
        fix = "none" if free_gb >= 1.0 else "free disk space"
        return {"name": "disk", "status": status,
                "detail": "free_gb=%.2f" % free_gb, "fix": fix}
    except Exception as e:  # noqa: BLE001
        return {"name": "disk", "status": "warn", "detail": "disk=unknown", "fix": str(e)}


def _check_writable_cache() -> Dict[str, Any]:
    cache = Path(os.environ.get("RHAN_CACHE", str(Path.home() / ".cache" / "rhan")))
    try:
        cache.mkdir(parents=True, exist_ok=True)
        probe = cache / ".rhan_doctor_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return {"name": "writable_cache", "status": "ok",
                "detail": "path=%s" % cache, "fix": "none"}
    except Exception as e:  # noqa: BLE001
        return {"name": "writable_cache", "status": "fail",
                "detail": "path=%s" % cache, "fix": f"make the cache dir writable ({e})"}


def _check_hf_token() -> Dict[str, Any]:
    present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    return {"name": "hf_token", "status": "ok",
            "detail": "hf_token_present=%s" % present,
            "fix": "none" if present else "set HF_TOKEN (value never printed) for gated weights"}


def _check_network() -> Dict[str, Any]:
    # optional: never a hard fail
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=3):
            return {"name": "network", "status": "ok", "detail": "huggingface.co reachable", "fix": "none"}
    except Exception as e:  # noqa: BLE001
        return {"name": "network", "status": "skip", "detail": "huggingface.co not reachable (%s)" % e,
                "fix": "optional; needed only to download weights"}


CORE_CHECKS: List[Callable[[], Dict[str, Any]]] = [
    _check_python, _check_os, _check_numpy, _check_torch, _check_disk,
    _check_writable_cache, _check_hf_token, _check_network,
]


def _self_check() -> Dict[str, Any]:
    """Tiny synthetic end-to-end session on CPU."""
    name = "self_check"
    try:
        from rhan.orchestration.configs import RunConfig
        from rhan.orchestration.context import RunLayout
        from rhan.orchestration.runner import PipelineRunner
        import tempfile
        d = Path(tempfile.mkdtemp()) / "rhan_self_check"
        d.mkdir(parents=True, exist_ok=True)
        cfg = RunConfig()
        # force smoke scope (default already smoke)
        runner = PipelineRunner(d, cfg, verbose=False)
        res = runner.run_stages(["S0"], force=True)
        ok = all(getattr(r, "status", None) is not None and str(getattr(r, "status", "")).upper() in ("DONE", "StageStatus.DONE") or
                 getattr(r, "exit_code", 0) == 0 for r in res)
        # simpler: check exit codes
        ok = all(getattr(r, "exit_code", 1) == 0 for r in res)
        if not ok:
            msgs = "; ".join(str(getattr(r, "message", r)) for r in res)
            return {"name": name, "status": "fail", "detail": msgs, "fix": "inspect the smoke run"}
        return {"name": name, "status": "ok", "detail": "synthetic S0 completed", "fix": "none"}
    except Exception as e:  # noqa: BLE001
        return {"name": name, "status": "fail", "detail": "self-check failed: %s" % e,
                "fix": "run `rhan doctor` for details"}


def collect_checks() -> List[Callable[[], Dict[str, Any]]]:
    """Collect core checks + plugin-registered checks."""
    fns: List[Callable[[], Dict[str, Any]]] = list(CORE_CHECKS)
    try:
        from rhan.plugins import list_plugins, load_plugin
    except Exception:  # noqa: BLE001
        return fns
    for plugin in list_plugins("rhan.checks"):
        pname = getattr(plugin, "name", "check")
        target = getattr(plugin, "target", None) or getattr(plugin, "value", None)

        def _make(p=plugin, n=pname):
            def _run() -> Dict[str, Any]:
                try:
                    fn = p.load() if hasattr(p, "load") else None
                except Exception as e:  # noqa: BLE001
                    return {"name": n, "status": "fail", "detail": "plugin load failed: %s" % e,
                            "fix": "check the plugin installation"}
                if not callable(fn):
                    # maybe plugin itself is callable
                    fn = p if callable(p) else None
                if not callable(fn):
                    return {"name": n, "status": "fail", "detail": "plugin is not callable", "fix": ""}
                try:
                    return _norm(fn(), n)
                except Exception as e:  # noqa: BLE001
                    return {"name": n, "status": "fail", "detail": "check raised: %s" % e,
                            "fix": "inspect the plugin"}
            return _run

        fns.append(_make())
    return fns


def run_checks(self_check: bool = False) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for fn in collect_checks():
        try:
            results.append(_norm(fn(), getattr(fn, "__name__", "check")))
        except Exception as e:  # noqa: BLE001
            results.append({"name": "check", "status": "fail", "detail": str(e), "fix": ""})
    if self_check:
        results.append(_norm(_self_check(), "self_check"))
    return results


def run_doctor(self_check: bool = False) -> Dict[str, Any]:
    checks = run_checks(self_check=self_check)
    failed = any(c.get("status") == "fail" for c in checks)
    payload = {
        "checks": checks,
        "status": "fail" if failed else "ok",
        "exit_code": 1 if failed else 0,
    }
    return payload


def render_table(payload: Dict[str, Any]) -> str:
    checks = payload["checks"]
    if not checks:
        return "(no checks)"
    w_name = max(len("NAME"), max(len(c["name"]) for c in checks))
    w_status = max(len("STATUS"), max(len(c["status"]) for c in checks))
    lines = ["%s  %s  %s" % ("NAME".ljust(w_name), "STATUS".ljust(w_status), "DETAIL")]
    for c in checks:
        lines.append("%s  %s  %s" % (c["name"].ljust(w_name), c["status"].ljust(w_status), c["detail"]))
        if c.get("fix") and c["fix"] not in ("", "none"):
            lines.append("%s  %s  fix: %s" % ("".ljust(w_name), "".ljust(w_status), c["fix"]))
    lines.append("")
    lines.append("exit_code=%d" % payload["exit_code"])
    return "\n".join(lines)


def doctor_main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="rhan doctor")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-check", action="store_true", dest="self_check")
    ap.add_argument("--network", action="store_true")
    args = ap.parse_args(argv)
    payload = run_doctor(self_check=args.self_check)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(render_table(payload))
    return int(payload["exit_code"])


# alias
doctor = run_doctor

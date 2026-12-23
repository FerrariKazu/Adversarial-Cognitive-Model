"""Preflight: what must be true before a run starts, and what is merely worth knowing.

Every check returns ``OK`` / ``WARN`` / ``FAIL`` / ``SKIP``.  ``FAIL`` of a *required* check blocks the run (exit code 2).  ``WARN`` never
blocks: it states a limitation (a stand-in encoder, an unreviewed dataset licence, an open blocker) so that nobody discovers it at hour four.
Nothing here downloads data or weights; the optional network probe only opens a TCP connection.

``deep=True`` additionally runs the expensive self-checks on the real hardware/encoder: the sha256 of the weights file, store verification, and an
EXECUTED check that feature extraction interrupted after one shard and resumed produces the same store as an uninterrupted pass (bit for bit).  Its
record (``<run>/preflight/resume_check.json``) is what gate G1's ``extraction_resumable_bitexact`` invariant reads.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.errors import ConfigError
from ..core.hashing import atomic_write_text, merkle_root, sha256_file
from ..evaluation.blockers import BLOCKERS
from .configs import DataConfig, RunConfig
from .context import RunLayout, to_jsonable, versions

OK, WARN, FAIL, SKIP = "OK", "WARN", "FAIL", "SKIP"
MIN_FREE_GIB = 2.0
KAGGLE_WORKING_CAP_GIB = 20.0


@dataclass
class Check:
    name: str
    status: str
    detail: str
    required: bool = True
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail, "required": self.required, "data": self.data}


@dataclass
class PreflightReport:
    checks: List[Check]
    meta: Dict[str, Any]

    @property
    def ok(self) -> bool:
        return not any(c.status == FAIL and c.required for c in self.checks)

    def get(self, name: str) -> Check:
        return next(c for c in self.checks if c.name == name)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "meta": self.meta, "checks": [c.to_dict() for c in self.checks]}

    def render(self) -> str:
        w = max(len(c.name) for c in self.checks)
        lines = [f"{c.status:<5} {c.name:<{w}}  {c.detail}" + ("" if c.required or c.status == OK else "  (optional)") for c in self.checks]
        lines.append("")
        lines.append("PREFLIGHT " + ("OK: no required check failed" if self.ok else "BLOCKED: " + ", ".join(c.name for c in self.checks if c.status == FAIL and c.required)))
        return "\n".join(lines)


def _version(mod: str) -> Optional[str]:
    try:
        return str(getattr(importlib.import_module(mod), "__version__", "installed"))
    except Exception:  # noqa: BLE001
        return None


def is_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").exists()


# ------------------------------------------------------------------------------------------------------------------ individual checks
def check_python() -> Check:
    ok = sys.version_info >= (3, 10)
    return Check("python", OK if ok else FAIL, f"{platform.python_version()} ({platform.platform()})" + ("" if ok else ": 3.10+ is required"))


def check_packages(data: DataConfig) -> List[Check]:
    need = {"numpy": True, "scipy": True, "torch": True, "yaml": True}
    real = data.kind in ("png", "co3d") and data.encoder == "dinov2-b14"
    need.update({"timm": real, "safetensors": real, "PIL": data.kind in ("png", "co3d"), "huggingface_hub": False, "transformers": False, "nbformat": False,
                 "psutil": False})
    out = []
    for m, req in need.items():
        v = _version(m)
        out.append(Check(f"package:{m}", OK if v else (FAIL if req else SKIP), v or ("missing (required for this run)" if req else "not installed (optional)"), req))
    return out


def check_gpus(expect: Optional[int], smoke: bool = True) -> List[Check]:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return [Check("torch", FAIL, f"torch not importable: {e}")]
    from ..training.gpu import amp_dtype_for, discover_devices
    devs = discover_devices()
    out: List[Check] = []
    info = {"torch": torch.__version__, "cuda_build": str(torch.version.cuda), "n_gpus": len(devs), "devices": [d.__dict__ for d in devs]}
    if not devs:
        out.append(Check("gpu", FAIL if expect else WARN, f"no CUDA device (torch {torch.__version__}); CPU path only" + (f", but {expect} expected" if expect else ""),
                         bool(expect), info))
        return out
    names = ", ".join(f"{d.name} {d.total_mib / 1024:.1f} GiB sm_{d.capability[0]}{d.capability[1]}" for d in devs)
    wrong = expect is not None and len(devs) != expect
    out.append(Check("gpu", FAIL if wrong else OK, f"{len(devs)} device(s): {names}" + (f" (expected {expect})" if wrong else ""), expect is not None, info))
    amp = amp_dtype_for(devs)
    out.append(Check("amp_dtype", OK, f"{str(amp).replace('torch.', '')}" + (" (T4-class sm_75 has no bf16 tensor cores: fp16 + GradScaler)" if amp == torch.float16 else ""), False,
                     {"dtype": str(amp)}))
    try:
        import torch.distributed as dist
        out.append(Check("nccl", OK if dist.is_nccl_available() else (WARN if len(devs) > 1 else SKIP),
                         "available" if dist.is_nccl_available() else "NCCL not available: multi-GPU DDP would fall back to gloo", False))
    except Exception as e:  # noqa: BLE001
        out.append(Check("nccl", WARN, f"torch.distributed unavailable: {e}", False))
    if smoke:
        for d in devs:
            try:
                x = torch.randn(512, 512, device=f"cuda:{d.index}")
                with torch.autocast("cuda", dtype=amp):
                    y = (x @ x).float().sum()
                torch.cuda.synchronize(d.index)
                out.append(Check(f"gpu_smoke:{d.index}", OK if bool(torch.isfinite(y)) else FAIL, f"fp16/autocast matmul on cuda:{d.index} finite={bool(torch.isfinite(y))}"))
            except Exception as e:  # noqa: BLE001
                out.append(Check(f"gpu_smoke:{d.index}", FAIL, f"{type(e).__name__}: {e}"))
    return out


def check_disk(path: Path) -> Check:
    base = path if path.exists() else next((p for p in path.parents if p.exists()), Path.cwd())
    free = shutil.disk_usage(base).free / 2 ** 30
    extra = f"; Kaggle /kaggle/working is capped at ~{KAGGLE_WORKING_CAP_GIB:.0f} GiB" if is_kaggle() else ""
    st = OK if free >= max(MIN_FREE_GIB, 5.0) else (WARN if free >= MIN_FREE_GIB else FAIL)
    return Check("disk", st, f"{free:.1f} GiB free at {base}{extra}", True, {"free_gib": round(free, 2)})


def check_ram() -> Check:
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                gib = int(ln.split()[1]) / 2 ** 20
                return Check("ram", OK if gib >= 4 else WARN, f"{gib:.1f} GiB available", False, {"available_gib": round(gib, 2)})
    except Exception:  # noqa: BLE001
        pass
    return Check("ram", SKIP, "could not read /proc/meminfo", False)


def check_run_dir(run_dir: Path, cfg: RunConfig) -> Check:
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=run_dir, prefix=".preflight", delete=True):
            pass
    except Exception as e:  # noqa: BLE001
        return Check("run_dir", FAIL, f"{run_dir} is not writable: {e}")
    old = RunLayout(run_dir).read_run()
    if old is None:
        return Check("run_dir", OK, f"{run_dir}: new run", True, {"existing": False})
    same = old.get("seed") == cfg.seed and old.get("config_hash") == cfg.identity_hash()
    return Check("run_dir", OK if same else FAIL,
                 f"{run_dir}: existing run {old.get('name')!r} " + ("matches this config (resume is possible)" if same else
                                                                  "was made with a DIFFERENT seed/config: use a new --run-dir (results are never mixed)"),
                 True, {"existing": True, "same_identity": same})


def check_scope(data: DataConfig) -> Check:
    standin = data.kind == "synthetic" or (data.kind != "feature_store" and data.encoder == "random-projection")
    if data.scope == "development" and standin:
        return Check("scope", FAIL, "scope='development' with a synthetic/stand-in route (smoke fixtures cannot support a development claim)")
    return Check("scope", OK if not standin else WARN,
                 f"scope={data.scope}, data={data.kind}, encoder={data.encoder if data.kind != 'synthetic' else 'n/a'}"
                 + ("; plumbing only: nothing measured on this run says anything about real images" if standin else ""), False)


def check_data(data: DataConfig, deep: bool) -> Check:
    if data.kind == "synthetic":
        return Check("data", OK, "synthetic generator (no files)", True)
    if data.kind == "feature_store":
        from ..encoders.feature_store import FeatureStoreReader
        try:
            rd = FeatureStoreReader(data.cache_root, data.store_name, verify=deep)
            return Check("data", OK, f"feature store {data.store_name!r}: {len(rd)} rows, {len(rd.shards)} shards, encoder {rd.encoder_id}" + (" (verified)" if deep else ""),
                         True, {"rows": len(rd), "encoder_id": rd.encoder_id})
        except Exception as e:  # noqa: BLE001
            return Check("data", FAIL, f"feature store not usable: {type(e).__name__}: {e}")
    if not data.data_root:
        if data.kind == "png":
            return Check("data", OK, "no data_root: a tiny generated PNG tree is used (plumbing only)", True)
        return Check("data", FAIL, f"kind={data.kind} needs data_root (a dataset you downloaded yourself; this code never downloads datasets)")
    root = Path(data.data_root)
    if "REPLACE-WITH" in data.data_root:
        return Check("data", FAIL, f"data_root is still the placeholder {data.data_root!r}: attach your dataset (Kaggle: Add Input) and set data.data_root to its path")
    if not root.is_dir():
        return Check("data", FAIL, f"data_root {root} does not exist or is not a directory")
    if data.kind == "co3d":
        from ..datasets import audit_co3d
        rep = audit_co3d(root, data.categories or None, max_sequences=(data.max_sequences_per_category or None) if deep else 3)
        st = OK if rep.ok else FAIL
        return Check("data", st, f"CO3D layout {'ok' if rep.ok else 'FAILED'} ({rep.n_categories} categories, {rep.n_sequences} sequences audited"
                     + ("" if deep else ", sampled") + ")" + ("" if rep.ok else ": " + "; ".join(rep.issues[:3])), True,
                     {"issues": rep.issues[:10], "warnings": rep.warnings[:10]})
    classes = [p for p in root.iterdir() if p.is_dir()]
    return Check("data", OK if classes else FAIL, f"{len(classes)} class directories under {root}", True)


def check_encoder(data: DataConfig, deep: bool) -> List[Check]:
    if data.kind in ("synthetic", "feature_store"):
        return [Check("encoder", SKIP, "no encoder is run for this data route", False)]
    if data.encoder == "random-projection":
        return [Check("encoder", WARN, "random-projection stand-in (NOT DINOv2): plumbing only", False)]
    from ..encoders.adapters import DINOV2_B14_REPO, DINOV2_B14_REVISION
    out = []
    if data.encoder_weights_file:
        p = Path(data.encoder_weights_file)
        if "REPLACE-WITH" in data.encoder_weights_file:
            return [Check("encoder", FAIL, f"encoder_weights_file is still the placeholder {data.encoder_weights_file!r}: attach the DINOv2 weights as a dataset and set its path")]
        if not p.is_file():
            return [Check("encoder", FAIL, f"encoder_weights_file {p} does not exist")]
        det = f"weights file {p.name} ({p.stat().st_size / 2 ** 20:.0f} MiB)"
        if deep or data.encoder_weights_sha256:
            h = sha256_file(p)
            if data.encoder_weights_sha256 and h != data.encoder_weights_sha256:
                return [Check("encoder", FAIL, f"{det}: sha256 {h[:12]}... differs from the pinned {data.encoder_weights_sha256[:12]}...")]
            det += f", sha256 {h[:12]}..." + (" matches the pin" if data.encoder_weights_sha256 else " (recorded, NOT compared with a pin: B-005)")
        out.append(Check("encoder", OK, det, True))
    else:
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        out.append(Check("encoder", FAIL if offline else WARN, f"no weights_file: the {DINOV2_B14_REPO}@{DINOV2_B14_REVISION[:12]} weights will be fetched from the hub"
                         + (" but HF_HUB_OFFLINE=1" if offline else " (needs internet; on Kaggle attach the weights as a dataset and set encoder_weights_file)"), offline))
    if not data.encoder_weights_sha256:
        out.append(Check("encoder_pin", WARN, "no encoder_weights_sha256 pin in the config (B-005): the hash will be recorded, not enforced", False))
    return out


def check_storage(data: DataConfig) -> Check:
    from ..storage.base import UploadPolicy
    ds = {"synthetic": "synthetic", "co3d": "co3d", "uco3d": "uco3d", "realiad": "realiad"}.get(data.kind, "unreviewed-dataset")
    r = UploadPolicy.default().rights.get(ds)
    if r is not None and r.allow_derived_upload:
        return Check("upload_rights", OK, f"dataset {ds!r}: derived artifacts may be uploaded ({r.licence})", False)
    return Check("upload_rights", WARN, f"dataset {ds!r}: derived-upload rights are NOT reviewed: features/logits/checkpoints are not uploaded; raw images never are", False)


def check_network(timeout: float = 3.0) -> Check:
    try:
        socket.create_connection(("huggingface.co", 443), timeout=timeout).close()
        return Check("network", OK, "huggingface.co reachable", False)
    except Exception as e:  # noqa: BLE001
        return Check("network", SKIP, f"huggingface.co not reachable from here ({type(e).__name__}); fine when weights come from a local file", False)


def check_determinism() -> Check:
    env = {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")}
    return Check("determinism", OK, "seeds are derived per component (derive_seed); " + ", ".join(f"{k}={v}" for k, v in env.items()) +
                 "; bit-exact reruns are promised for CPU, and for GPU only as far as CUDA kernels allow", False, env)


def check_blockers() -> Check:
    return Check("open_blockers", WARN, f"{len(BLOCKERS)} open blockers (BLOCKERS.md): " + ", ".join(BLOCKERS), False, dict(BLOCKERS))


# ------------------------------------------------------------------------------------------------------------------ the executed self-check
def extraction_resume_selfcheck(data: DataConfig, workdir: Path, run_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Extract 12 generated images twice with the run's own encoder: once uninterrupted, once stopped after the first shard and resumed.  The two
    stores must have identical file hashes.  A GPU kernel that is not deterministic for equal inputs would show up here, on the hardware in use."""
    from ..datasets.synthetic import write_png_dataset
    from ..encoders.extract import extract_features
    from ..encoders.feature_store import FeatureStoreReader
    from .stage_data import make_adapter, resolve_device
    adapter = make_adapter(data)
    dev = resolve_device(data)
    root = workdir / "png"
    items = write_png_dataset(root, n_classes=2, seqs=3, frames=2, size=data.encoder_image_size, seed=0)
    kw: Dict[str, Any] = dict(device=dev, batch_size=4, shard_rows=4, grid=data.grid)
    a = extract_features(items, root, adapter, workdir / "A", name="f", **kw)
    b1 = extract_features(items, root, adapter, workdir / "B", name="f", max_shards=1, **kw)
    b2 = extract_features(items, root, adapter, workdir / "B", name="f", **kw)
    mr = lambda sd: merkle_root(sorted(h for s in FeatureStoreReader(sd, "f", verify=True).shards for h in s["files"].values()))
    ra, rb = mr(workdir / "A"), mr(workdir / "B")
    res = {"bitexact": bool(ra == rb and a["shards_written"] == 3 and b1["shards_written"] == 1 and b2["shards_written"] == 2), "encoder_id": adapter.encoder_id,
           "device": dev, "n_images": len(items), "shards": [a["shards_written"], b1["shards_written"], b2["shards_written"]], "merkle_uninterrupted": ra, "merkle_resumed": rb}
    if run_dir is not None:
        d = Path(run_dir) / "preflight"
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_text(d / "resume_check.json", json.dumps(res, indent=2, sort_keys=True))
    return res


# ------------------------------------------------------------------------------------------------------------------ the report
def run_preflight(cfg: RunConfig, run_dir: Optional[str | Path] = None, expect_gpus: Optional[int] = None, deep: bool = False, network: bool = False,
                  gpu_smoke: bool = True) -> PreflightReport:
    data = cfg.data_config()
    checks: List[Check] = [check_python()]
    checks += check_packages(data)
    checks += check_gpus(expect_gpus, smoke=gpu_smoke)
    rd = Path(run_dir) if run_dir is not None else Path.cwd()
    checks += [check_disk(rd), check_ram()]
    if run_dir is not None:
        checks.append(check_run_dir(rd, cfg))
    checks += [check_scope(data), check_data(data, deep)]
    checks += check_encoder(data, deep)
    checks += [check_storage(data), check_determinism(), check_blockers()]
    if network:
        checks.append(check_network())
    if deep:
        if data.kind in ("png", "co3d"):
            try:
                with tempfile.TemporaryDirectory(prefix="rhan_resume_") as td:
                    r = extraction_resume_selfcheck(data, Path(td), rd if run_dir is not None else None)
                checks.append(Check("resume_selfcheck", OK if r["bitexact"] else FAIL,
                                    "extraction interrupted after 1 shard and resumed == uninterrupted extraction (bit for bit)" if r["bitexact"] else
                                    "resumed extraction DIFFERS from the uninterrupted one: do not trust resume on this device", True, r))
            except Exception as e:  # noqa: BLE001
                checks.append(Check("resume_selfcheck", FAIL, f"{type(e).__name__}: {e}"))
        else:
            checks.append(Check("resume_selfcheck", SKIP, "no image extraction on this data route", False))
    meta = {"versions": versions(), "kaggle": is_kaggle(), "cwd": str(Path.cwd()), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "deep": deep, "config_hash": cfg.identity_hash(), "seed": cfg.seed}
    rep = PreflightReport(checks, meta)
    if run_dir is not None:
        d = rd / "preflight"
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_text(d / "preflight.json", json.dumps(to_jsonable(rep.to_dict()), indent=2, sort_keys=True, allow_nan=False))
    return rep


def require_ok(rep: PreflightReport) -> None:
    if not rep.ok:
        raise ConfigError("preflight failed: " + ", ".join(c.name for c in rep.checks if c.status == FAIL and c.required))

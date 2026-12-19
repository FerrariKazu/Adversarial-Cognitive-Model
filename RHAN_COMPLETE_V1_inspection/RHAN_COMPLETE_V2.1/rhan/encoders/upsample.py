"""WP08 S11 library: feature upsamplers for coarse frozen-encoder grids.

Upsampled features are DERIVED quantities labelled ``UPSAMPLED``; they are never written to the S0 feature
store and never enter the evidence ledger.  The encoder and its cache stay untouched.

AnyUp is an OPTIONAL, source-fetched dependency pinned to a commit.  The pinned commit has no
setup.py or pyproject.toml, so it is not installed through an extra.  ``fetch_anyup_source(cache_dir)``
downloads ONLY the files the model imports from the immutable commit-pinned raw URLs
``https://raw.githubusercontent.com/wimmerth/anyup/<commit>/<path>``, verifies the SHA-256 of every file
against the constants below, writes them atomically under ``<cache>/anyup_src/anyup/...``, fails closed
with ``IntegrityError`` on a hash mismatch, and refuses offline mode unless the files are cached
(``DependencyUnavailable``).  The adapter inserts that directory
at the front of ``sys.path`` only while importing ``anyup.model`` and removes it afterwards.

The adapter never uses torch hub loading (which would download and execute GitHub code).  It imports
``anyup.model.AnyUp`` directly and fetches the weights itself from the pinned release URL, verifies size and
SHA-256 and fails closed on mismatch, loads with ``weights_only=True`` and honours offline mode.

Attribution: AnyUp code by Thomas Wimmer, Prune Truong, Marie-Julie Rakotosaona, Michael Oechsle,
Federico Tombari, Bernt Schiele and Jan Eric Lenssen
(https://github.com/wimmerth/anyup, pinned commit 1551eaa16b61600de78093c510005ae59ece8866),
licensed CC-BY-4.0.  The WEIGHTS licence is UNRESOLVED (not stated in the repository).  The package does
not claim CC-BY for the weights and commits no weights.  Real weights are not exercised in CI.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Protocol, Tuple, runtime_checkable

import torch
import torch.nn.functional as F

from ..core.errors import ConfigError, DependencyUnavailable, IntegrityError

PINNED_ANYUP_COMMIT = "1551eaa16b61600de78093c510005ae59ece8866"
ANYUP_SOURCE_URL_BASE = f"https://raw.githubusercontent.com/wimmerth/anyup/{PINNED_ANYUP_COMMIT}/"
# Only the files `anyup/model.py` imports at the pinned commit (directly or transitively).
ANYUP_SOURCE_FILES = {
    "anyup/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "anyup/model.py": "103b12b65c6603a841f31314f1c0b7a4e0460efec51130cfc8fc83b4a1d3baec",
    "anyup/layers/__init__.py": "9b4730aa11fdfb4bb07d2e95f62e70d2190830b88d53c87f5a91d3766dafdcb7",
    "anyup/layers/convolutions.py": "ca28a13ab04c8528b7dc121b864fe92c9a11fa52976f76e29e8404347492fcd4",
    "anyup/layers/feature_unification.py": "9f374f6745461c8876c6bf27e9f9fabf5d435e4ad897f9dbe15935bbb3c64bc5",
    "anyup/layers/positional_encoding.py": "1620fa1bb62499555a7e9574482069ca300a905b728d373390965f24ec72e388",
    "anyup/layers/attention/__init__.py": "d33a4b7475b2064243d5753ae4407b1a97abd1807e7ce625fef4c0c12b07eff9",
    "anyup/layers/attention/attention_masking.py": "8cab50713617adfc637e19337ec8b55b961ba5bbacf0733435bc2c7a3f095b1d",
    "anyup/layers/attention/chunked_attention.py": "3aaaf194c7c9b90c3a68510d4f99903912415e2a7ea3ceaf32c8ef98fea96465",
    "anyup/layers/attention/natten_attention.py": "d9496fb1a8f6ca4a6adf594475584ca4de8aeb94f71f6f26e8766073b5cf1dd5",
    "anyup/utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "anyup/utils/img.py": "5cccd5d2cadd0a447ffec0a5ea5f80382fa28db2c2ad36fb6b59d10e9e599625",
    "anyup/utils/gaussian_derivative_initialization.py": "9ad78ea8aac17e4144dd6fc37cbc887cca2a068972b2944629cd161cd7ffc3b0",
}
ANYUP_WEIGHTS_URL = "https://github.com/wimmerth/anyup/releases/download/checkpoint_v2/anyup_multi_backbone.pth"
ANYUP_WEIGHTS_SIZE = 3_541_624
ANYUP_WEIGHTS_SHA256 = "b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59"


def _offline_env() -> bool:
    return any(os.environ.get(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"))


def _download_to_file(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def _verify_source_file(path: Path, rel: str, expected_sha256: str) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected_sha256:
        raise IntegrityError(
            f"AnyUp source sha256 mismatch for {rel}: expected {expected_sha256}, got {h.hexdigest()}")


def fetch_anyup_source(cache_dir: str | Path, *, offline: bool = False) -> Path:
    """Fetch/verify the commit-pinned AnyUp source files under ``<cache_dir>/anyup_src``.

    Files are downloaded from immutable raw URLs, verified against ``ANYUP_SOURCE_FILES`` before an
    atomic replace, and never fetched in offline mode unless already cached.  A cached file with a bad
    hash fails closed with ``IntegrityError``.  Returns the directory to put on ``sys.path``.
    """
    src_root = Path(cache_dir) / "anyup_src"
    offline_eff = bool(offline) or _offline_env()
    for rel, expected in ANYUP_SOURCE_FILES.items():
        dest = src_root / rel
        if dest.exists():
            _verify_source_file(dest, rel, expected)
            continue
        if offline_eff:
            raise DependencyUnavailable(
                f"offline mode: AnyUp source file {rel} is not cached under {src_root}; "
                "fetch it while online (fetch_anyup_source)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp: Optional[Path] = None
        try:
            fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".anyup-src-", suffix=".part")
            os.close(fd)
            tmp = Path(tmp_name)
            _download_to_file(ANYUP_SOURCE_URL_BASE + rel, tmp)
            _verify_source_file(tmp, rel, expected)
            os.replace(tmp, dest)
        except IntegrityError:
            if tmp is not None and tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        except Exception as e:  # noqa: BLE001
            if tmp is not None and tmp.exists():
                tmp.unlink(missing_ok=True)
            raise DependencyUnavailable(
                f"could not download AnyUp source file {rel} from {ANYUP_SOURCE_URL_BASE + rel}: {e}") from e
    return src_root


@runtime_checkable
class FeatureUpsampler(Protocol):
    name: str
    provenance: str

    def upsample(self, image: torch.Tensor, features: torch.Tensor, *, output_size=None,
                 q_chunk_size: Optional[int] = None) -> torch.Tensor: ...

    def __call__(self, image: torch.Tensor, features: torch.Tensor, *, output_size=None,
                 q_chunk_size: Optional[int] = None) -> torch.Tensor: ...


class _InterpUpsampler:
    provenance = "UPSAMPLED"

    def __init__(self, name: str, mode: str):
        if mode not in ("bilinear", "nearest"):
            raise ConfigError("mode must be bilinear or nearest")
        self.name, self.mode = name, mode
        self.last_output_shape: Optional[Tuple[int, ...]] = None

    def upsample(self, image: torch.Tensor, features: torch.Tensor, *, output_size=None,
                 q_chunk_size: Optional[int] = None) -> torch.Tensor:
        size = tuple(output_size) if output_size is not None else tuple(image.shape[-2:])
        out = F.interpolate(features, size=size, mode=self.mode, align_corners=False if self.mode == "bilinear" else None)
        out = out.to(dtype=features.dtype)
        self.last_output_shape = tuple(out.shape)
        return out

    def __call__(self, image, features, *, output_size=None, q_chunk_size=None):
        return self.upsample(image, features, output_size=output_size, q_chunk_size=q_chunk_size)


class BilinearUpsampler(_InterpUpsampler):
    def __init__(self, name: str = "bilinear"):
        super().__init__(name, "bilinear")


class NearestUpsampler(_InterpUpsampler):
    def __init__(self, name: str = "nearest"):
        super().__init__(name, "nearest")


def upsample_features(image: torch.Tensor, features: torch.Tensor, upsampler, *, output_size=None,
                      q_chunk_size: Optional[int] = None) -> torch.Tensor:
    return upsampler.upsample(image, features, output_size=output_size, q_chunk_size=q_chunk_size)


class AnyUpAdapter:
    """Lazy AnyUp wrapper; ``model`` may be injected for tests (no network, no weights)."""

    provenance = "UPSAMPLED"

    def __init__(self, variant: str = "anyup_multi_backbone", use_natten: bool = False, device: str = "cpu",
                 model: Optional[torch.nn.Module] = None, pinned_commit: str = PINNED_ANYUP_COMMIT,
                 weights_path: Optional[str | Path] = None, cache_dir: Optional[str | Path] = None,
                 offline: bool = False):
        if variant not in ("anyup_multi_backbone", "anyup"):
            raise ConfigError(f"unknown AnyUp variant {variant!r}")
        if variant != "anyup_multi_backbone":
            raise ConfigError("only the pinned 'anyup_multi_backbone' weights/checksum are supported; the paper variant has no pinned checksum")
        if pinned_commit != PINNED_ANYUP_COMMIT:
            raise ConfigError(f"AnyUp is pinned to commit {PINNED_ANYUP_COMMIT}; got {pinned_commit!r}")
        self.variant, self.use_natten, self.device = variant, bool(use_natten), str(device)
        self.name = variant
        self.pinned_commit = pinned_commit
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(
            os.environ.get("RHAN_ANYUP_CACHE", str(Path.home() / ".cache" / "rhan" / "anyup")))
        self.offline = bool(offline)
        self.model = model
        self.last_output_shape: Optional[Tuple[int, ...]] = None

    def _ensure_weights(self) -> Path:
        if self.weights_path is not None:
            p = self.weights_path
            if not p.exists():
                raise DependencyUnavailable(f"AnyUp weights file not found: {p}")
        else:
            p = self.cache_dir / "anyup_multi_backbone.pth"
            if not p.exists():
                if self.offline or _offline_env():
                    raise DependencyUnavailable(
                        f"offline mode: AnyUp weights are not cached at {p}; download them while online or pass weights_path")
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = None
                try:
                    fd, tmp_name = tempfile.mkstemp(dir=self.cache_dir, prefix=".anyup-", suffix=".part")
                    os.close(fd)
                    tmp = Path(tmp_name)
                    with urllib.request.urlopen(ANYUP_WEIGHTS_URL, timeout=120) as resp, open(tmp, "wb") as f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                    self._verify(tmp)
                    os.replace(tmp, p)
                    return p
                except IntegrityError:
                    if tmp is not None and tmp.exists():
                        tmp.unlink(missing_ok=True)
                    raise
                except Exception as e:  # noqa: BLE001
                    if tmp is not None and tmp.exists():
                        tmp.unlink(missing_ok=True)
                    raise DependencyUnavailable(f"could not download AnyUp weights from {ANYUP_WEIGHTS_URL}: {e}") from e
        # Verify the file exactly once on the cached / explicitly supplied path.
        self._verify(p)
        return p

    @staticmethod
    def _verify(path: Path) -> None:
        size = path.stat().st_size
        if size != ANYUP_WEIGHTS_SIZE:
            raise IntegrityError(f"AnyUp weights size mismatch: expected {ANYUP_WEIGHTS_SIZE}, got {size} for {path}")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != ANYUP_WEIGHTS_SHA256:
            raise IntegrityError(f"AnyUp weights sha256 mismatch: expected {ANYUP_WEIGHTS_SHA256}, got {h.hexdigest()}")

    def load(self) -> torch.nn.Module:
        if self.model is not None:
            return self.model
        src_root = fetch_anyup_source(self.cache_dir, offline=self.offline)
        inserted = str(src_root)
        sys.path.insert(0, inserted)
        try:
            mod = importlib.import_module("anyup.model")
            AnyUp = getattr(mod, "AnyUp")
        except Exception as e:  # noqa: BLE001
            raise DependencyUnavailable(
                f"pinned AnyUp source could not be imported from {src_root}: {e}") from e
        finally:
            if sys.path and sys.path[0] == inserted:
                del sys.path[0]
            else:
                try:
                    sys.path.remove(inserted)
                except ValueError:
                    pass
        path = self._ensure_weights()
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            raise IntegrityError(f"AnyUp weights could not be loaded with weights_only=True: {e}") from e
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        elif isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        if not isinstance(state, dict):
            raise IntegrityError("AnyUp checkpoint is not a state_dict")
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model = AnyUp(use_natten=self.use_natten)
        try:
            model.load_state_dict(state, strict=True)
        except Exception as e:  # noqa: BLE001
            raise IntegrityError(f"AnyUp state_dict does not match the pinned AnyUp model: {e}") from e
        model.to(self.device).eval()
        self.model = model
        return model

    @torch.no_grad()
    def upsample(self, image: torch.Tensor, features: torch.Tensor, *, output_size=None,
                 q_chunk_size: Optional[int] = None) -> torch.Tensor:
        model = self.load()
        model.eval()
        if not isinstance(image, torch.Tensor) or not isinstance(features, torch.Tensor):
            raise ConfigError("image and features must be torch tensors")
        if image.ndim != 4 or image.shape[1] != 3:
            raise ConfigError(f"image must be (B,3,H,W), got {tuple(image.shape)}")
        if features.ndim != 4:
            raise ConfigError(f"features must be (B,C,h,w), got {tuple(features.shape)}")
        if image.shape[0] != features.shape[0]:
            raise ConfigError("image and features batch sizes differ")
        out_size = tuple(output_size) if output_size is not None else tuple(image.shape[-2:])
        kwargs = {"output_size": out_size}
        if q_chunk_size is not None:
            kwargs["q_chunk_size"] = int(q_chunk_size)
        out = model(image.to(self.device), features.to(self.device), **kwargs)
        out = out.to(dtype=features.dtype)
        self.last_output_shape = tuple(out.shape)
        return out

    def __call__(self, image, features, *, output_size=None, q_chunk_size=None):
        return self.upsample(image, features, output_size=output_size, q_chunk_size=q_chunk_size)

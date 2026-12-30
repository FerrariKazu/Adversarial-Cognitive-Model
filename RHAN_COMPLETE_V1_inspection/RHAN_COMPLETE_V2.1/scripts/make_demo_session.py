#!/usr/bin/env python3
"""One photo -> TripoSR hypothesis -> offline 3D viewer folder. A demo, never evidence.

Run with the TripoSR environment (the model code lives outside this repository):

  ~/rhan_models/triposr/venv/bin/python scripts/make_demo_session.py --image photo.png --out-dir OUT

The photo needs a transparent background (RGBA), or ``rembg`` must be installed to cut it out.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                          # noqa: E402
from PIL import Image                                                       # noqa: E402

from rhan.demo_viewer.viewer import export_viewer                           # noqa: E402
from rhan.session_schema import GateResult, HypothesisGeometry, LedgerCitation, Session, Uncertainty  # noqa: E402


def cutout(path: Path):
    src = Image.open(path)
    if "A" in src.getbands() and np.array(src.getchannel("A")).min() < 128:
        rgba = src.convert("RGBA")
    else:
        try:
            from rembg import remove
        except ImportError:
            raise SystemExit("this photo has no transparent background and rembg is not installed")
        rgba = remove(src.convert("RGB")).convert("RGBA")
    arr = np.array(rgba)
    return arr[:, :, :3], arr[:, :, 3] > 127, rgba


def coloured_samples(vertices, faces, colors, n, seed=0):
    """Area-weighted surface points, each with the colour of its triangle's first vertex."""
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    u, w = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    points = (1 - u) * a[pick] + u * (1 - w) * b[pick] + u * w * c[pick]
    colours = None if colors is None else np.asarray(colors)[f[pick, 0], :3]
    return points, colours


def gate_board():
    """What RHAN's own gate code says with no confirmatory evidence supplied."""
    from rhan.evaluation.gates import default_gate_specs, evaluate_gate
    board = []
    for gate, spec in sorted(default_gate_specs().items(), key=lambda kv: int(kv[0][1:])):
        report = evaluate_gate(spec, {}, {}, n_clusters=0)
        note = report.reasons[0] if report.reasons else None
        board.append(GateResult(gate=gate, status=report.status.value, note=note))
    return board


def session_log(out: Path, image_sha: str, hypothesis, seconds: float):
    """Hash-chained record of what was seen, guessed and left unknown. Notes, never evidence."""
    from rhan.ledger.ledger import EvidenceLedger
    path = out / "ledger.jsonl"
    path.unlink(missing_ok=True)
    ledger = EvidenceLedger(path=path, ledger_id="demo-session")
    notes = [("seen", f"one photo, sha256 {image_sha[:12]}"),
             ("guessed", f"3D shape by {hypothesis.backend} in {seconds:.0f}s; PREDICTED, not evidence"),
             ("unknown", "back and sides were not photographed; their shape is invented"),
             ("unknown", "real size: one photo without a reference object gives no scale")]
    cites = []
    for kind, text in notes:
        entry = ledger.append_note({"kind": kind, "text": text})
        cites.append(LedgerCitation(index=entry["i"], kind=kind, hash=entry["hash"], summary=text))
    ledger.verify().raise_if_bad()
    return cites


def build_session(hypothesis, image_name: str, image_sha: str, splats: int) -> Session:
    g = hypothesis.geometry
    # TripoSR is z-up; the viewer (three.js) is y-up.
    verts = np.asarray(g.vertices, float)[:, [1, 2, 0]]
    faces = np.asarray(g.faces, int)
    points, colours = coloured_samples(verts, faces, g.colors, splats)
    splat = {"format": "splat", "points": np.round(points, 4).tolist(), "splat_scale": 0.006,
             "colors": None if colours is None else colours.astype(int).tolist()}
    mesh = {"format": "mesh", "vertices": np.round(verts, 4).tolist(), "faces": faces.tolist()}
    return Session(
        session_id=f"demo-{image_sha[:12]}", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        hypotheses=[HypothesisGeometry(backend="triposr-splats", geometry=splat),
                    HypothesisGeometry(backend="triposr-mesh", geometry=mesh, visible=False)],
        uncertainty=Uncertainty(note="One photo, one guess. The unseen sides are invented by the model and "
                                     "nothing here has been checked against the real object."),
        gate_board=gate_board(),
        metadata={"input_image": image_name, "input_sha256": image_sha, "counts_as_evidence": False,
                  "model": hypothesis.notes, "seconds": hypothesis.runtime_seconds,
                  "peak_vram_mb": hypothesis.peak_vram_mb})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splats", type=int, default=60000)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--device", default="cuda:0", help="use cpu if the GPU is busy")
    a = ap.parse_args(argv)
    from rhan.hypotheses.triposr import TripoSRBackend
    path, out = Path(a.image).expanduser(), Path(a.out_dir).expanduser()
    image, mask, rgba = cutout(path)
    hypothesis = TripoSRBackend(mc_resolution=a.resolution, device=a.device).generate(image, mask)
    session = build_session(hypothesis, "input.png", hashlib.sha256(path.read_bytes()).hexdigest(), a.splats)
    out.mkdir(parents=True, exist_ok=True)
    session.why = session_log(out, hashlib.sha256(path.read_bytes()).hexdigest(), hypothesis,
                              hypothesis.runtime_seconds)
    export_viewer(session, out)
    rgba.save(out / "input.png")
    print(f"wrote {out} ({hypothesis.runtime_seconds:.1f}s model time)")
    print(f"view it:  cd {out} && python3 -m http.server 8765   then open http://localhost:8765")
    return 0


if __name__ == "__main__":
    sys.exit(main())

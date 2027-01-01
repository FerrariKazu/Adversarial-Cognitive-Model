#!/usr/bin/env python3
"""One photo -> 3D guesses -> offline 3D viewer folder. A demo, never evidence.

Each model has its own environment (the model code lives outside this repository). The second
guess is optional; with it the viewer also shows RHAN's support map (seen / agreed / disputed).

  ~/rhan_models/stable_fast_3d/venv/bin/python scripts/make_demo_session.py --image photo.png \\
      --save-hypothesis second.npz --backend stable_fast_3d
  ~/rhan_models/triposr/venv/bin/python scripts/make_demo_session.py --image photo.png \\
      --second second.npz --out-dir OUT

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
    """Area-weighted surface points with the colour of their triangle's first vertex and its normal."""
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    u, w = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    points = (1 - u) * a[pick] + u * (1 - w) * b[pick] + u * w * c[pick]
    colours = None if colors is None else np.asarray(colors)[f[pick, 0], :3]
    normals = np.cross(b - a, c - a)[pick]
    return points, colours, normals / np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)


def gate_board():
    """What RHAN's own gate code says with no confirmatory evidence supplied."""
    from rhan.evaluation.gates import default_gate_specs, evaluate_gate
    board = []
    for gate, spec in sorted(default_gate_specs().items(), key=lambda kv: int(kv[0][1:])):
        report = evaluate_gate(spec, {}, {}, n_clusters=0)
        note = report.reasons[0] if report.reasons else None
        board.append(GateResult(gate=gate, status=report.status.value, note=note))
    return board


def session_log(out: Path, image_sha: str, hypothesis, seconds: float, support=None):
    """Hash-chained record of what was seen, guessed and left unknown. Notes, never evidence."""
    from rhan.ledger.ledger import EvidenceLedger
    path = out / "ledger.jsonl"
    path.unlink(missing_ok=True)
    ledger = EvidenceLedger(path=path, ledger_id="demo-session")
    notes = [("seen", f"one photo, sha256 {image_sha[:12]}"),
             ("guessed", f"3D shape by {hypothesis.backend} in {seconds:.0f}s; PREDICTED, not evidence"),
             ("unknown", "back and sides were not photographed; their shape is invented"),
             ("unknown", "real size: one photo without a reference object gives no scale")]
    if support:
        f = support["fractions"]
        names = ", ".join(o["backend"] for o in support["others"])
        notes += [("guessed", f"{support['other_guesses']} other 3D shapes by {names}; PREDICTED, not evidence"),
                  ("compared", f"{f['seen']:.0%} visible in the photo, {f['agreed']:.0%} hidden with surface "
                               f"in at least {support['min_agree']} of {support['other_guesses']} other shapes, "
                               f"{f['disputed']:.1%} hidden and disputed; on average "
                               f"{support['second_only']:.1%} of another shape is missing from the first; "
                               f"agreement is not proof"),
                  ("next", f"photograph from {support['next_view_azimuth_deg']:.0f} degrees, where most "
                           f"{'disputed' if f['disputed'] >= 0.02 else 'unphotographed'} surface comes into view")]
    cites = []
    for kind, text in notes:
        entry = ledger.append_note({"kind": kind, "text": text})
        cites.append(LedgerCitation(index=entry["i"], kind=kind, hash=entry["hash"], summary=text))
    ledger.verify().raise_if_bad()
    return cites


def save_hypothesis(path: Path, hypothesis, image_sha: str) -> None:
    g = hypothesis.geometry
    np.savez_compressed(path, vertices=g.vertices, faces=g.faces,
                        colors=np.zeros((0, 3)) if g.colors is None else g.colors,
                        info=json.dumps({"backend": hypothesis.backend, "seconds": hypothesis.runtime_seconds,
                                         "peak_vram_mb": hypothesis.peak_vram_mb, "input_sha256": image_sha}))


def load_hypothesis(path: Path, image_sha: str) -> dict:
    with np.load(path) as f:
        out = {"vertices": f["vertices"].astype(float), "faces": f["faces"].astype(int),
               "colors": f["colors"] if len(f["colors"]) else None, **json.loads(str(f["info"]))}
    if out["input_sha256"] != image_sha:
        raise SystemExit("the second guess was made from a different photo")
    return out


def _normalised(points):
    centre = (points.max(0) + points.min(0)) / 2
    return (points - centre) / float(np.ptp(points, axis=0).max())


def align_second(primary: np.ndarray, second: np.ndarray, normals: np.ndarray):
    """Put the second guess in the first one's frame using only what the photo could see.

    The models disagree about which way is forward, so four quarter turns about the up axis are
    tried and the one with the lowest error on the photographed surface is kept.
    """
    from scipy.spatial import cKDTree

    from rhan.hypotheses.agreement import view_direction, visible_from
    from rhan.hypotheses.bakeoff import align_rigid
    seen = visible_from(primary, view_direction(0, 0), normals=normals)
    tries = []
    for yaw in (0, 90, 180, 270):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        turned = _normalised(second @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T)
        aligned = align_rigid(turned, primary, observed_mask=seen, allow_scale=True)
        error = float(cKDTree(aligned).query(primary[seen])[0].mean())
        tries.append((error, yaw, aligned))
    tries.sort(key=lambda t: t[0])
    info = {"yaw_deg": tries[0][1], "seen_error": tries[0][0], "runner_up_error": tries[1][0]}
    return tries[0][2], info


def support_layer(primary: np.ndarray, colours, others: list, normals: np.ndarray):
    """RHAN's own output: each point of the first guess labelled by how much supports it."""
    from scipy.spatial import cKDTree

    from rhan.hypotheses.agreement import next_best_view, support_map
    result = support_map(primary, others, normals=normals)
    labels = result["labels"]
    paint = np.full((len(primary), 3), 150.0) if colours is None else np.asarray(colours, float).copy()
    paint[labels == "agreed"] = (20, 128, 122)
    paint[labels == "disputed"] = (222, 82, 37)
    weights = (labels == "disputed").astype(float)
    if weights.mean() < 0.02:          # too little dispute to steer by: aim at what the photo missed
        weights = np.ones(len(primary))
    azimuth, share = next_best_view(primary, result["seen"], weights, normals=normals)
    tree = cKDTree(primary)
    second_only = float(np.mean([(tree.query(o)[0] > result["tolerance"]).mean() for o in others]))
    hidden = result["supporters"][~result["seen"]]
    summary = {"fractions": result["fractions"], "tolerance": result["tolerance"],
               "other_guesses": len(others), "min_agree": result["min_agree"],
               "hidden_by_supporters": [float((hidden == k).mean()) if hidden.size else 0.0
                                        for k in range(len(others) + 1)],
               "second_only": second_only,
               "next_view_azimuth_deg": azimuth, "next_view_share": share}
    codes = np.where(labels == "seen", 0, np.where(labels == "agreed", 1, 2))
    return paint.astype(int), codes, summary


def build_session(hypothesis, image_name: str, image_sha: str, splats: int, second=None) -> Session:
    g = hypothesis.geometry
    # TripoSR is z-up; the viewer (three.js) is y-up.
    verts = np.asarray(g.vertices, float)[:, [1, 2, 0]]
    faces = np.asarray(g.faces, int)
    points, colours, normals = coloured_samples(verts, faces, g.colors, splats)
    splat = {"format": "splat", "points": np.round(points, 4).tolist(), "splat_scale": 0.006,
             "colors": None if colours is None else colours.astype(int).tolist()}
    layers, support = [], None
    if second:
        guesses = []
        for i, one in enumerate(second, 1):
            other, other_colours, other_normals = coloured_samples(one["vertices"], one["faces"], one["colors"], splats, seed=i)
            aligned, fit = align_second(points, other, normals)
            if other_colours is None:          # a model with shape only: shade it so the form reads
                lit = np.abs(other_normals @ np.array([0.4, 0.7, 0.6]) / np.linalg.norm([0.4, 0.7, 0.6]))
                other_colours = np.repeat((70 + 130 * lit)[:, None], 3, axis=1)
            guesses.append((one, aligned, other_colours, fit))
        paint, codes, support = support_layer(points, colours, [g[1] for g in guesses], normals)
        support.update(others=[{"backend": o["backend"], "seconds": o["seconds"], "alignment": fit}
                               for o, _, _, fit in guesses])
        layers = [HypothesisGeometry(backend=o["backend"], visible=False, geometry={
                      "format": "splat", "points": np.round(aligned, 4).tolist(), "splat_scale": 0.006,
                      "colors": None if c is None else c.astype(int).tolist()}) for o, aligned, c, _ in guesses]
        layers.append(HypothesisGeometry(backend="rhan-support-map", visible=False, geometry={
                      "format": "splat", "points": splat["points"], "splat_scale": 0.006,
                      "colors": paint.tolist(), "labels": codes.tolist()}))
    mesh = {"format": "mesh", "vertices": np.round(verts, 4).tolist(), "faces": faces.tolist()}
    return Session(
        session_id=f"demo-{image_sha[:12]}", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        hypotheses=[HypothesisGeometry(backend="triposr-splats", geometry=splat),
                    HypothesisGeometry(backend="triposr-mesh", geometry=mesh, visible=False)] + layers,
        uncertainty=Uncertainty(note="One photo. The unseen sides are invented by the models and nothing "
                                     "here has been checked against the real object."),
        gate_board=gate_board(),
        metadata={"support": support, "input_image": image_name, "input_sha256": image_sha, "counts_as_evidence": False,
                  "model": hypothesis.notes, "seconds": hypothesis.runtime_seconds,
                  "peak_vram_mb": hypothesis.peak_vram_mb})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--second", nargs="+", default=[], help="other guesses saved with --save-hypothesis")
    ap.add_argument("--save-hypothesis", help="only run --backend and save its guess to this .npz")
    ap.add_argument("--backend", default="triposr", choices=("triposr", "stable_fast_3d", "shap_e", "hunyuan3d_2mini"))
    ap.add_argument("--splats", type=int, default=60000)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--device", default="cuda:0", help="use cpu if the GPU is busy")
    a = ap.parse_args(argv)
    if not (a.out_dir or a.save_hypothesis):
        ap.error("give --out-dir or --save-hypothesis")
    if a.backend != "triposr" and not a.save_hypothesis:
        ap.error("the viewer's main guess is TripoSR; save other backends with --save-hypothesis")
    path = Path(a.image).expanduser()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    second = [load_hypothesis(Path(p).expanduser(), sha) for p in a.second]
    image, mask, rgba = cutout(path)
    if a.backend == "triposr":
        from rhan.hypotheses.triposr import TripoSRBackend
        hypothesis = TripoSRBackend(mc_resolution=a.resolution, device=a.device).generate(image, mask)
    elif a.backend == "hunyuan3d_2mini":
        from rhan.hypotheses.hunyuan import Hunyuan3D2MiniBackend
        hypothesis = Hunyuan3D2MiniBackend(device=a.device).generate(image, mask)
    elif a.backend == "shap_e":
        from rhan.hypotheses.shap_e import ShapEBackend
        hypothesis = ShapEBackend(device=a.device).generate(image, mask)
    else:
        from rhan.hypotheses.sf3d import StableFast3DBackend
        hypothesis = StableFast3DBackend(device=a.device).generate(image, mask)
    if a.save_hypothesis:
        save_hypothesis(Path(a.save_hypothesis).expanduser(), hypothesis, sha)
        print(f"saved {a.save_hypothesis} ({hypothesis.runtime_seconds:.1f}s, {hypothesis.peak_vram_mb} MB)")
        return 0
    out = Path(a.out_dir).expanduser()
    session = build_session(hypothesis, "input.png", sha, a.splats, second)
    out.mkdir(parents=True, exist_ok=True)
    session.why = session_log(out, sha, hypothesis, hypothesis.runtime_seconds, session.metadata["support"])
    export_viewer(session, out)
    rgba.save(out / "input.png")
    print(f"wrote {out} ({hypothesis.runtime_seconds:.1f}s model time)")
    if second:
        print(json.dumps(session.metadata["support"], indent=1))
    print(f"view it:  cd {out} && python3 -m http.server 8765   then open http://localhost:8765")
    return 0


if __name__ == "__main__":
    sys.exit(main())

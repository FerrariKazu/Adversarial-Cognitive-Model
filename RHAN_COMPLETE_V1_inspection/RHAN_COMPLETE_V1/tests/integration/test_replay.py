"""Replay recording, geometry backends and the static viewer (D-061)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from rhan.api.replay import drive
from rhan.core.errors import ConfigError
from rhan.orchestration.evaluate import dev_replay
from rhan.replay import (ColmapBackend, GeometryError, NullBackend, PlyBackend, PointCloudBackend, ReplayError, SyntheticBackend, build_replay, export_viewer, read_ply,
                         validate_replay)


@pytest.fixture(scope="module")
def episode(smoke_run):
    dr = dev_replay(smoke_run.dir, n_sequences=3)
    res = drive(dr.system, dr.world(dr.keys[0]), "plan", session_id="rp/x")
    return dr, res


def test_replay_matches_the_session_it_records(episode):
    _, res = episode
    doc = build_replay(res.session, res.decision, geometry=SyntheticBackend(n=500), budget=5.0)
    validate_replay(doc)
    s = res.session
    assert len(doc["steps"]) == s.n_observations and doc["final"]["decision"] == res.decision.decision.value
    assert doc["ledger"]["head"] == s.ledger.head and doc["ledger"]["count"] == len(s.ledger)
    assert abs(doc["steps"][-1]["spent"] - s.spent) < 1e-5
    assert all(abs(sum(st["belief"]) - 1) < 1e-3 for st in doc["steps"])
    assert [st["top"] for st in doc["steps"]][-1] == s.system.classes.names[s.snapshot.top_class]
    L = doc["geometry"]["layers"][0]
    assert L["provenance"] == "SYNTHETIC_PLACEHOLDER" and L["is_evidence"] is False and len(L["coverage_mask"]) == L["n"] == 500
    assert any("SYNTHETIC PLACEHOLDER" in t for t in doc["limits"])


def test_recording_does_not_touch_the_session(episode):
    _, res = episode
    s = res.session
    before = (s.ledger.head, json.dumps(s.candidate_log, sort_keys=True), s.spent)
    build_replay(s, res.decision, geometry=SyntheticBackend(n=300))
    build_replay(s, res.decision, geometry=SyntheticBackend(n=300))
    assert (s.ledger.head, json.dumps(s.candidate_log, sort_keys=True), s.spent) == before


def test_validate_catches_tampering(episode):
    _, res = episode
    doc = build_replay(res.session, res.decision)
    bad = copy.deepcopy(doc)
    bad["ledger"]["entries"][0]["preimage"] += "x"
    with pytest.raises(ReplayError):
        validate_replay(bad)
    bad = copy.deepcopy(doc)
    bad["final"]["decision"] = "ACCEPT" if doc["final"]["decision"] != "ACCEPT" else "ABSTAIN"
    with pytest.raises(ReplayError, match="content_sha256"):
        validate_replay(bad)
    bad = copy.deepcopy(doc)
    bad["badge"] = "LIVE"
    with pytest.raises(ReplayError):
        validate_replay(bad)


def test_null_backend_replays_without_geometry(episode):
    _, res = episode
    doc = build_replay(res.session, res.decision, geometry=NullBackend())
    assert doc["geometry"]["layers"] == [] and doc["limits"] == ["development scope: no gate has passed and the sealed test set was never opened",
                                                                "the geometry layer, if any, is not part of the evidence"]


def test_ply_ascii_binary_and_colmap_readers(tmp_path):
    pts = np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6]], np.float32)
    (tmp_path / "a.ply").write_text("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                                    + "\n".join(f"{p[0]} {p[1]} {p[2]} 10 20 30" for p in pts) + "\n")
    p, c = read_ply(tmp_path / "a.ply")
    assert np.allclose(p, pts) and c.tolist() == [[10, 20, 30]] * 3
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    arr = np.zeros(3, dt); arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    (tmp_path / "b.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n" + arr.tobytes())
    p, c = read_ply(tmp_path / "b.ply")
    assert np.allclose(p, pts) and c is None
    (tmp_path / "bad.ply").write_bytes(b"ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
    with pytest.raises(GeometryError):
        read_ply(tmp_path / "bad.ply")
    d = tmp_path / "m"; d.mkdir()
    (d / "points3D.txt").write_text("# header\n1 0.1 0.2 0.3 255 0 0 0.5 1 2\n2 1 1 1 0 255 0 2.5 1 2\n")
    lay = ColmapBackend(d).layer()
    assert lay.provenance == "RECONSTRUCTED" and len(lay.points) == 2
    assert len(ColmapBackend(d, max_error=1.0).layer().points) == 1
    with pytest.raises(GeometryError):
        ColmapBackend(tmp_path).layer()
    with pytest.raises(GeometryError):
        PointCloudBackend(np.array([[np.nan, 0, 0]]))
    with pytest.raises(ConfigError):
        PointCloudBackend(pts, provenance="TRUE_GEOMETRY")


def test_export_writes_a_self_contained_page(episode, tmp_path):
    _, res = episode
    doc = build_replay(res.session, res.decision, geometry=SyntheticBackend(n=800), budget=5.0)
    idx = export_viewer(doc, tmp_path / "v")
    files = {p.name for p in idx.parent.iterdir()}
    assert {"index.html", "app.js", "style.css", "three.min.js", "replay_data.js", "replay.json", "THREE_LICENSE.txt"} <= files
    html = idx.read_text()
    assert "http://" not in html and "https://" not in html
    assert json.loads((idx.parent / "replay.json").read_text())["content_sha256"] == doc["content_sha256"]


def test_viewer_in_a_real_browser(episode, tmp_path):
    """Loads the exported page from file://, plays it, verifies the hash chain in the browser, tampers, and checks the break is reported (skipped when Chromium is unavailable)."""
    sync = pytest.importorskip("playwright.sync_api")
    _, res = episode
    doc = build_replay(res.session, res.decision, geometry=SyntheticBackend(n=1500), budget=5.0)
    idx = export_viewer(doc, tmp_path / "v")
    errors = []
    try:
        with sync.sync_playwright() as p:
            b = p.chromium.launch(args=["--use-gl=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1280, "height": 760})
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            pg.goto(idx.as_uri())
            pg.wait_for_function("window.__rhan !== undefined", timeout=15000)
            assert pg.inner_text("#badge").startswith("REPLAY")
            assert pg.evaluate("window.__sha256('abc')") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            pg.evaluate(f"window.__rhan.setStep({len(doc['steps']) - 1})")
            assert doc["final"]["decision"] in pg.inner_text("#final")
            pg.click("#verify")
            assert "All" in pg.inner_text("#verifyout") and "intact" in pg.inner_text("#verifyout")
            pg.click("#tamper")
            assert "broken" in pg.inner_text("#verifyout")
            pg.click("#reset")
            pg.click("#verify")
            assert "intact" in pg.inner_text("#verifyout")
            pg.screenshot(path=str(tmp_path / "shot.png"))
            b.close()
    except sync.Error as e:                                           # no browser binary in this environment
        pytest.skip(f"browser unavailable: {e}")
    assert not errors, errors
    assert (tmp_path / "shot.png").stat().st_size > 5000

"""Round 11 unit tests: session schema and offline viewer export."""
from __future__ import annotations

import json

import pytest

from rhan.demo_viewer.viewer import export_viewer
from rhan.session_schema import (GateResult, HypothesisGeometry, LedgerCitation, ObservedGeometry,
                                 SCHEMA_VERSION, Session, load_session, save_session, validate_session)


def _session() -> Session:
    return Session(
        session_id="demo",
        observed_geometry=[ObservedGeometry(points=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])],
        hypotheses=[HypothesisGeometry(backend="triposr", geometry={"format": "points", "points": [[0.5, 0.5, 0.5]]})],
        why=[LedgerCitation(index=0, kind="evidence", hash="abc123", summary="first")],
        gate_board=[GateResult(gate="G12", status="BLOCKED")],
    )


def test_session_round_trip(tmp_path):
    s = _session()
    p = save_session(s, tmp_path / "session.json")
    got = load_session(p)
    assert got.schema_version == SCHEMA_VERSION
    assert got.session_id == "demo"
    assert got.hypotheses[0].provenance == "PREDICTED"
    assert got.gate_board[0].status == "BLOCKED"


def test_session_validation_rejects_bad_documents():
    doc = _session().to_dict()
    validate_session(doc)
    with pytest.raises(ValueError):
        validate_session({**doc, "schema_version": "rhan-session/999"})
    with pytest.raises(ValueError):
        validate_session({**doc, "session_id": 5})
    with pytest.raises(ValueError):
        validate_session({**doc, "hypotheses": [{"provenance": "OBSERVED", "backend": "x"}]})
    with pytest.raises(ValueError):
        validate_session({**doc, "gate_board": [{"gate": "G", "status": "MAYBE"}]})


def test_viewer_export_writes_offline_files(tmp_path):
    out = tmp_path / "viewer"
    index = export_viewer(_session(), out)
    assert index.exists() and index.name == "index.html"
    doc = json.loads((out / "session.json").read_text(encoding="utf-8"))
    validate_session(doc)
    for name in ("index.html", "style.css", "app.js", "three.module.js", "three.core.js", "three.webgpu.js",
                 "three.tsl.js", "three.nodes.js", "addons/loaders/OBJLoader.js", "addons/loaders/PLYLoader.js",
                 "addons/loaders/GLTFLoader.js", "addons/postprocessing/Pass.js"):
        assert (out / name).exists(), name
    app = (out / "app.js").read_text(encoding="utf-8")
    assert "EOF" not in app
    # The splat library must be an ES module and must be imported by app.js.
    assert ".cjs" not in app
    assert "gaussian-splat-lite" in app
    assert "import" in app.splitlines()[0] or any(
        line.strip().startswith("import ") and "gaussian-splat-lite" in line for line in app.splitlines())
    bundles = [p.name for p in out.iterdir() if "gaussian-splat-lite" in p.name]
    assert bundles and all(not n.endswith(".cjs") for n in bundles)
    assert (out / bundles[0]).stat().st_size > 1000
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "app.js" in html and "importmap" in html

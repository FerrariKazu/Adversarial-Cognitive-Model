"""Architecture invariants checked statically over the whole package (AST), so a future edit cannot silently break them."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "rhan"
FORBIDDEN_RUNTIME = {"anthropic", "openai", "cohere", "mistralai", "groq", "google.generativeai", "vertexai", "together", "replicate"}


def _modules():
    for p in sorted(PKG.rglob("*.py")):
        yield p, ast.parse(p.read_text(), filename=str(p))


def _imports(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name, n.lineno
        elif isinstance(n, ast.ImportFrom):
            yield ("." * n.level) + (n.module or ""), n.lineno


def test_no_proprietary_model_api_is_imported_anywhere():
    bad = [(str(p.relative_to(ROOT)), name, ln) for p, t in _modules() for name, ln in _imports(t)
           if any(name == f or name.startswith(f + ".") for f in FORBIDDEN_RUNTIME)]
    assert not bad, bad
    for f in list((ROOT / "requirements").glob("*.txt")) + [ROOT / "pyproject.toml"]:
        txt = f.read_text().lower()
        assert not any(w in txt for w in ("anthropic", "openai", "cohere", "mistralai")), f


def test_core_depends_on_nothing_else_in_the_package():
    for p in sorted((PKG / "core").glob("*.py")):
        for name, ln in _imports(ast.parse(p.read_text())):
            assert not (name.startswith("..") and not name.startswith("..core")), (p.name, name, ln)
            assert not name.startswith("rhan.") or name.startswith("rhan.core"), (p.name, name, ln)


# Production code may append evidence in exactly three places.  The only other call sites are NEGATIVE-CONTROL PROBES inside stage validation code: each
# attempts an append on a throw-away log/ledger and records whether the refusal fired.  They are pinned by (file, function), not by file, so a new call
# site anywhere else - including elsewhere in the same stage module - fails this test.
PRODUCTION_APPENDERS = {"rhan/active_perception/environment.py", "rhan/belief/engine.py", "rhan/ledger/ledger.py"}
NEGATIVE_CONTROL_PROBES = {
    ("rhan/orchestration/stage_active.py", "controller_safety_checks"): "S8: the controller-side event log must refuse an evidence record",
    ("rhan/orchestration/stage_causal.py", "inv_outcomes_only_from_executors"): "S9: the causal log must refuse an evidence record",
    ("rhan/orchestration/stage_perception.py", "oracle_refusal_control"): "S2: a throw-away ledger must refuse an oracle-sourced record",
}


def _append_evidence_sites():
    """(file, enclosing function or '<module>') of every ``.append_evidence(...)`` call in the package."""
    sites = set()
    for p, t in _modules():
        rel = str(p.relative_to(ROOT))
        fn_of = {}
        for fn in ast.walk(t):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for n in ast.walk(fn):
                    fn_of[id(n)] = fn.name                      # the innermost function wins (ast.walk visits outer functions first)
        for n in ast.walk(t):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append_evidence":
                sites.add((rel, fn_of.get(id(n), "<module>")))
    return sites


def test_only_the_environment_and_belief_engine_append_evidence():
    sites = _append_evidence_sites()
    stray = {(f, fn) for f, fn in sites if f not in PRODUCTION_APPENDERS and (f, fn) not in NEGATIVE_CONTROL_PROBES}
    assert not stray, stray


def test_every_negative_control_probe_still_exists():
    """A stale allow-list entry (probe renamed or deleted) would silently widen the exemption."""
    assert NEGATIVE_CONTROL_PROBES.keys() <= _append_evidence_sites()


@pytest.mark.parametrize("pkg", ["controller", "world_model", "causal"])
def test_controller_world_model_and_causal_engine_never_write_to_an_evidence_ledger(pkg):
    for p in sorted((PKG / pkg).glob("*.py")):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Attribute):
                assert n.attr not in {"append_evidence", "append_integration"}, (p.name, n.lineno)


def test_nothing_below_the_controller_imports_it():
    below = ["core", "ledger", "evidence", "belief", "reliability", "world_model", "active_perception", "objects", "perception", "datasets", "encoders",
             "causal", "simulator"]
    for pkg in below:
        for p in sorted((PKG / pkg).rglob("*.py")):
            for name, ln in _imports(ast.parse(p.read_text())):
                assert "controller" not in name.split("."), (str(p.relative_to(ROOT)), name, ln)


def test_production_integrator_default_admits_only_observed():
    from rhan.evidence import IntegratorConfig
    assert IntegratorConfig().allowed_provenance == ("OBSERVED",)


def test_causal_engine_is_isolated_from_prediction_perception_and_proposal_layers():
    """W7 may depend only on core, the (event) ledger, and -- for the evaluation harness -- evaluation statistics and the simulator.  In
    particular it cannot import the world model (a forecast of an experiment is not an outcome), the controller, or perception."""
    allowed = {"core", "ledger", "causal", "evaluation", "simulator"}
    for p in sorted((PKG / "causal").glob("*.py")):
        for name, ln in _imports(ast.parse(p.read_text())):
            if name.startswith(".."):
                top = name[2:].split(".")[0]
                assert top in allowed, (p.name, name, ln)
            elif name.startswith("rhan."):
                assert name.split(".")[1] in allowed, (p.name, name, ln)
    for f in ("engine.py", "inference.py", "experiments.py", "scm.py", "families.py"):       # the decision-bearing modules do not even need evaluation/simulator
        for name, ln in _imports(ast.parse((PKG / "causal" / f).read_text())):
            assert not (name.startswith("..") and name[2:].split(".")[0] in {"evaluation", "simulator"}), (f, name, ln)
    for p in sorted((PKG / "simulator").glob("causal_sandbox.py")):
        for name, ln in _imports(ast.parse(p.read_text())):
            assert not name.startswith("..") or name.startswith("..causal"), (p.name, name, ln)


def test_only_outcomes_from_executors_reach_the_causal_likelihood():
    """The only writers of the causal posterior state are ``_apply`` (called from ``_record``/``_restore``) -- no public method takes a
    probability, a forecast or a free-text claim and folds it in."""
    tree = ast.parse((PKG / "causal" / "engine.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CEEEngine")
    writers = set()
    for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Attribute) and t.attr in {"acc", "posterior"} and isinstance(t.value, ast.Name) and t.value.id == "self":
                        writers.add(fn.name)
    assert writers == {"__init__", "_apply"}, writers

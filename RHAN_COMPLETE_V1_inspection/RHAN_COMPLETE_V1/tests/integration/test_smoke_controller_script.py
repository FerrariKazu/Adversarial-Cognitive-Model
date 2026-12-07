"""``scripts/smoke_controller_llm.py``: the harness for trying a small open language model as the W6 controller (blocker B-010).

What is pinned here is the harness, run the way a user runs it (a separate process, another directory, no PYTHONPATH): its ``--selftest`` mode drives a scripted stand-in model through the real
guarded path over the DEV replay of a finished run, reports honestly (fallbacks counted, nothing claimed about performance), writes nothing into the run, and is repeatable; and every misuse is
refused with a message instead of a traceback or a half-loaded model.  Nothing here loads a real model: this workspace has none (B-010), and these tests say nothing about one.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline_support import tree_digest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "smoke_controller_llm.py"


def run(args, cwd, timeout=300):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "RHAN_TEST_SMOKE_RUN", "RHAN_TEST_S1_RUN")}
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def selftest(smoke_run, tmp_path_factory):
    cwd = tmp_path_factory.mktemp("llm_script_cwd")
    before = tree_digest(smoke_run.dir)
    out = cwd / "report.json"
    first = run(["--run-dir", smoke_run.dir, "--selftest", "--out", out], cwd)
    second = run(["--run-dir", smoke_run.dir, "--selftest"], cwd)
    return {"first": first, "second": second, "out": out, "before": before, "after": tree_digest(smoke_run.dir)}


def test_selftest_succeeds_and_reports_what_it_is(selftest):
    r = selftest["first"]
    assert r.returncode == 0, r.stderr[-800:]
    rep = json.loads(r.stdout)
    assert rep["selftest"] is True
    assert "stand-in" in rep["reading"], "the report must say it checks the harness and nothing about any model"
    assert rep["claims_nothing_about"].startswith("task performance")
    assert rep["model"] == {"name": "selftest-scripted"}                   # a scripted model has no weights to fingerprint


def test_selftest_drives_the_real_guarded_path_and_counts_the_fallbacks(selftest):
    rep = json.loads(selftest["first"].stdout)
    assert rep["sequences"] == len(rep["episodes"]) >= 3
    assert rep["proposals"] == sum(e["n_proposals"] for e in rep["episodes"]) > 0
    assert rep["fallbacks"] == sum(e["n_fallback"] for e in rep["episodes"])
    assert rep["fallback_rate"] == pytest.approx(rep["fallbacks"] / rep["proposals"])
    # the stand-in's first reply is not JSON: the very first step must have been rescued by the deterministic fallback, and both sources must appear
    assert rep["fallbacks"] >= 1
    assert "deterministic-v1" in rep["sources"] and "model:selftest-scripted" in rep["sources"]
    for e in rep["episodes"]:
        assert e["condition_hash"] and e["decision"] in {"ACCEPT", "RETAIN", "REVISE", "REQUEST_EVIDENCE", "ABSTAIN"}
        assert e["n_fallback"] <= e["n_proposals"]


def test_selftest_never_writes_into_the_run_and_is_repeatable(selftest):
    assert selftest["before"] == selftest["after"], "the harness must be read-only on the run"
    assert selftest["first"].stdout == selftest["second"].stdout, "same run, same stand-in, same report"


def test_out_file_equals_stdout(selftest):
    assert json.loads(selftest["out"].read_text()) == json.loads(selftest["first"].stdout)


@pytest.mark.parametrize("args, needle", [
    (["--selftest"], "--run-dir"),                                         # no run given
    (["--run-dir", "x"], "--model-id"),                                    # neither a model nor --selftest
    (["--run-dir", "x", "--model-id", "a/b"], "--revision"),               # an unpinned model is irreproducible
    (["--run-dir", "x", "--model-id", "a/b", "--selftest", "--revision", "c"], "not allowed"),   # both at once
])
def test_misuse_is_refused_with_usage_and_exit_2(args, needle, tmp_path):
    r = run(args, tmp_path)
    assert r.returncode == 2 and needle in r.stderr and "Traceback" not in r.stderr, r.stderr[-400:]


def test_a_directory_that_is_not_a_run_is_refused_before_any_model_is_loaded(tmp_path):
    r = run(["--run-dir", tmp_path, "--model-id", "a/b", "--revision", "abc123"], tmp_path)
    assert r.returncode == 2 and "not a run directory" in r.stderr and "Traceback" not in r.stderr, r.stderr[-400:]
    assert "transformers" not in r.stderr                                  # the run was checked first: nothing tried to load the model


def test_without_the_optional_dependency_a_real_model_is_a_clear_error(smoke_run, tmp_path):
    try:
        import transformers  # noqa: F401
        pytest.skip("transformers is installed: this error path cannot be reached here")
    except ImportError:
        pass
    r = run(["--run-dir", smoke_run.dir, "--model-id", "a/b", "--revision", "abc123"], tmp_path)
    assert r.returncode != 0 and "transformers" in r.stderr and "Traceback" not in r.stderr, r.stderr[-400:]


def test_the_script_never_imports_a_proprietary_model_api():
    text = SCRIPT.read_text(encoding="utf-8")
    for banned in ("import anthropic", "import openai", "from anthropic", "from openai"):
        assert banned not in text

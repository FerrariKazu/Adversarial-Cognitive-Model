"""The notebooks in a real Jupyter kernel.

``test_notebooks.py`` runs the code cells with a small in-process executor, which is fast and precise but is not Jupyter.  This file runs notebooks through ``nbclient`` in a separate
kernel process, the way Jupyter does, so that what only a kernel can break is covered: a cell that depends on state left in the test process, on ``PYTHONPATH``, on the working
directory, on ``__file__``, or on output that a kernel cannot serialise.  The kernel starts in the ``notebooks/`` directory without ``PYTHONPATH``, so the notebooks must find the
package themselves.  It does not run on Kaggle, and a kernel on this machine says nothing about Kaggle's.  Skipped when ``nbclient`` or a ``python3`` kernel is not installed
(``pip install -e ".[dev]"`` installs both).
"""
from __future__ import annotations

from pathlib import Path

import nbformat
import pytest

from pipeline_support import manifests

nbclient = pytest.importorskip("nbclient")
from nbclient import NotebookClient  # noqa: E402

try:
    from jupyter_client.kernelspec import KernelSpecManager
    KernelSpecManager().get_kernel_spec("python3")
except Exception:  # noqa: BLE001 - no kernel installed: skip the module
    pytest.skip("no python3 Jupyter kernel is installed", allow_module_level=True)

from rhan.kaggle.checkpoint_manager import STATE_DIR, load_state, verify_state  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"
FROM_NOTHING = ["00_environment_preflight", "01_data_audit", "02_feature_extraction"]
ON_FINISHED = ["03_object_representation", "05_evidence_integration", "08_active_perception", "09_reasoning_controller", "10_causal_engine", "11_complete_system_evaluation"]


def execute_in_kernel(name, base, monkeypatch):
    """Run every cell of one notebook in a fresh kernel; return (the executed notebook, the text of everything it printed, the error outputs)."""
    monkeypatch.setenv("RHAN_NB_BASE", str(base))
    monkeypatch.delenv("PYTHONPATH", raising=False)                         # the kernel inherits this environment: the notebook must locate `rhan` itself
    monkeypatch.delenv("RHAN_SESSION_HOURS", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    nb = nbformat.read(NB_DIR / f"{name}.ipynb", as_version=4)
    try:
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"{name} failed in a real kernel: {str(e)[-1500:]}")
    outs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])]
    text = "".join(o.get("text", "") for o in outs if o.output_type == "stream")
    return nb, text, [o for o in outs if o.output_type == "error"]


def test_notebooks_00_to_02_run_from_nothing_in_a_real_kernel(tmp_path, monkeypatch):
    base = tmp_path / "output"
    texts = {}
    for name in FROM_NOTHING:
        nb, texts[name], errors = execute_in_kernel(name, base, monkeypatch)
        assert not errors and all(c.get("execution_count") for c in nb.cells if c.cell_type == "code"), name
    assert "B-001" in texts[FROM_NOTHING[0]] and "exit code 0: done" in texts[FROM_NOTHING[0]]
    assert (base / "rhan_runs" / "smoke" / "audit" / "preaudit.json").is_file()
    assert "== S0 " in texts[FROM_NOTHING[2]] and "Traceback" not in texts[FROM_NOTHING[2]]
    states = list((base / STATE_DIR).glob("*.json"))
    assert len(states) == 1 and verify_state(base, load_state(states[0]))["ok"], "the kernel-run notebook must leave a verifiable hand-over state"


@pytest.fixture(scope="module")
def finished(smoke_run, tmp_path_factory):
    base = tmp_path_factory.mktemp("nbk_finished") / "output"
    smoke_run.copy_to(base / "rhan_runs" / "smoke")
    return base, manifests(base / "rhan_runs" / "smoke")


@pytest.mark.parametrize("name", ON_FINISHED)
def test_later_notebooks_run_in_a_real_kernel_without_recomputing_a_finished_run(name, finished, monkeypatch):
    base, before = finished
    nb, text, errors = execute_in_kernel(name, base, monkeypatch)
    assert not errors and "Traceback" not in text
    assert text.strip(), f"{name} printed nothing: its cells ran but showed no result"
    assert manifests(base / "rhan_runs" / "smoke") == before, f"{name} changed a finished stage"
    ledger = base / "rhan_runs" / "smoke" / "vault" / "ledger.jsonl"
    assert "gate_look" not in (ledger.read_text() if ledger.exists() else ""), "no notebook may take a sealed-test look"

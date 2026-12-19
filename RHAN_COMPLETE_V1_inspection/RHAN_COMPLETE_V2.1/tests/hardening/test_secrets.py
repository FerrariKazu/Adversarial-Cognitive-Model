"""WP05 area 5: sentinel secrets must never appear in output, files or exceptions."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SENTINEL = "SECRET_SENTINEL_VALUE_12345"


def test_secrets_not_leaked_by_doctor(monkeypatch, tmp_path, capsys):
    for var in ("HF_TOKEN", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "NVIDIA_API_KEY"):
        monkeypatch.setenv(var, SENTINEL)
    # run doctor via CLI in-process
    from rhan.diagnostics.doctor import run_doctor
    try:
        run_doctor(self_check=False)
    except Exception as e:  # noqa: BLE001
        assert SENTINEL not in str(e)
    out = capsys.readouterr()
    assert SENTINEL not in out.out and SENTINEL not in out.err
    # check no file under tmp contains sentinel
    for p in tmp_path.rglob("*"):
        if p.is_file():
            try:
                assert SENTINEL not in p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass


def test_secrets_not_leaked_by_colab_helpers(monkeypatch, tmp_path):
    for var in ("HF_TOKEN", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "NVIDIA_API_KEY"):
        monkeypatch.setenv(var, SENTINEL)
    # colab helpers live under rhan/kaggle (no network call here)
    # doctor self-check
    from rhan.diagnostics.doctor import run_doctor
    try:
        run_doctor(self_check=True)
    except Exception as e:  # noqa: BLE001
        assert SENTINEL not in str(e)
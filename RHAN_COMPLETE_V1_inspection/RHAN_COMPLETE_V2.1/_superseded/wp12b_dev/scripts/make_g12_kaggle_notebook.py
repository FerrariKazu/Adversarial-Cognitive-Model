#!/usr/bin/env python3
"""Write an .ipynb that runs the G12 toy pilot from a tarball input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_notebook(tarball_path: str = "/kaggle/input/rhan-complete/rhan.tar.gz") -> dict:
    cells = []
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [
        "# RHAN G12 toy pilot (clone-free)\n",
        "Runs on a tarball input. Secrets via Kaggle/Colab secrets or env only.\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import os, tarfile, sys\n",
        f"tarball = os.environ.get('RHAN_TARBALL', {tarball_path!r})\n",
        "extract = '/tmp/rhan'\n",
        "os.makedirs(extract, exist_ok=True)\n",
        "with tarfile.open(tarball) as t:\n",
        "    t.extractall(extract)\n",
        "sys.path.insert(0, extract)\n",
        "print('extracted', extract)\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import subprocess\n",
        "subprocess.run([sys.executable, 'scripts/g12_pilot.py', '--seed', '7', '--n-scenes', '20',\n",
        "               '--steps', '30', '--out', '/tmp/g12_toy_pilot.json'], check=True, cwd=extract)\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import json\n",
        "print(json.load(open('/tmp/g12_toy_pilot.json'))['status'])\n",
    ]})
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tarball", default="/kaggle/input/rhan-complete/rhan.tar.gz")
    a = ap.parse_args(argv)
    nb = build_notebook(a.tarball)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
#!/usr/bin/env python3
"""Generate notebooks/g12_pilot_kaggle.ipynb for the G12 DINOv2 toy pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DINOV2_REVISION = "4685c99dabffe5affac90bd99dbffd25801ae58d"
DINOV2_WEIGHTS_SHA256 = "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b"


def build_notebook(*, weights_path: str = "/kaggle/input/dinov2-vitb14/dinov2_vitb14.safetensors",
                   seeds: str = "7,8,9", batch_size: int = 8) -> dict:
    cells = []
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [
        "# RHAN G12 toy pilot on DINOv2 ViT-B/14\n",
        "\n",
        "Generated toy data only. `counts_as_evidence=False`; the G12 gate stays BLOCKED.\n",
        "The encoder is frozen DINOv2 ViT-B/14 from timm at the pinned revision; its weights are\n",
        "verified by SHA-256 before any run. No threshold is tuned until RHAN wins.\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import os, sys, tarfile, json, zipfile, subprocess, hashlib\n",
        "from pathlib import Path\n",
        "\n",
        "for _p in [Path.cwd(), *Path.cwd().parents, Path('/kaggle/working/RHAN_COMPLETE_V2.1'), *sorted(Path('/kaggle/input').glob('*'))]:\n",
        "    if (_p / 'rhan' / '__init__.py').is_file():\n",
        "        sys.path.insert(0, str(_p))\n",
        "        ROOT = _p\n",
        "        break\n",
        "else:\n",
        "    raise SystemExit('Attach the RHAN_COMPLETE_V2.1 directory so that rhan can be imported.')\n",
        "print('ROOT =', ROOT)\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        f"WEIGHTS_PATH = {weights_path!r}\n",
        f"WEIGHTS_SHA256 = {DINOV2_WEIGHTS_SHA256!r}\n",
        f"SEEDS = {[int(s) for s in seeds.split(',') if s.strip()]}\n",
        f"BATCH_SIZE = {int(batch_size)}\n",
        "OUT_DIR = Path('/kaggle/working/g12_pilot')\n",
        "OUT_DIR.mkdir(parents=True, exist_ok=True)\n",
        "\n",
        "h = hashlib.sha256()\n",
        "with open(WEIGHTS_PATH, 'rb') as fh:\n",
        "    for chunk in iter(lambda: fh.read(1024*1024), b''):\n",
        "        h.update(chunk)\n",
        "assert h.hexdigest() == WEIGHTS_SHA256, (h.hexdigest(), WEIGHTS_SHA256)\n",
        "print('weights sha256 verified:', h.hexdigest())\n",
        "print('pinned revision:', " + repr(DINOV2_REVISION) + ")\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "results = []\n",
        "for seed in SEEDS:\n",
        "    out = OUT_DIR / f'g12_pilot_seed{seed}.json'\n",
        "    cmd = [sys.executable, str(ROOT / 'scripts' / 'g12_pilot.py'),\n",
        "           '--seed', str(seed),\n",
        "           '--backbone', 'dinov2',\n",
        "           '--weights-file', WEIGHTS_PATH,\n",
        "           '--weights-sha256', WEIGHTS_SHA256,\n",
        "           '--device', 'cuda',\n",
        "           '--batch-size', str(BATCH_SIZE),\n",
        "           '--collect-predictions',\n",
        "           '--out', str(out)]\n",
        "    print('running', ' '.join(cmd))\n",
        "    subprocess.run(cmd, check=True, cwd=ROOT)\n",
        "    payload = json.loads(out.read_text())\n",
        "    assert payload['counts_as_evidence'] is False\n",
        "    results.append((seed, out, payload))\n",
        "    print('seed', seed, 'sanity_ok =', payload['sanity']['ok'])\n",
    ]})
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "summary = {\n",
        "    'counts_as_evidence': False,\n",
        "    'gate_status': 'BLOCKED',\n",
        "    'dinov2_revision': " + repr(DINOV2_REVISION) + ",\n",
        "    'weights_sha256': WEIGHTS_SHA256,\n",
        "    'batch_size': BATCH_SIZE,\n",
        "    'seeds': SEEDS,\n",
        "    'manifest_hashes': {str(s): p['manifest_hash'] for s, _, p in results},\n",
        "    'oracle_all_splits': {str(s): p['sanity']['oracle_eq_1_on_every_split'] for s, _, p in results},\n",
        "}\n",
        "(OUT_DIR / 'g12_pilot_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True))\n",
        "zip_path = Path('/kaggle/working/g12_pilot_results.zip')\n",
        "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:\n",
        "    for seed, out, payload in results:\n",
        "        z.write(out, out.name)\n",
        "        if payload.get('collect_predictions') is not False:\n",
        "            pass\n",
        "    z.write(OUT_DIR / 'g12_pilot_summary.json', 'g12_pilot_summary.json')\n",
        "print('wrote', zip_path)\n",
        "print(json.dumps(summary, indent=2, sort_keys=True))\n",
    ]})
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-path", default="/kaggle/input/dinov2-vitb14/dinov2_vitb14.safetensors")
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args(argv)
    nb = build_notebook(weights_path=a.weights_path, seeds=a.seeds, batch_size=a.batch_size)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
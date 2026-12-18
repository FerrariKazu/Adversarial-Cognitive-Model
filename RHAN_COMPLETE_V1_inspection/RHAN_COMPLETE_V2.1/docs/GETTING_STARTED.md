# Getting started

RHAN is a development-scope research library. No gate has passed and the sealed
TEST partition has never been opened.

## Install

Linux/WSL2 or Windows 11:

```bash
pip install rhan
rhan doctor
```

With optional extras:

```bash
pip install "rhan[encoders,llm,dev]"
```

Colab/Kaggle: install the wheel in a cell, then run `rhan doctor`.

## Quickstart (10 lines)

```python
from rhan.api.pipeline import Session
# use a finished run directory produced by the pipeline:
# rhan train --config configs/integrated/smoke_cpu.yaml --run-dir ./run
session = Session("./run")
print(session.status())
```

## rhan doctor

`rhan doctor` reports missing components and how to fix them. `rhan doctor --self-check`
runs a tiny synthetic end-to-end session on CPU (under 60 s).

## Where weights come from

Weights are never shipped in the wheel. They are downloaded from the Hugging Face
Hub at pinned revisions by the encoders extra, or supplied by you.

## What is research-only

LoopMap geometry, Real-IAD/MVTec/CO3D-derived artifacts and any artifact trained
on non-commercial data are research-only.

## Status

Development scope. Nothing is trained or scientifically validated.
```
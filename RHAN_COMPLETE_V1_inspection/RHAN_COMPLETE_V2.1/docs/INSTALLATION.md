# Installation

Three situations: a laptop or server (to read, test and run the smoke profile), a GPU machine, and Kaggle. None of them downloads datasets or model weights for you.

RHAN's own source code is proposed under Apache-2.0 (root `LICENSE`); owner and relevant rights-holder confirmation is outstanding, so the licence is not legally confirmed
(D-063). This is a research-preview candidate; it is not published on PyPI, so install it from a local copy or from a locally built wheel. Dataset and weight terms are separate
([`LICENSE_AND_DATA_RIGHTS.md`](LICENSE_AND_DATA_RIGHTS.md)).

## Requirements

- Python **3.10 or newer** (the test suite was last run on 3.13).
- Core packages (always): `numpy`, `scipy`, `pyyaml`, `pillow`, `torch >= 2.1`. Lower bounds are what the code is written against ([`requirements/base.txt`](../requirements/base.txt));
  the exact versions of the last full test run are in [`requirements/tested.txt`](../requirements/tested.txt).
- For real encoder weights: `timm`, `safetensors`, `huggingface_hub` (the `encoders` extra). For Kaggle: the `kaggle` extra (adds `psutil`, `nbformat`). For development: the `dev` extra.
- Optional, never needed by the default system: `transformers` and `accelerate` for a local language-model controller (the `llm` extra; blocker B-010 — never exercised).
- Disk: the code is small. A run's directory holds a feature cache (size depends on your dataset) and checkpoints; on Kaggle the output is capped at roughly 20 GiB and this code keeps to 18 GiB.

## 1. Anywhere: install, smoke test

```bash
cd RHAN_COMPLETE_V2.1
python -m venv .venv && . .venv/bin/activate          # optional
pip install -e ".[dev]"                                # or: pip install -r requirements/dev.txt  and run with PYTHONPATH=.
python -m rhan.orchestration.cli preflight --config configs/integrated/smoke_cpu.yaml --run-dir /tmp/rhan-smoke
python -m rhan.orchestration.cli train     --config configs/integrated/smoke_cpu.yaml --run-dir /tmp/rhan-smoke
python -m rhan.orchestration.cli status    --run-dir /tmp/rhan-smoke
```

The smoke profile builds a small synthetic multi-view dataset, uses a randomly initialised stand-in encoder and runs all ten stages on a CPU. **It exercises the machinery; its numbers describe a synthetic fixture and
carry no scientific weight.** With no `--config` and no run configuration the CLI says on stderr that it is using the built-in synthetic default (scope `smoke`), so a mechanics-only run cannot be mistaken
for a real one.

After `pip install -e .` the console script `rhan` is the same as `python -m rhan.orchestration.cli`. The top-level scripts in `scripts/` are thin wrappers for the individual commands.

Run the tests (the full suite, about a thousand tests, took 30 minutes on two CPU cores in the last run, and a few GiB of free disk: the preflight step blocks a run when free space is below its threshold, and the notebook tests then fail on purpose; the smoke pipeline is built once per session):

```bash
pytest tests -q                       # everything
pytest tests/unit -q                  # fast checks
RHAN_TEST_SMOKE_RUN=/some/dir pytest tests -q   # keep the finished smoke run between invocations (delete it whenever stage code changes)
```

## 2. A machine with GPUs

Install a CUDA build of PyTorch matching your driver (follow PyTorch's own instructions), then the package as above. Then:

```bash
python -m rhan.orchestration.cli preflight --config configs/integrated/kaggle_t4x2.yaml --run-dir runs/real --expect-gpus 2 --deep
```

`--deep` runs an NCCL all-reduce and an fp16 matmul on the target machine, which a device count cannot tell you. The code paths for fp16, NCCL and two-process training exist and have been tested only on the CPU
(blocker B-002): treat the first GPU run as a test of the machinery.

## 3. Kaggle (2 × T4)

Follow [`../kaggle/README.md`](../kaggle/README.md). In short: attach this repository (as a dataset), your image dataset, the pinned encoder weights file, and (optionally) a secret `HF_TOKEN`; open
`notebooks/00_environment_preflight.ipynb`, set `PROFILE = "kaggle"` and the three paths; do not reinstall `torch` (the image's CUDA build is the right one; `requirements/kaggle.txt` leaves it alone). Kaggle's session limit cannot
be read from inside a notebook, so set `SESSION_HOURS` yourself.

## What you must supply

| | How |
|---|---|
| image dataset (CO3D-style layout) | attach it; set `data.data_root` (the notebook's `DATA_ROOT`) |
| frozen encoder weights + their SHA-256 | attach the file; set `data.encoder_weights_file` and `data.encoder_weights_sha256`. Without the hash the weights are recorded but not checked |
| a data-rights review for the dataset | see [`LICENSE_AND_DATA_RIGHTS.md`](LICENSE_AND_DATA_RIGHTS.md) |
| gate thresholds | you derive and freeze them; none ship ([`SCIENTIFIC_GATES.md`](SCIENTIFIC_GATES.md)) |

## Verifying an install

`python -m rhan.orchestration.cli blockers` lists what is open. `python -m rhan.orchestration.cli verify-artifacts --run-dir <run>` re-hashes a run's recorded outputs.
`python scripts/make_notebooks.py --check` confirms the notebooks are what the generator produces. If imports fail with `No module named 'rhan'`, install with `pip install -e .` or run from the repository
root (the notebooks find it themselves).

## Uninstalling and cleaning

`pip uninstall rhan`. Run directories are self-contained; deleting one deletes its checkpoints, caches and ledgers. The pipeline writes only inside the run directory you pass; the notebooks write inside their output directory
(`/kaggle/working` on Kaggle, `.rhan_notebooks/` in the repository elsewhere, or `RHAN_NB_BASE`).

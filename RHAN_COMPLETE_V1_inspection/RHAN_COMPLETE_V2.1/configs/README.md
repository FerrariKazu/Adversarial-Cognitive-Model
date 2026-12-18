# Configuration files

A run is described by ONE file (`RunConfig`: `name`, `seed`, `data:`, `stages:`, session limits).  Files can `include:` others; the including file wins on
conflicts and later includes win over earlier ones.  Every file here loads on its own, so a subsystem can be run or tested in isolation.

| directory | stage(s) | what it holds |
|---|---|---|
| `_base/` | S0 + run settings | the shared data block and session limits (`smoke_cpu.yaml`, `kaggle_t4x2.yaml`) |
| `perception/` | S1 | semantic head on cached DINOv2 features |
| `object_representation/` | S2 | mask head, optional contrastive object encoder, object head |
| `reliability/` | S3 | calibration certificate, ensemble, error predictor, shift check |
| `evidence_integration/` | S4 | set-mode evidence pooling and the belief decision protocol |
| `world_model/` | S5, S6 | passive and action-conditioned latent world model (S6 = simulator only) |
| `active_perception/` | S7 | planners compared under equal conditions |
| `controller/` | S8 | reasoning controller (proposes only) |
| `cee/` | S9 (W7 part) | causal experimental engine runs |
| `integrated/` | S0-S9 | everything: `smoke_cpu.yaml` and `kaggle_t4x2.yaml` include all of the above |

`smoke_cpu.yaml` = synthetic fixture, seconds on a CPU, **no scientific weight** (scope `smoke`; its gate reports never count as evidence).
`kaggle_t4x2.yaml` = real data + the pinned frozen encoder, scope `development`, 2 x T4, 5 h sessions that stop cleanly and resume.

Rules that hold for every file
* Nothing here is a gate threshold.  Thresholds do not exist until they are derived on DEV data (or preregistered) and frozen with `rhan validate --specs`.
  Numbers below are operating sizes (steps, samples, bootstrap draws) and documented defaults.
* `data_root`, `cache_root`, `encoder_weights_file` and `encoder_weights_sha256` are yours to supply (placeholders say `REPLACE-WITH-...`).
  The code never downloads a dataset or weights.
* YAML pitfalls handled here: write `"off"` (quoted: bare `off` is the boolean false) and decimals (`0.001`, not `1e-3`, which YAML reads as a string).
* Override anything from the command line: `--set stages.S5.train.max_steps=8000 --set data.num_gpus=1`.

```
python -m rhan.orchestration.cli preflight --config configs/integrated/smoke_cpu.yaml --run-dir runs/smoke
python -m rhan.orchestration.cli train     --config configs/integrated/smoke_cpu.yaml --run-dir runs/smoke
python -m rhan.orchestration.cli validate  --run-dir runs/smoke
```

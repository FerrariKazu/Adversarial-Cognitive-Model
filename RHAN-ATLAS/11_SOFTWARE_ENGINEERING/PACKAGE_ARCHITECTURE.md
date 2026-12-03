# Package Architecture

**Status:** IMPLEMENTATION DETAIL · **Version:** 1.0

## Stack decision

Python 3.10, NumPy/SciPy for the mathematical core, PyTorch for encoders, Pillow
for image I/O, `jsonschema` for contract validation, PyYAML for config. These are
already present or lightweight. No new framework is required for the filter.

## Package layout (target)

```
rhan_atlas/
  contracts/        # dataclasses + JSON Schema binding; no dependencies
  observation/      # validation, hashes, canonicalisation, store
  perception/       # encoder wrappers, ontology, factor compiler
  association/      # cost matrix, gating, proposals
  inference/        # murty, branch_and_bound, particles, ukf, weights, resample
  evidence/         # factors, groups, dependence, reliability, conflicts
  belief/           # filter orchestration, snapshots, checkpoints, smoothing
  world/            # transition, observation model, events
  adaptive/         # VOI, VOC, policies, budgets
  decision/         # loss, abstain, escalate
  causal/           # SCM registry, do, counterfactual
  memory/           # five stores
  audit/            # append-only log, replay
  config/           # typed config, limits
  serialization/    # json/npz, hashing, atomic write
  cli/              # entry points
```

## Dependency direction

```
contracts ← observation ← perception ← association ← evidence
          ← inference ← belief ← world ← adaptive ← decision
          ← memory ← audit
config, serialization are leaves.
```

No upward import. `inference/` must not import `perception/` or `torch`; this keeps
the mathematical core testable on synthetic data.

## Testability requirement

The FL-RBPF core (`inference/`, `belief/`) must run with NumPy only and a synthetic
world generator. A separate integration layer wires the encoder.

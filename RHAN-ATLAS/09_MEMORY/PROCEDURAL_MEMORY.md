# Procedural Memory

**Status:** NORMATIVE · **Version:** 1.0

## Contents

Versioned policies and skills: decision thresholds, active-sensing policies,
computation policies, calibration maps, tool configurations.

## Contract

```
Procedure {
  procedure_id, version, scope, inputs, outputs,
  policy_artifact_id, calibration_version,
  performance: {metric, value, n, split},
  rollback_to
}
```

## Rules

- A procedure may be used only within its validated scope.
- Performance is reported with n and split; a single scenario is not evidence.
- A new version requires a regression check; a failed check keeps the old version.
- Rollback is explicit and audited.
- Procedural memory does not store evidence.

## Continual learning

Policy updates use held-out outcomes, not the current test set. Catastrophic
forgetting is monitored on a frozen regression suite.

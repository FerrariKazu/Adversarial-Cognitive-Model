# Error Handling

**Status:** NORMATIVE · **Version**: 1.0

## Exception hierarchy

```
RhanError
├── SchemaError
├── ValidationError
├── IncompleteInference (carries status)
├── BudgetExceeded (carries budget)
├── NumericalError (carries component)
├── UnsupportedCapability (carries capability)
└── IntegrityError (hash/version)
```

## Policy

- Never swallow an exception that changes a posterior.
- Convert expected mathematical failures into `InferenceStatus`, not crashes:
  assignment tail, numerical failure, budget.
- Unexpected exceptions fail the epoch; the belief is unchanged; the audit records
  the traceback id (not the full trace in user output).
- User-facing output must include the limitation string, not a bare "error".
- Retries are explicit, bounded, and audited.

## Fail-closed rules

- A schema mismatch rejects the record.
- A checkpoint hash mismatch refuses restore.
- A calibration mismatch refuses a calibrated decision.
- A missing provenance does not invent an id; it triggers fallback.
- A budget exhaustion does not silently reduce the mathematical guarantee.

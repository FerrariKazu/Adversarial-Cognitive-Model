# Conflict Model

**Status:** NORMATIVE · **Version:** 1.0

## Definition

A conflict exists when two or more factors assign materially different likelihoods
to the same proposition state, or when the posterior is multimodal in a way that
opposing evidence explains better than one mode.

## ConflictRecord

```
ConflictRecord {
  conflict_id, proposition, scope, factor_ids[],
  conflict_type: likelihood_opposition | assignment_ambiguity | temporal_reversal,
  severity: float,                # e.g. Jensen-Shannon distance between factor vectors
  retained: true,
  posterior_modes: [{state, mass}],
  resolution: unresolved | context_dependent | resolved_by_new_evidence,
  resolution_refs[], version
}
```

## Rules

1. Opposing evidence is retained; it is never averaged away just to produce a
   confident output.
2. A decision may proceed with a conflict if the task loss tolerates it; the
   decision record must include `conflict_ids` and `severity`.
3. A conflict above the configured severity threshold forces abstention or a
   request for information, depending on the decision policy.
4. Resolution requires new evidence or an explicit context variable; it is not
   achieved by weight tuning.
5. Conflicts are recomputed after every belief revision; resolved conflicts remain
   in the audit history.

## Distinction

A conflict is not a dependence relation and not a scene contradiction. It is a
property of the factor set relative to a proposition.

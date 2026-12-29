# Demo session JSON schema (step 9)

Schema version: `rhan-session/1`. Top-level fields: `schema_version`, `session_id`, `created_at`, `observed_geometry`, `hypotheses`, `uncertainty`, `why`, `gate_board`, `scale`, `metadata`. Hypothesis entries carry `label="hypothesis"` and provenance `PREDICTED`. Gate statuses are `PASS`, `FAIL`, `INCONCLUSIVE`, `BLOCKED`. F and G write to this schema.
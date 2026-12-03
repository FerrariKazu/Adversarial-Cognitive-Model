# Semantic Memory

**Status:** NORMATIVE · **Version:** 1.0

## Contents

Versioned facts and category knowledge with provenance and confidence: object
categories, color families, scene-relation vocabulary, task definitions.

## Contract

```
SemanticFact {
  fact_id, subject, relation, object, value,
  confidence, source, valid_from, valid_to,
  version, supersedes
}
```

## Rules

- Every fact has provenance; unsourced facts are `PROVISIONAL`.
- Conflicting facts are retained with a conflict id; resolution requires evidence.
- Semantic memory never overrides an observation factor silently.
- Expiration is explicit; expired facts are not used for a decision.
- Retrieval returns a versioned set; a decision records the version.

## Prohibited

Using an LLM-generated fact as ground truth without a source; treating a semantic
prior as an observation.

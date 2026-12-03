# Dependence Model

**Status:** NORMATIVE · **Version:** 1.1

## 1. Separation of concepts

| Concept | Representation | Meaning |
|---|---|---|
| Exact identity | `duplicate_of` | same observation, collapsed |
| Acquisition relationship | `acquisition_id`, session, sensor | shared capture conditions; not by itself statistical dependence |
| Shared physical source | `DependenceRecord.source_group` | verified common cause |
| Statistical dependence | `DependenceRecord` joint model | factors are not independent |
| Information overlap | `overlap_estimate` | measured, not assumed |
| Complementarity | `complementarity_estimate` | requires joint latent; unresolved |
| Unknown | `dependence=unknown` | sensitivity model set required |

An acquisition relationship is a provenance fact. It becomes statistical
dependence only through a verified joint model or a sensitivity model set. The two
claims are stored separately:

```
predictive_validated: bool       # held-out joint predictive likelihood
mechanism_identified: bool       # a physical/shared-cause mechanism is identified
```

Neither implies the other.

## 2. Representation

```
DependenceRecord {
  relation_id,
  factor_ids[],
  relation_type,
  source_group,
  shared_latent: {id, distribution} | null,
  dependence_strength: float | null,
  identified: bool,
  certificate: DependenceCertificate | null,
  evidence_refs[],
  version
}
```

`relation_type ∈ {exact_duplicate, same_acquisition, same_session,
same_source, shared_latent, near_duplicate, unknown}`.

A `DependenceCertificate` is required for any relation used as a joint likelihood.
It contains `certificate_id`, `method`, `issuer`, `issued_at`, `payload_sha256`,
`valid_until`, and `scope_factor_ids`. A provenance grouping certificate is not a
statistical-dependence ground-truth label.

## 3. Verified relations

For `exact_duplicate`, collapse to one witness before factor compilation.

For `same_acquisition`, `same_session`, `same_source`, or `shared_latent` **with a
valid certificate**, use one joint likelihood:

```
φ_g(x) = p_θ(E_g | x_scope(g), M_g)
```

The group is one factor, not a product of marginals. The certificate identifies
the grouping; it does not by itself establish that the likelihood model is
correct. Model correctness is a separate validation claim.

## 4. Unknown dependence: sensitivity model set

Unknown dependence must **not** produce an authoritative independent posterior.
The independent model is one candidate in a model set, not the default answer.

Let `ρ ∈ {0, 0.25, 0.5, 0.75, 1}` parameterize an equicorrelated Gaussian copula
over the binary evidence indicators in the group. Marginals are unchanged; `ρ=0`
is the independence candidate, `ρ=1` is the comonotone candidate. For each
candidate, compute a full posterior:

```
B_t(ρ_m) = update(B_{t-1}, φ_g(·; ρ_m)),   m = 0..4
```

Report:

```
DependenceSensitivityResult {
  relation_id,
  candidates: [{rho, posterior_summary, log_marginal}],
  posterior_range: {min, max} per reported quantity,
  decision_invariance: INVARIANT | SENSITIVE | NOT_EVALUATED,
  authoritative_single_posterior: false,
  independent_is_default: false
}
```

Rules:

- The authoritative object is the **set/range**, not any one candidate.
- `ρ=0` is labeled `INDEPENDENCE_CANDIDATE`, never "the posterior".
- A decision that needs one posterior must either use a pre-registered conservative
  bound from the set (and label it), or abstain with `DEPENDENCE_SENSITIVE`.
- If the decision is invariant across the set, it may proceed with
  `decision_invariance=INVARIANT` and the range attached.
- No component may silently select `ρ=0`, average the candidates, or report the
  independent candidate as authoritative.

The copula family is a sensitivity device, not an identified dependence mechanism.
It is explicitly scoped: it models common-mode correlation among binary evidence
indicators with fixed marginals; it does not establish a physical cause.

## 5. Near duplicates

`near_duplicate` is a probabilistic relation only. It may change a reliability
estimate or add a sensitivity candidate. It never establishes exact identity and
never collapses a record.

## 6. Missing provenance

If provenance is unavailable:

```
provenance_group = null
trusted_provenance = false
dependence = unknown
```

The observation is retained as its own record. It is not merged, not assigned a
fabricated group, and not aggregated by frame mean. Its dependence is handled by
the sensitivity model set above. This replaces the former frame-mean fallback,
which had no probability model and could not be scoped.

## 7. Claims and evidence base

Held-out predictive likelihood validates a **joint predictive model**. It does not
identify a physical dependence mechanism. The two claims are recorded separately.

Visual validity V1: sequence ICC 0.120 (p=.022), −0.060 after visual controls;
similarity and viewpoint separation co-occur (47.2% of within-sequence pairs are
both similar and >30° apart). Similarity must not be used as a dependence proxy.

## 8. Validation obligations

- `ρ=0` is present and labeled as a candidate, not a default.
- The posterior range contains every candidate posterior.
- A decision that changes across candidates is marked `SENSITIVE` and cannot be
  reported as a single authoritative posterior.
- A verified certificate is required for a joint likelihood; a provenance
  certificate alone does not set `mechanism_identified=true`.
- Missing provenance yields `null` + `unknown`, never a fabricated group or frame
  mean.
- Harness: `14_VALIDATION/harness/dependence_check.py`.

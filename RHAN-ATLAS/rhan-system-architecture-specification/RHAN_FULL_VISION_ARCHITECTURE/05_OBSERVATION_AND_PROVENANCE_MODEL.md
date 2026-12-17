# 05 — Observation and Provenance Model (OBM)

## 1. Tri-state field semantics

Every OR field is one of:

* `Known(value, verification)` with `verification ∈ {ATTESTED, VERIFIED, DERIVED, SELF_REPORTED}`
* `Unknown` — never silently replaced.
* `Assumed(value, assumption_id, prior)` — a recorded assumption with its own uncertainty. Assumptions can be revised, and every assumption has a consumer list in the trace.

| Verification | Meaning |
|--------------|---------|
| ATTESTED | Supplied by the source/platform; trust in the *supplier* is a separate quantity (provenance confidence) |
| VERIFIED | Independently checked (e.g., cryptographic signature, cross-check with an independent system, known construction by experimenter) |
| DERIVED | Computed by RHAN from other fields by a deterministic procedure (e.g., content hash) |
| SELF_REPORTED | Declared by an unverified party |

**Provenance confidence** $\kappa_f\in[0,1]$ per field: for DERIVED deterministic fields, $\kappa=1$; for ATTESTED fields, $\kappa$ is the learned/configured reliability of the supplier (from uncertainty/provenance memory); for UNKNOWN fields it is undefined (not zero).

## 2. Canonical Observation Record

| Field | Type | Notes |
|-------|------|-------|
| `or_id` | UUIDv7 | Assigned at ingestion |
| `content_hash` | SHA-256 over canonicalised payload | See §3 |
| `raw_ref` | URI | Immutable blob store (content-addressed) |
| `ingest_time` | timestamp | System clock |
| `capture_time` | `Known` or `Unknown` + $\sigma_\tau$ | Source clock |
| `source_id` | `Known` or `Unknown` | Entity that supplied the observation |
| `sensor_id` | `Known` or `Unknown` | Physical sensor |
| `capture_session_id` | `Known` or `Unknown` | Continuous acquisition session |
| `modality` | enum | Always known |
| `camera` | intrinsics $K$, extrinsics $[R, t]$, distortion, each field tri-state | Pose uncertainty covariance if known |
| `viewpoint` | derived from camera relative to entity | DERIVED once entity is associated |
| `spatial_meta` | GPS/IMU/depth ref, each tri-state | |
| `acquisition_context` | trigger type (user, scheduled, RHAN-requested, platform) | The origin of the request matters for selection bias |
| `quality_estimate` | vector (sharpness, exposure, occlusion, resolution) + $\Sigma$ | DERIVED by quality head; estimator version recorded |
| `known_reliability` | trust verdict $\in\{\texttt{VERIFIED\_TRUSTED},\texttt{VERIFIED\_UNTRUSTED},\texttt{UNKNOWN},\ldots\}$ with verification and precondition flags | |
| `relations` | pointer list into the relation store | Only *recorded* relations, with type and status |
| `transform_history` | list of known transformations applied (resize, crop, compression) | Needed to certify near-duplicates by construction |
| `status` | ACCEPTED / REJECTED / QUARANTINED / RETRACTED | Retraction is an event, not deletion |

## 3. Exact identity (deterministic)

**Canonicalisation rule.** The payload is decoded to its canonical form: for images, the decoded pixel array in a fixed colour space, fixed bit depth, EXIF orientation applied, container metadata stripped, and encoded in a fixed byte layout; for other modalities, the corresponding canonical form. $h=\mathrm{SHA256}(\text{canonical bytes}\,\|\,\text{modality tag})$.

* **Exact duplicate:** $h_i=h_j$. Relation $R^{\mathrm{exact}}_{ij}=\texttt{TRUE}$, status `DETERMINISTIC`, probability 1.
* **Handling:** the second observation is recorded with a pointer to the first (multiplicity incremented); *no new evidence item is created.* The evidence ledger operates on **canonical observations**, so duplicate insertion cannot change beliefs. This yields the bitwise duplicate-invariance property demonstrated in V3.1 — now at the system boundary.
* **Caveat (documented):** two re-encodings of the same photo may differ in hash; this is an *under-detection* of identity, not an error: such items are candidates for *near-duplicate by construction* (§4) or fall to the learned relation.

## 4. The seven relations — definitions and establishment

| # | Relation | Formal definition | How established | Uncertainty representation |
|---|----------|-------------------|-----------------|---------------------------|
| 1 | **Exact identity** | $h_i=h_j$ | Deterministic hash | Probability 1 (structural) |
| 2 | **Visual similarity** | $\mathrm{sim}(\mathbf g_i,\mathbf g_j)$ in embedding space | Learned embedding | Scalar diagnostic; **not** a probability of any relation |
| 3 | **Acquisition relationship** | Shared `capture_session_id` / `sensor_id` / temporal adjacency / known transformation $o_j=\mathcal T(o_i)$ | Metadata (tri-state); transform history; learned estimator when metadata unknown | `Known` with $\kappa$; else probabilistic $p_{\mathrm{acq}}$ from learned head, flagged `ESTIMATED` |
| 4 | **Shared physical source** | Same physical sensor/scene-instance/emitter generated both | From `source_id`/`sensor_id` when known; else latent variable | Posterior over a latent source partition (§ file 07) |
| 5 | **Statistical dependence** | $o_i$ and $o_j$ are not conditionally independent given the entity state $y$: $p(o_i,o_j\mid y)\ne p(o_i\mid y)p(o_j\mid y)$ | Inferred via the shared-error latent model; *never* from similarity | Posterior on dependence strength $\rho_{ij}\in[0,1]$ with credible interval |
| 6 | **Information overlap** | $I(y;o_j\mid o_i)\ll I(y;o_j)$ | Estimated operationally by conditional-information head | Estimated overlap fraction $\omega_{ij}=1-\frac{I(y;o_j\mid o_i)}{I(y;o_j)}$ with uncertainty |
| 7 | **Complementarity** | $I(y;o_i,o_j)>I(y;o_i)+I(y;o_j)$ (synergy) or $I(y;o_j\mid o_i)\gg I(y;o_j)$ | Estimated via the same head over pairs and, for groups, higher-order | Estimated synergy $\varsigma_{ij}$ with uncertainty |

Relations 1–3 are *about the observations' acquisition*; 4–5 are *about causes of error*; 6–7 are *about information content*. They are **related but not interchangeable**: exactly-identical items have full overlap and full dependence (deterministic); visually similar items may have neither; items from the same session may be dependent in errors but complementary in viewpoint.

## 5. Handling "unknown"

| Case | Treatment |
|------|-----------|
| `source_id` unknown | Dependence prior = conservative (**all items from the same unknown-source pool are assumed potentially dependent**): the source-partition prior uses $\alpha_{\mathrm{unk}}$ small (few clusters), so dependence is over-, not under-estimated. Recorded as assumption `A_SRC_CONSERVATIVE`. |
| `capture_session_id` unknown | Acquisition relation `UNKNOWN`; learned estimator proposes with explicit uncertainty; ELA uses the marginalisation over relation samples |
| Trust verdict unknown | Treated as `UNKNOWN`, *not* trusted; reliability head's soft discount applies; no hard gate |
| Camera pose unknown | Entity association falls back to appearance-only; viewpoint evidence is `UNKNOWN` |

All conservative defaults are *explicit, named assumptions* in the trace, versioned, with the specification of their effect on sufficiency (§ file 16).

## 6. Provenance confidence propagation

If a relation $R$ is derived from fields with confidences $\kappa_1..\kappa_m$, its provenance confidence is the probability that all fields are accurate, computed under the independence assumption of suppliers *unless suppliers are themselves marked dependent*:

$$
\kappa_R=\prod_{f}\kappa_f\quad(\text{lower bound under supplier dependence: } \min_f\kappa_f \text{ is not used; the product is the conservative choice})
$$

Relation probabilities are then mixed: $p(R)=\kappa_R\cdot 1[\text{metadata claims }R]+(1-\kappa_R)\,p_{\mathrm{learned}}(R)$, i.e., metadata is treated as *evidence with its own reliability*, not as truth, unless verified (VERIFIED $\Rightarrow\kappa=1$).

## 7. Validation (input gate)

Mandatory checks in order: (1) schema validity; (2) payload decodability; (3) modality conformity; (4) size and resource limits; (5) metadata consistency (e.g., timestamps monotone within session, intrinsics plausible); (6) hash computation; (7) quarantine decision. Inconsistent metadata ⇒ affected fields set to `Unknown` with `INCONSISTENT_METADATA` flag; the observation itself is accepted unless the payload is invalid.

## 8. Retraction

`retract(or_id, reason)` appends a RETRACTED event; ledger recomputation removes dependent evidence; memories derived from it are invalidated (file 15). Retraction of a *trust verdict* or *relation claim* is handled the same way. Nothing is deleted from the append-only store.

## 9. Interfaces

* **In:** `RawIngest{payload, declared_metadata, source_credentials?}`
* **Out:** `ObservationRecord`, `DuplicateNotice{or_id, canonical_or_id}`, `ValidationReport`
* Schema: file 20.

## 10. Limitations

* Hash-based identity cannot detect re-encodings; this is deliberately conservative.
* Verification of trust requires infrastructure (signatures, controlled experiments); in ordinary visual datasets, `VERIFIED_UNTRUSTED` rarely exists, so the hard gate is *dormant* outside controlled contexts.

# Image-to-Factor Pipeline

**Status:** NORMATIVE (specified) / implemented — Wave 3, contract-verified on
synthetic inputs only; G5 `NOT RUN` (see `14_VALIDATION/ACCEPTANCE_MATRIX.md`
v1.5, `14_VALIDATION/WAVE_03_G5_V2_EVALUATION.md`) · **Version:** 1.1

```
RGB Observation
 → preprocess (resize 518, normalize, no EXIF transpose unless declared)
 → ViT-B/14 multi-scale encoder
 → object queries
 → detections + masks + tokens + typed heads
 → association hypotheses (SS3)
 → proposition measurements
 → calibration map
 → likelihood factors φ_g
 → SS5 dependence grouping
 → SS7 FL-RBPF
```

## Stage contracts

| Stage | Output | Dim | Semantics | Consumer |
|---|---|---|---|---|
| Preprocess | tensor | 3×518×518 | RGB, [0,1] normalized | encoder |
| Backbone | tokens | N×768 | visual features | FPN/decoder |
| Object query | token | 64×256 | entity candidate | association/factors |
| Box | mean+logvar | 4+4 | image-plane Gaussian | UKF |
| Mask | logits | 4×H/4×W/4 | soft mask | geometry/visibility |
| Category | logits | C+1 | categorical | factor |
| Color | logits | K_c+1 | categorical | factor |
| Visibility | logits | 4 | categorical | factor |
| Scene token | vector | 256 | context only | association prior |

## Factor compilation rule

For a proposition `P` with measurement `m` and calibration version `v`:

```
φ_P(x) = p_θ(m | P(x), M, v)
```

The compiler must emit the full likelihood vector for multi-state propositions and
the log-likelihood ratio for binary ones. It must emit `neutral=true` only with a
valid certificate; otherwise it emits a factor with `reliability=unknown`.

## Prohibited shortcuts

- Do not turn objectness into `entity_present` without the visibility model.
- Do not turn softmax confidence into a likelihood without calibration.
- Do not compile a factor for a proposition absent from `visual-ontology-v1`.
- Do not apply a factor twice when the same observation is re-encoded.

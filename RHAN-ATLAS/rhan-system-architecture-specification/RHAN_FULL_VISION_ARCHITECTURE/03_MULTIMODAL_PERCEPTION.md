# 03 — Multimodal Perception Subsystem (ENC)

## 1. Design principle

Modalities are **never concatenated into one vector**. Each modality has its own encoder, its own uncertainty model, and its own validated reliability profile. They meet only at the **Evidence Token Interface (ETI)**: a typed set of tokens carrying modality identity, provenance pointers, timestamps, and uncertainty. Fusion is performed *over evidence items* (file 06), not over raw features.

## 2. Evidence Token Interface (ETI)

Each encoder emits for observation $i$:

$$
\mathrm{ETI}_i=\Big\{\;\big(\mathbf t_{ij},\;\mathbf p_{ij},\;\boldsymbol\sigma_{ij},\;\mathbf m_i\big)\Big\}_{j=1}^{N_i}\;\cup\;\{\mathbf g_i\}
$$

| Field | Shape | Meaning |
|-------|-------|---------|
| $\mathbf t_{ij}$ | $\mathbb R^{384}$ | Content token (post-adapter) |
| $\mathbf p_{ij}$ | $\mathbb R^{d_p}$, $d_p=64$ | Position descriptor: 2D patch coords + (if available) ray direction, 3D point, time offset, Fourier-encoded |
| $\boldsymbol\sigma_{ij}$ | $\mathbb R^{16}_{>0}$ | Per-token *encoder-level* uncertainty (heteroscedastic, aleatoric; see §7) |
| $\mathbf m_i$ | one-hot + learned $\mathbb R^{32}$ | Modality id and sensor-class embedding |
| $\mathbf g_i$ | $\mathbb R^{384}$ | Global summary token (never the only token used) |

Tokens carry *no* reliability or relation information. Those are determined downstream.

## 3. Encoders

```mermaid
flowchart LR
  RGB["RGB view"] --> E1["Visual encoder (ViT, frozen + adapters)"]
  VID["Video clip"] --> E1
  VID --> E1T["Temporal adapter (causal, windowed)"]
  DEP["Depth / range"] --> E2["Geometry encoder (depth-patch CNN or ViT-S)"]
  SPA["Poses / spatial"] --> E3["Pose encoder (SE3 Fourier MLP)"]
  AUD["Audio"] --> E4["Audio encoder (spectrogram ViT)"]
  TXT["Text"] --> E5["Text encoder (small bidirectional transformer)"]
  OTH["Other sensors"] --> E6["Sensor adapter (1D conv / MLP per sensor class)"]
  E1 --> ETI["ETI token set"]
  E1T --> ETI
  E2 --> ETI
  E3 --> ETI
  E4 --> ETI
  E5 --> ETI
  E6 --> ETI
```

| Encoder | Initial config | Output | Training |
|---------|----------------|--------|----------|
| **Visual (RGB)** | Self-supervised ViT-S/14 (initial) or ViT-B/14 (research), **frozen**; per-layer-set LoRA adapters (rank 16) on last 4 blocks; linear projection to 384 | 256 tokens @224, up to 1024 @448 | SSL pretrained (external); adapters trained in Stage 1 (multi-view consistency, file 17) |
| **Video** | Visual encoder per frame + causal temporal adapter (2-layer, window 8) producing *delta tokens* | Per-frame tokens plus motion tokens | Stage 6 |
| **Depth** | Depth-patch encoder, same patch grid as RGB so that tokens align spatially | 256 tokens | Self-supervised on RGB-D (masked depth); geometric consistency |
| **Spatial/pose** | SE(3)-Fourier MLP of camera extrinsics/intrinsics | Single pose token + per-patch ray directions | Deterministic features + small MLP |
| **Audio** | Spectrogram patch ViT-S, pretrained | ≤128 tokens/clip | Stage F |
| **Text** | 6-layer bidirectional encoder, pretrained small | ≤64 tokens | Stage F |
| **Other** | Per-sensor-class adapters registered in the *Sensor Registry* | ≤32 tokens | Stage F |

## 4. Temporal synchronisation

* Every OR has $\tau_i$ and $\sigma_{\tau,i}$ (clock uncertainty). If the clock is unknown, $\tau_i=\texttt{UNKNOWN}$ and ordering falls back on *sequence index* with a recorded `ORDER_ASSUMED` flag.
* Observations are grouped into **epochs** by a windowing rule: $|\tau_i-\tau_{j}|<\delta_{\mathrm{sync}}$ (default 33 ms for video, modality-specific otherwise). Each epoch has a *nominal time* and a *time spread*.
* Cross-modal temporal alignment uses **time-offset encoding** in $\mathbf p_{ij}$ rather than resampling, so no modality is interpolated into another's timeline. Interpolation, when required (e.g., depth to RGB), is done *explicitly*, recorded, and the interpolated tokens carry inflated uncertainty $\sigma\leftarrow\sigma+\gamma\,|\Delta\tau|$.

## 5. Cross-modal alignment

Alignment is established **at the entity level, not the feature level**:

1. Each modality's tokens are mapped to the shared 3D/entity frame where geometry permits (depth + pose → 3D points; RGB patches → rays).
2. Entity association (EAE) associates tokens from each modality to entity hypotheses independently, using modality-appropriate cues (appearance for RGB, 3D position for depth, direction-of-arrival for audio, referring expression for text).
3. Cross-modal agreement is then a *relation between evidence items attached to the same entity*, evaluated by ERP, never assumed.

A contrastive cross-modal alignment loss (file 18, $\mathcal L_{\mathrm{xmod}}$) shapes the token spaces to be comparable, but alignment of embeddings is **diagnostic**, not a license to treat modalities as redundant.

## 6. Missing-modality handling

| Situation | Behaviour |
|-----------|-----------|
| Modality never provided | No evidence items from that modality; `MISSING_MODALITY(m)` flag in $B_t$; sufficiency score computed on *available* modalities |
| Modality provided but failed validation | OR recorded with `status=REJECTED`; no evidence; reason logged |
| Modality provided intermittently | Evidence items exist only for epochs with data; world model carries state forward with growing uncertainty |
| Training with missing modalities | **Modality dropout** at train time (p=0.3 per non-visual modality) so ELA and BSM do not depend on any modality's presence |

**No imputation of evidence.** The system may use learned *cross-modal predictions* (e.g., depth from RGB) only as *PREDICTED-status* world-model content, never as OBSERVED evidence.

## 7. Modality-specific uncertainty

Each encoder carries two uncertainty sources:

* **Aleatoric (input-level):** heteroscedastic head predicting $\boldsymbol\sigma_{ij}$ trained with Gaussian NLL on a *token-reconstruction* auxiliary task (masked-token feature prediction). Interpreted strictly as *noise in the representation*, not as evidence reliability.
* **Epistemic (model-level):** estimated with K=4 adapter-set ensemble (shared frozen backbone; four independent LoRA sets) giving token-level variance $\mathrm{Var}_k[\mathbf t^{(k)}]$. Used by ELA as an input feature for the epistemic part of $\Sigma_i$.

Calibration of $\boldsymbol\sigma$ is checked against held-out reconstruction error (reliability diagram on masked-token prediction); calibration of *evidence* is a separate matter handled in file 09.

## 8. Cross-modal contradiction handling

A cross-modal contradiction is a *conflict between evidence items from different modalities about the same proposition* with posterior incompatibility beyond what their individual reliabilities explain (formal test in file 10). The perception layer does nothing special; contradictions arise as ordinary conflict records in BSM. Perception contributes only **modality identity and per-modality reliability priors** (from uncertainty/provenance memory), which allow conflict resolution to use *modality-conditional* trust (e.g., audio is more reliable for occluded events, RGB for appearance).

## 9. Fusion strategy (decision)

**Late evidence fusion with early geometric alignment.**

* *Early:* geometric alignment (pose, depth, rays) places tokens in a common entity/3D frame.
* *Entity-level:* each modality independently yields evidence items about each entity's propositions.
* *Late:* evidence items are aggregated by ELA under the relation graph. Cross-modal dependence (e.g., audio and video from the same camera device) is a *shared-source relation*, handled in the ordinary way.

Rejected: early concatenation (destroys provenance, prevents per-modality reliability), cross-attention fusion at the encoder (hides dependence), single multimodal transformer (not auditable).

## 10. Initial visual configuration

* Input: RGB images 224×224 (research: 448×448 crops on demand), one or more views per sequence.
* Backbone: ViT-S/14 self-supervised, frozen; LoRA adapters r=16, last 4 blocks; 384-d projection.
* Tokens per image: 256 patch + 1 global.
* Per-token uncertainty head (2-layer MLP).
* Sequence data: CO3D-based (500 sequences / 4,000 original images in development construction, with 5 clean views + exact duplicate + near duplicate + one reference-confusing view).
* Missing in the data: depth ground truth for most frames (CO3D provides pointclouds and camera poses; depth supervision is *sparse/derived*), audio/text (absent).

## 11. Eventual multimodal extension procedure ("Modality Onboarding Protocol")

To add a new modality $m^\star$:

1. Register sensor class in the Sensor Registry (units, noise model, timing, intrinsic metadata schema).
2. Provide an encoder satisfying the ETI contract (384-d tokens, $\sigma$, position descriptor, modality embedding).
3. Train encoder SSL objective for $m^\star$ (modality-specific).
4. Train evidence head adapter for $m^\star$ only (ELA and BSM weights frozen), using belief-state supervision from teacher posteriors with privileged information (file 17, Stage F).
5. Add modality-specific entries to the reliability prior memory (initialised **broad**, not optimistic).
6. Run the **onboarding acceptance suite**: (i) no regression on previously validated modalities (non-inferiority margin 1 pp), (ii) modality-dropout robustness, (iii) cross-modal contradiction test with synthetic conflicts, (iv) calibration on held-out data.
7. Only after passing does the capability manifest list the modality as `FUNCTIONALLY_VERIFIED`.

## 12. Interface summary

* **Input to ENC:** `ValidatedPayload{or_id, modality, raw, metadata_ref, compute_tier}`
* **Output of ENC:** `ETI{or_id, modality, tokens[N,384], pos[N,64], sigma[N,16], global[384], enc_version, epistemic_var[N]}`
* Full schemas: file 20.

## 13. Known limitations

* Frozen backbone limits domain adaptation; unfreezing is gated by the continual-learning protocol (file 15).
* Aleatoric $\sigma$ is representation noise; it is not evidence reliability.
* Depth/audio/text encoders are specified but not validated; no claim above C0.

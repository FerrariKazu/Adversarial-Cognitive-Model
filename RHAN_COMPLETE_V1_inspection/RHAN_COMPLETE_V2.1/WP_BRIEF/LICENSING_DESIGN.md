# RHAN licensing and distribution design (DRAFT for owner approval)

Status: design only. Nothing here changes the repository licence, publishes a package, redistributes weights or changes model behaviour. This is an engineering audit, not legal advice and not a legal certification.
Evidence date: 2026-12-17. "Read" = I read the licence text itself; "card" = the Hugging Face / GitHub card or page metadata; "memory" = from general knowledge, NOT checked in this session.

## 1. Component and licence inventory

| # | Component | Role in RHAN | Exact version / revision | Licence found | How found | Commercial use | Redistribute with RHAN? |
|---|---|---|---|---|---|---|---|
| 1 | RHAN source code | core | repo `rhan-exp` @ 38002fe | NONE chosen (repo is public) | repo has no LICENSE | n/a (all rights reserved by default) | n/a |
| 2 | DINOv2 ViT-B/14 weights (timm) | default encoder | `timm/vit_base_patch14_dinov2.lvd142m` @ 4685c99dabffe5affac90bd99dbffd25801ae58d | Apache-2.0 | card metadata (timm + `facebook/dinov2-base`) | yes (see U3) | by reference only |
| 3 | DINOv3 ViT-B/16 | optional encoder (S13) | `facebook/dinov3-vitb16-pretrain-lvd1689m` (gated) | "DINOv3 License" (custom): royalty-free; redistribution must carry the licence; publications must acknowledge; bars military/ITAR-type uses; terminates on breach | GitHub LICENSE page (copy dated 2026-12-07); the HF copy was not readable (no access yet) | not barred on the text I read | no |
| 4 | LoopMap code + weights | research geometry backend | `facebook/loopmap` (gated; revision to be pinned) | FAIR Noncommercial Research License v1: noncommercial research only, INCLUDING "outputs or results"; redistribution only under the same agreement; incorporated Acceptable Use Policy (e.g. bars operation of critical infrastructure, transportation or heavy machinery, military uses) | READ in full (HF `LICENSE`) | NO | NO |
| 5 | AnyUp | optional upsampler (S11) | `github.com/wimmerth/anyup` (commit to pin) | repo shows CC-BY-4.0 | GitHub page (stored copy) | code: yes with attribution; WEIGHT terms not stated | by reference only |
| 6 | Granite 4.2-3B | G8 controller (research) | `ibm-granite/granite-4.2-3b` pinned e459acceac81e5fe67c07d9cfc72329a332e7eb1 (Hub head is now 4e9c275e...) | Apache-2.0 | card metadata; NO LICENSE file in the repo | yes | no |
| 7 | SmolLM3-3B | G8 controller (research) | `HuggingFaceTB/SmolLM3-3B` pinned a07cc9a04f16550a088caea529712d1d335b0ac1 (head fcdab600...) | Apache-2.0 | card metadata; no LICENSE file | yes | no |
| 8 | Nanbeige4.3-3B (+GGUF, Dflash2) | candidate chat/controller model | `Nanbeige/Nanbeige4.3-3B` @ 2840e39d...; `-GGUF` @ fe50591c...; `-Dflash2` @ 0cf21492... | Apache-2.0 | card metadata; no LICENSE file; safetensors repo ships custom `modeling_nanbeige.py` (needs trust_remote_code) | yes (per card) | no |
| 9 | Qwen2.5-0.5B-Instruct | chat floor model | `Qwen/Qwen2.5-0.5B-Instruct` @ 7ae557604adf67be50417f59c2c2f167def9a775 | Apache-2.0 | card metadata; LICENSE file present | yes | no |
| 10 | SmolLM2-360M-Instruct | chat floor model (alt) | `HuggingFaceTB/SmolLM2-360M-Instruct` @ a10cc1512eabd3dde888204e902eca88bddb4951 | Apache-2.0 | card metadata; no LICENSE file | yes | no |
| 11 | three.js r149 (vendored in the replay viewer) | 3D viewer | `rhan/replay/viewer_assets/three.min.js` + THREE_LICENSE.txt | MIT | vendored licence file (memory: MIT) | yes | yes (keep notice) |
| 12 | CO3D dataset | S0-S10 training/eval so far | CO3D v2 subset | codebase CC BY-NC 4.0; DATASET terms text not located (open blocker B-004) | GitHub page (stored copy) | treat as NO | no raw images, ever |
| 13 | Real-IAD | planned industrial data | HF `Real-IAD/Real-IAD`, gated "auto" | CC BY-NC-SA 4.0, "released for research purpose only" | HF card metadata + description | NO | no |
| 14 | MVTec AD | possible benchmark | official page | CC BY-NC-SA 4.0 | official page | NO | no |
| 15 | VisA, MVTec AD 2 / 3D-AD / LOCO, ITODD | possible benchmarks | - | NOT CHECKED | - | unknown | no |
| 16 | uCO3D, MVImgNet, ImageNet | named in the upload policy only | - | NOT CHECKED (labels in `rhan/storage/base.py` are recorded, never read) | - | unknown | no |
| 17 | ADEval (Real-IAD evaluator) | metrics | `pip install ADEval` | NOT CHECKED | - | unknown | by reference only |
| 18 | llama-cpp-python | GGUF chat runtime (optional) | - | NOT CHECKED (memory: MIT) | - | unknown | by reference only |
| 19 | Python deps (numpy, scipy, torch, timm, safetensors, huggingface_hub, pillow, pyyaml, transformers, accelerate, psutil) | runtime | see `requirements/tested.txt` | NOT AUDITED here (memory: permissive; torch BSD-style) | - | unknown | by reference only |

## 2. Dataset -> artifact training provenance map

| Artifact (location in a run) | Trained / derived from | Encoder in the chain | Carries sample-level data? | Status |
|---|---|---|---|---|
| S0 feature cache (`stages/S0_features/_work/store`, `viewdata.npz` ~1.1 GB) | CO3D images -> DINOv2 B/14 | DINOv2 (Apache-2.0) | YES: per-image CLS/patch features | derived data of CO3D; never upload publicly |
| S0 OOD cache (`ood_viewdata`) | held-out CO3D categories | DINOv2 | YES | same |
| S1 head `head.pt` (~100 KB), logits | CO3D TRAIN features | DINOv2 | no (weights) | research-only pending U1 |
| S2 object head, mask head (~1 MB), object features | CO3D TRAIN | DINOv2 | features: YES | research-only pending U1 |
| S3 calibrator | CO3D CALIB | - | no | research-only pending U1 |
| S4 dependence / contradiction models | CO3D | - | no | research-only pending U1 |
| S5/S6 world-model weights | CO3D sequences | DINOv2 | no | research-only pending U1 |
| S7 planner config | CO3D dev | - | no | research-only pending U1 |
| S8 controller audit logs | G8 episodes (CO3D replay) + Granite / SmolLM3 outputs | - | episode ids, model text | derived; LLM output licence per model |
| S10 open-set detector (`detector/`) | CO3D TRAIN | DINOv2 | YES: `ref_unit` holds up to 20,000 TRAIN feature vectors | strongest derivative; research-only pending U1 |
| Replay documents / 3D layers | CO3D images (+ LoopMap output when used) | DINOv2, LoopMap | geometry from the images | LoopMap output = NONCOMMERCIAL (confirmed, #4) |
| HF dataset `FerrariKazu/rhan-colab-runs` | all of the above | - | YES (about 3 GB incl. features) | keep PRIVATE |
| (planned) Real-IAD category banks / defect head | Real-IAD normals | DINOv2 | YES (patch features of normals) | research-only; CC BY-NC-SA share-alike question U1 |

Any run directory is as restricted as the MOST restricted input inside it (existing rule in `docs/LICENSE_AND_DATA_RIGHTS.md`).

## 3. Confirmed versus unresolved

CONFIRMED (text read or stated by the rights holder):
- C1. LoopMap: noncommercial research only, applies to outputs/results too; redistribution only under the same agreement; AUP end-use bans. Confirmed from the full licence text.
- C2. Real-IAD: CC BY-NC-SA 4.0 and "research purpose only" per the official dataset card.
- C3. MVTec AD: CC BY-NC-SA 4.0 per the official page.
- C4. CO3D CODE: CC BY-NC 4.0 (the dataset's own terms are U2).
- C5. DINOv2 ViT-B/14 timm weights: Apache-2.0 per card metadata at the pinned revision (the card, not a LICENSE file).
- C6. DINOv3: custom licence; text read from the GitHub copy; not non-commercial on its face; field-of-use bans and licence-copy-on-redistribution.

UNRESOLVED (do not assert either way):
- U1. Whether weights/feature banks/thresholds trained on or derived from NC datasets (CO3D, Real-IAD, MVTec) are legally "adaptations" or derivative works subject to those licences. Unsettled law; depends on jurisdiction, the licence and the artifact (a 100 KB linear head is different from a bank of raw feature vectors).
  Operating rule until resolved: treat as research-only. This is a policy choice, not a legal finding.
- U2. The CO3D dataset's own terms text (B-004).
- U3. DINOv2 end-to-end chain: weights are declared Apache-2.0, but I have not verified the training-data (LVD-142M) provenance claims; Meta's DINOv2 repo/licence history should be re-read before a commercial claim.
- U4. LLM licences: Granite, SmolLM3, Nanbeige, SmolLM2 have NO LICENSE file at the pinned revisions - only card metadata. Qwen2.5-0.5B-Instruct has one. Re-verify against each pinned revision's README front matter, and record the hash of the README used.
- U5. AnyUp weight licence and training data.
- U6. Code ownership and provenance: the code was written with AI coding assistants (Claude Code, Codebuff/DeepSeek) and teammates; the project sits inside a university context (Sadat Academy). Before choosing Apache-2.0: (a) confirm with the professor/institution whether the university claims IP, (b) get written contributor consent (CLA or DCO sign-off) from every contributor, (c) check the terms of the AI tools used for generated-code ownership, (d) scan for copied third-party code. The owner's refinement 1 ("subject to confirming ownership and third-party code provenance") covers this.
- U7. Licences of VisA, MVTec AD 2 / 3D-AD / LOCO, ITODD, uCO3D, MVImgNet, ImageNet, ADEval, llama-cpp-python and every Python dependency: not audited.
- U8. Whether the vendored three.js r149 notice is complete (MIT, expected fine).

## 4. Principles (from the owner's refinements 1-8)
1. Core independent of restricted weights, datasets and optional backends: `import rhan` must work and be useful with nothing restricted installed.
2. Two PROFILES: `research` (everything available, warnings shown) and `commercial-compatible` (refuses components/artifacts marked restricted OR unresolved).
3. Restrictions are recorded per component and per artifact with a status in {confirmed-restricted, unresolved, cleared}; "derived from NC data" is `unresolved`, never silently `cleared`.
4. `rhan licenses` informs; it certifies nothing. Its output says so.
5. Releases: GitHub canonical; versioned GitHub Release builds first; PyPI deferred until API, packaging and this audit are mature. Weights never inside the package.
6. Do not change the repository licence, publish, redistribute weights or alter model behaviour before the owner approves this design.

## 5. Proposed package and extras structure
Import name stays `rhan`. Distribution name: `rhan` (looks free on PyPI; unconfirmed) with `rhan-ai` as the fallback. Weights live in a separate artifact line (`rhan-models`, GitHub Releases / HF), loaded through the public API with a hash check; NOT in the wheel.

| Install | Contents | Restricted components pulled in |
|---|---|---|
| `pip install rhan` | core: numpy, scipy, pyyaml, pillow, torch; pipeline, ledger, replay viewer (vendored three.js), explain layer, synthetic generators, CLI, doctor, licences | none |
| `rhan[encoders]` | timm, safetensors, huggingface_hub; default DINOv2 B/14 loader (downloads weights from the Hub at a pinned revision) | none (Apache-2.0 weights) |
| `rhan[llm]` | transformers, accelerate (HF chat/controller adapters; remote code forbidden) | none by itself; each model has its own registry entry |
| `rhan[llm-gguf]` | llama-cpp-python (GGUF chat, e.g. Nanbeige4.3-3B Q4_K_M) | none by itself |
| `rhan[anomaly]` | ADEval (Real-IAD evaluator) | licence unaudited (U7) |
| `rhan[kaggle]`, `rhan[colab]` | environment helpers, psutil, nbformat | none |
| `rhan[dev]` | pytest, pyflakes, nbformat, nbclient, ipykernel | none |
| `rhan[research]` | marker extra: nothing installable from PyPI for LoopMap (it is not on PyPI); the extra only enables the research profile and `rhan doctor` prints the exact install steps for LoopMap/DINOv3/AnyUp | LoopMap (NC), DINOv3 (custom), AnyUp (unresolved weights) |
| `rhan[all]` | everything except `research` | none |

Direct-URL dependencies (git installs) are not allowed in a PyPI upload, so research-only backends are installed by documented commands, never as dependencies.

## 6. Machine-readable licence / provenance registry (proposed schema)
File: `rhan/licensing/registry.json` (data) + `rhan/licensing/schema.json` (JSON Schema, draft 2020-12) + loader `rhan/licensing/registry.py`. One entry per component or artifact:
```json
{
  "id": "model.dinov2-b14-timm",
  "kind": "model_weights",                 // code | model_weights | dataset | artifact | tool | asset
  "name": "DINOv2 ViT-B/14 (timm)",
  "source": {"type": "hf_model", "repo": "timm/vit_base_patch14_dinov2.lvd142m", "revision": "4685c99dabffe5affac90bd99dbffd25801ae58d", "file_sha256": null},
  "code_license": {"spdx": "Apache-2.0", "evidence": "card_metadata", "evidence_ref": "hf://models/timm/vit_base_patch14_dinov2.lvd142m@4685c99...:README.md", "verified_on": "2026-12-17"},
  "weights_license": {"spdx": "Apache-2.0", "evidence": "card_metadata", "license_file_present": false},
  "trained_on": ["dataset.lvd-142m"],
  "derived_from": [],
  "restrictions": [],                      // e.g. {"id":"noncommercial","status":"confirmed","scope":"use_and_outputs","evidence":"license_text"}
  "redistribution": {"allowed": "by_reference_only", "requirements": ["keep_licence_notice"]},
  "commercial_use": "allowed",             // allowed | prohibited | unresolved | not_applicable
  "status": "cleared",                     // cleared | restricted | unresolved
  "profiles": {"research": "allow", "commercial-compatible": "allow"},
  "notes": ""
}
```
Artifact entries (heads, caches, detectors) use `kind: "artifact"`, `derived_from: ["dataset.co3d", "model.dinov2-b14-timm"]`, and inherit status = the most restrictive of their inputs (rule: restricted > unresolved > cleared). `commercial_use` for any artifact with an NC dataset in `trained_on` is `unresolved` (U1), with `restrictions: [{"id":"derivative-question","status":"unresolved"}]`.
Run-level: each run writes `licenses.json` (active components, revisions, resolved statuses) next to `RUN.json`.

## 7. `rhan licenses` (informative audit tool)
- `rhan licenses` lists every registered component with status; `--active [--config FILE | --run DIR]` lists only components a given config/run actually uses; `--json`; `--profile commercial-compatible` exits non-zero if any active component is `restricted` or `unresolved`, naming each and why;
  unresolved items are reported, never hidden. Footer on every output: "Informational audit. Not legal advice and not a certification."
- Enforcement points (separate from the command): the model/backends loaders consult the registry when the profile is `commercial-compatible` and refuse LoopMap, NC-trained artifacts and unresolved components with a typed `LicenseProfileError`. Accidental use of LoopMap in that profile is therefore impossible without editing the profile.
- The registry is data: updating a licence status needs a registry edit and a test, not a code change.

## 8. Concrete path to a commercially compatible RHAN configuration
Goal: a configuration that depends on no non-commercial research artifact. Everything needed exists or is a known step; nothing below is claimed to work yet.
1. Code: Apache-2.0 candidate after U6 is resolved (institution, contributors, AI-tool terms, code scan).
2. Encoder: DINOv2 ViT-B/14 (Apache-2.0 per card) after U3 is re-read. DINOv3 stays optional (custom licence, not NC) and is not in the default profile until its text is reviewed by someone qualified.
3. Heads, calibrators, world model, detectors: RETRAIN on data you may use commercially: (a) data collected by the application team/customer (the plan already exists: `docs/INDUSTRIAL_DATA_COLLECTION_SPEC.md`), (b) synthetic data generated by the package, (c) a public dataset whose licence is permissive AND read in full. Until that exists the commercial-compatible profile ships WITHOUT pretrained RHAN heads ("bring your own data"): the library trains on the user's data via the same pipeline.
4. Geometry: LoopMap excluded. Permissive alternatives to audit: COLMAP/pycolmap (memory: BSD-3-Clause), the package's own point-cloud/PLY/COLMAP-text backends (already in `rhan/replay/geometry.py`), or no geometry layer (the replay viewer works with the synthetic layer clearly labelled).
5. LLM: any Apache-2.0 model at a pinned revision (Qwen2.5-0.5B-Instruct has a LICENSE file); no remote code.
6. Anomaly/defect work: Real-IAD stays in the research profile; a commercial defect model needs the customer's own normal images (the defect decision uses normal-only training, so no defect labels are required).
7. Registry + `rhan licenses --profile commercial-compatible` pass with zero `restricted` and zero `unresolved` active components, recorded in `licenses.json` of the run.
8. A qualified reviewer (university technology-transfer office or lawyer) reads this audit before any commercial claim.

## 9. What I did not verify
Python-dependency licences; ADEval; llama-cpp-python; VisA and the other datasets; DINOv3's HF copy of the licence; the LICENSE of the CO3D dataset; three.js notice completeness; anything about trade-control or export law; any legal question on derivative works (U1).

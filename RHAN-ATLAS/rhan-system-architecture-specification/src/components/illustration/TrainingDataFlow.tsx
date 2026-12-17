// Training Data Flow illustration
// Authoritative source: 17_COMPLETE_TRAINING_ARCHITECTURE.md §2 (curriculum and dependency graph), 18_MATHEMATICAL_OBJECTIVE_SPECIFICATION.md (loss definitions)
// License: illustrative only - not normative

import { useEffect, useRef, useState } from "react";

export interface TrainingDataFlowProps {
  sourceRef?: string;
  caption?: string;
}

export function TrainingDataFlow({ sourceRef, caption }: TrainingDataFlowProps) {
  const [rendered, setRendered] = useState(false);
  useEffect(() => { setRendered(true); }, []);
  if (!rendered) { return null; }
  return (
    <section className="mb-24" style={{ position: 'relative' }}>
      <svg width="100%" height="1000" viewBox="0 0 1200 1000" style={{ display: 'block', margin: '0 auto' }} role="img" aria-label="Training data flow illustration">
        <defs>
          <pattern id="nativePattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="3" fill="rgb(34 197 94)" />
          </pattern>
          <pattern id="derivedPattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <rect x="0" y="0" width="10" height="10" fill="rgb(16 185 129)" />
          </pattern>
          <pattern id="unavailablePattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="3" fill="rgb(156 156 156)" />
          </pattern>
          <pattern id="maskPattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="3" fill="rgb(34 197 94)" />
          </pattern>
          <pattern id="syntheticPattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="3" fill="rgb(251 191 36)" />
          </pattern>
          <pattern id="nativePattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="3" fill="rgb(139 92 246)" />
          </pattern>
        </defs>
        <g transform="translate(60, 60)">
          <g transform="translate(0, 0)">
            <rect width="50" height="50" fill="url(#datasetPattern)" />
            <text x="25" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
              Dataset & sources
            </text>
            <text x="25" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
              CO3D training split; sequence-disjoint from DEV/VAL/CAL/TEST;
              synthetic generators (relation/belief, visual variants); tagged with
              supervision type per §4 (native / derived / unavailable / synthetic)
            </text>
          </g>
        </g>
        <g transform="translate(300, 60)">
          <rect width="50" height="50" fill="url(#manifestPattern)" />
          <text x="25" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Dataset manifests
          </text>
          <text x="25" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            DEV (model selection), VAL (model selection), CAL (calibration),
            LOCKED_TEST (touched once per preregistered claim); hashed split
            manifests by sequence and object identifier; no test leakage
          </text>
        </g>
        <g transform="translate(600, 60)">
          <rect width="50" height="50" fill="url(#annotationPattern)" />
          <text x="25" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Annotation records
          </text>
          <text x="25" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            Native annotations (exact reference inference); derived annotations
            (mask → bounding box); unavailable supervision (not shown); synthetic-only
            supervision (tagged `SYNTHETIC`); constructed analogues (CO3D `INJECTED`:
            duplicate insertion, near-dup insertion, swapped-instance views)
          </text>
        </g>
        <g transform="translate(900, 60)">
          <rect width="50" height="50" fill="url(#maskPattern)" />
          <text x="25" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Masks & bounding boxes
          </text>
          <text x="25" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            CO3D instance masks; derived bounding boxes from mask vertices;
            synthetic near-duplicates by construction (crop/resize/JPEG/colour);
            injected constructs (duplicate insertion, near-dup insertion, swapped-instance views labelled `INJECTED`)
          </text>
        </g>
        <g transform="translate(150, 180)">
          <rect width="50" height="50" fill="url(#syntheticPattern)" />
          <text x="25" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Synthetic-only supervision
          </text>
          <text x="25" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            Relation/belief synthetic generators; visual variants (controlled corruptions:
            blur, exposure, JPEG, occlusion crop); misleading-source generators;
            constructed CO3D analogues (labelled `CONSTRUCTED` / `INJECTED`); every
            training example tagged with its supervision type per §4
          </text>
        </g>
        <g transform="translate(450, 180)">
          <rect width="50" height="50" fill="url(#nativePattern)" />
          <text x="25" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Native annotations
          </text>
          <text x="25" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            Exact reference inference from synthetic generators; teacher-relative targets
            (privileged teacher posterior differences on real data); verified verdicts
            where present; NOT portrayed as though they already exist
          </text>
        </g>
        <g transform="translate(750, 180)">
          <text x="0" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Training / validation / test separation
          </text>
          <text x="0" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            Fixed splits by sequence and object identifier before any stage runs;
            development, calibration, and locked test splits are fixed; exposed test
            sets are not reused for new confirmatory claims; no test leakage
          </text>
        </g>
        <g transform="translate(150, 360)">
          <text x="0" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Provenance and annotation integrity
          </text>
          <text x="0" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            Every training example tagged with supervision type per §4;
            dependency sets track annotation source; retract(annotation_id) triggers
            cascade: recompute affected beliefs + relation statistics; cascade record
            appended to audit trace; synthetic generators reproducible from seed
          </text>
        </g>
        <g transform="translate(450, 360)">
          <text x="0" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Stage 0 foundations (no learning)
          </text>
          <text x="0" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            OBM, canonicalisation, gate logic, ledger, relation store, deterministic
            relations, ELA baseline (DeepSets); split manifests hashed (DEV/VAL/CAL/LOCKED_TEST);
            structural test-suite; frozen gate, set-invariance, tri-state provenance
          </text>
        </g>
        <g transform="translate(750, 360)">
          <text x="0" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="11" fill="white">
            Stage 1 — Visual representation
          </text>
          <text x="0" y="55" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgba-white">
            Backbone: frozen ViT; Adapters: LoRA r=16 on last 4 blocks, projection to 384;
            Objectives: multi-view consistency (InfoNCE), masked-token feature prediction,
            quality head on controlled corruptions; Data: CO3D training split; Output:
            ckpt_visual_v1; Gate: linear-probe accuracy not below frozen backbone by &gt; 1 pp
          </text>
        </g>
        <g transform="translate(150, 540)">
          <rect width="520" height="80" rx="6" ry="6" fill="rgba(0,0,0,0.7)" />
          <text x="30" y="40" font-family="ui-sans-serif" font-size="9" fill="white">
            Supervision type tagging (V3 §4)
          </text>
          <text x="30" y="55" font-family="ui-sans-serif" font-size="8" fill="rgba-white">
            · Native: exact reference inference, teacher-relative targets
            · Derived: mask → bounding box, forensic features
            · Unavailable: not shown, not implied to exist
            · Synthetic: tagged `SYNTHETIC`; every example tagged; synthetic only
            does not imply real-supervision equivalence
          </text>
        </g>
        <g transform="translate(450, 540)">
          <rect width="520" height="80" rx="6" ry="6" fill="rgba(0,0,0,0.7)" />
          <text x="30" y="40" font-family="ui-sans-serif" font-size="9" fill="white">
            Stage dependency graph
          </text>
          <text x="30" y="55" font-family="ui-sans-serif" font-size="8" fill="rgba-white">
            S0 → S1 → S2 → S3 → S4 → S5 → S6 → S7 → S10 → S11 → S12;
            S3 → S5; S2 → S6; S4 → S8; S10 → S9; S8 → S10; S9 → S11
          </text>
        </g>
        <g transform="translate(750, 540)">
          <rect width="520" height="80" rx="6" ry="6" fill="rgba(0,0,0,0.7)" />
          <text x="30" y="40" font-family="ui-sans-serif" font-size="9" fill="white">
            Loss functions (from mathematical objective specification)
          </text>
          <text x="30" y="55" font-family="ui-sans-serif" font-size="8" fill="rgba-white">
            · L_ev: evidence semantics (KL to reference/teacher posterior or NLL)
            · L_belief: belief-state supervision (KL to reference posterior)
            · L_traj: belief trajectory (order-invariance penalty on static entities)
            · L_assoc: association and identity (NLL + InfoNCE hard-neg + BCE new)
            · L_rel: relations (pair head log-odds)
            · L_red: near-duplicate/redundancy consistency (on ρ only)
            · L_complement: complementarity (log χ)
            · L_conf: contradiction preservation (explanation heads)
            · L_cal: calibration (post-hoc, conformal)
            · L_mv, L_mask: visual representation (self-supervised + supervised)
          </text>
        </g>
        {sourceRef && (
          <button onClick={() => window.open(`/doc/${sourceRef}`, '_blank')} className="mt-3 text-xs text-cyan-300 underline decoration-dotted hover:text-cyan-200 block mx-auto">
            Open source: {sourceRef}
          </button>
        )}
        {caption && (<p className="mt-3 text-xs text-slate-400 text-center">{caption}</p>)}
      </svg>
    </section>
  );
}
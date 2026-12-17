// Supervision and Data Architecture illustration
// Sources: 10_TRAINING/DATA_AND_SUPERVISION.md and OBJECTIVES_AND_LOSSES.md.
// Illustrative only — not normative.

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure } from "../ProcessFigure";

const DEFAULT_SOURCE = "10_TRAINING/DATA_AND_SUPERVISION.md, 10_TRAINING/OBJECTIVES_AND_LOSSES.md, 10_TRAINING/CALIBRATION.md";

export interface SupervisionAndDataArchitectureProps {
  sourceRef?: string;
  caption?: string;
}

export function SupervisionAndDataArchitecture({ sourceRef = DEFAULT_SOURCE, caption = "Manifest provenance, split isolation, and explicit supervision validity determine what may be fitted, calibrated, and evaluated." }: SupervisionAndDataArchitectureProps) {
  return (
    <IllustrationFigure title="Supervision and data architecture" sourceRef={sourceRef} caption={caption}>
      <ProcessFigure steps={[
        {
          id: "manifest",
          title: "Dataset manifest",
          body: "Record dataset version, source, licence, sequence splits, annotation provenance, exclusions, content hashes, and schema version. Filename-derived frame ids are untrusted.",
          status: "PROVENANCE FIRST",
          tone: "input",
        },
        {
          id: "duplicates",
          title: "Hash before splitting",
          body: "Keep exact duplicates in one split. Report near duplicates and handle them with grouped splitting so related content cannot cross the train/test boundary.",
          status: "LEAKAGE CONTROL",
          tone: "execution",
        },
        {
          id: "splits",
          title: "Sequence-disjoint train / validation / test",
          body: "Use time-disjoint splits when temporal generalization is claimed. Stage 1C test data is exposed and excluded from confirmatory use; Stage 1D confirmatory data is not accessed.",
          status: "FIXED POPULATIONS",
          tone: "model",
        },
      ]} />
      <h4 className="mb-3 mt-6 text-sm font-semibold text-slate-100">Supervision targets and validity</h4>
      <FigureCardGrid columns={3} items={[
        { id: "category", title: "Category and box/mask", body: "CO3D sequence category and available box/mask annotations are valid where present. Camera identity and dense multi-object tracks are not supplied and are not invented.", status: "AVAILABLE", tone: "input" },
        { id: "visibility", title: "Visibility", body: "Valid only through controlled occlusion construction. This is synthetic supervision and stays labelled as such.", status: "SYNTHETIC ONLY", tone: "execution" },
        { id: "reliability", title: "Reliability", body: "Outcome-derived correctness: train for fitting, validation for calibration, test for final evaluation only. A reference model's error is not a label.", status: "OUTCOMES", tone: "model" },
        { id: "dependence", title: "Dependence", body: "Requires verified joint-outcome labels or controlled joint perturbations. A provenance certificate is an inclusion criterion, not dependence ground truth.", status: "DESIGN REQUIRED", tone: "execution" },
        { id: "reference", title: "Reference posterior", body: "Exact enumeration is valid on small synthetic problems. Synthetic targets never become real-data confirmatory evidence.", status: "EXACT CASES", tone: "verified" },
        { id: "causal", title: "Causal effect", body: "Requires an intervention experiment and an identified design. Predictive outcomes alone are insufficient.", status: "INTERVENTION", tone: "context" },
      ]} />
      <FigureNote>
        No target is manufactured from a reference model's error. Missing labels stay missing.
      </FigureNote>
      <FigureNote tone="failure">
        The manifest decides what may be fitted; the fit → calibrate and freeze → evaluate once
        protocol decides when each split may be opened. Those two are separate contracts, and no
        test outcome returns to fitting or tuning.
      </FigureNote>
    </IllustrationFigure>
  );
}

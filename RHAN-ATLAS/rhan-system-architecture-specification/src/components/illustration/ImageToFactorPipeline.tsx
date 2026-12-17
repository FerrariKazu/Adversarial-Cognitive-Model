// Image-to-Factor Pipeline illustration
// Authoritative source: 03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md,
// 03_PERCEPTION/VISUAL_ONTOLOGY_V1.md, 04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface ImageToFactorPipelineProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Illustration of the documented image-to-factor pipeline.
 *
 * The ten stages and their order come from the pipeline block in
 * IMAGE_TO_FACTOR_PIPELINE.md. The figure also shows the stage contracts
 * (output, dimension, consumer) and the factor compilation rule.
 *
 * The distinction the figure has to preserve:
 *   - Measurements (box, mask, category, color, visibility) are not factors.
 *   - A factor is a calibrated likelihood for a proposition, not a weight.
 *   - Encoder confidence is not a posterior and is not a likelihood.
 *
 * This illustration is not normative. Stage contracts and factor compilation
 * rules are documented in the authoritative specification.
 */
export function ImageToFactorPipeline({ sourceRef, caption }: ImageToFactorPipelineProps) {
  const stages: ProcessStep[] = [
    {
      id: "observation",
      title: "RGB Observation",
      body: "Preprocess: resize to 518, normalize to [0,1], no EXIF transpose unless declared.",
      status: "3×518×518 tensor",
      tone: "input",
    },
    {
      id: "encoder",
      title: "ViT-B/14 multi-scale encoder",
      body: "Produces visual feature tokens for the FPN/decoder.",
      status: "N×768 tokens",
      tone: "model",
    },
    {
      id: "queries",
      title: "Object queries",
      body: "Each query is one entity candidate.",
      status: "64×256 token",
      tone: "model",
    },
    {
      id: "heads",
      title: "Detections, masks, tokens and typed heads",
      body: "Box (mean + logvar), mask logits, category logits, color logits, visibility logits, scene token.",
      status: "typed heads",
      tone: "model",
    },
    {
      id: "association",
      title: "Association hypotheses (SS3)",
      body: "Discrete association. SS3 proposes; it does not write the posterior.",
      status: "SS3",
      tone: "execution",
    },
    {
      id: "measurements",
      title: "Proposition measurements",
      body: "Box, mask, category, color, visibility for the proposition.",
      status: "measurements",
      tone: "execution",
    },
    {
      id: "calibration",
      title: "Calibration map",
      body: "Calibration version v and quality for the measurement.",
      status: "version v, quality",
      tone: "execution",
    },
    {
      id: "factors",
      title: "Likelihood factors `φ_g`",
      body: "One calibrated factor per proposition. SS7 applies each factor once.",
      tone: "verified",
      aside: (
        <div className="mt-2 overflow-x-auto">
          <MathText latex={String.raw`\phi_P(x) = p_\theta(m \mid P(x), M, v)`} display />
        </div>
      ),
    },
    {
      id: "dependence",
      title: "SS5 dependence grouping",
      body: "Group members are combined through the dependence model, not by summing factors.",
      status: "relation types",
      tone: "execution",
    },
    {
      id: "flrbpf",
      title: "SS7 FL-RBPF",
      body: "Per-entity UKF integration of the grouped factors.",
      status: "SS7",
      tone: "verified",
    },
  ];

  const contracts: ProcessStep[] = [
    { id: "box", title: "Box", body: "mean + logvar · 4+4 · image-plane Gaussian · consumer: UKF" },
    { id: "mask", title: "Mask", body: "logits · 4×H/4×W/4 · soft mask · consumer: geometry, visibility" },
    { id: "category", title: "Category", body: "logits · C+1 · categorical · consumer: factor" },
    { id: "color", title: "Color", body: "logits · K_c+1 · categorical · consumer: factor" },
    { id: "visibility", title: "Visibility", body: "logits · 4 · categorical · consumer: factor" },
    { id: "scene", title: "Scene token", body: "vector · 256 · context only · consumer: association prior" },
  ];

  return (
    <IllustrationFigure title="Image-to-factor pipeline" sourceRef={sourceRef} caption={caption}>
      <ProcessFigure steps={stages} />
      <h4 className="mb-2 mt-6 text-sm font-semibold uppercase tracking-wide text-slate-400">Stage contracts</h4>
      <FigureCardGrid items={contracts} columns={3} />
      <FigureNote tone="failure">
        Prohibited shortcuts: do not turn objectness into <code>entity_present</code> without the
        visibility model; do not turn softmax confidence into a likelihood without calibration; do
        not compile a factor for a proposition absent from <code>visual-ontology-v1</code>; do not
        apply a factor twice when the same observation is re-encoded.
      </FigureNote>
    </IllustrationFigure>
  );
}

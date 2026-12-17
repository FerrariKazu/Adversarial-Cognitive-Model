// Continual Learning and Model Evolution illustration
// Sources: 09_MEMORY/CONTINUAL_LEARNING.md, 10_TRAINING/CHECKPOINT_AND_MODEL_REGISTRY.md,
// 10_TRAINING/TRAINING_ARCHITECTURE.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";

export interface ContinualLearningModelEvolutionProps {
  sourceRef?: string;
  caption?: string;
}

export function ContinualLearningModelEvolution({ sourceRef, caption }: ContinualLearningModelEvolutionProps) {
  const allowed: ProcessStep[] = [
    {
      id: "a1",
      title: "Calibration maps",
      body: "",
      status: "",
      tone: "model",
    },
    {
      id: "a2",
      title: "Reliability models",
      body: "",
      status: "",
      tone: "model",
    },
    {
      id: "a3",
      title: "Factor heads",
      body: "",
      status: "",
      tone: "model",
    },
    {
      id: "a4",
      title: "World-model parameters",
      body: "",
      status: "",
      tone: "model",
    },
    {
      id: "a5",
      title: "Decision thresholds",
      body: "",
      status: "",
      tone: "model",
    },
    {
      id: "a6",
      title: "Active policies",
      body: "Each update is versioned and scoped.",
      status: "",
      tone: "model",
    },
  ];

  const prohibited: ProcessStep[] = [
    {
      id: "p1",
      title: "Updating the FL-RBPF mathematics from a single episode",
      body: "",
      status: "",
      tone: "failure",
    },
    {
      id: "p2",
      title: "Re-entering old observations as new independent witnesses",
      body: "",
      status: "",
      tone: "failure",
    },
    {
      id: "p3",
      title: "Training on the confirmatory test set",
      body: "",
      status: "",
      tone: "failure",
    },
    {
      id: "p4",
      title: "Silently replacing a calibrated artifact",
      body: "",
      status: "",
      tone: "failure",
    },
  ];

  const registry: ProcessStep[] = [
    {
      id: "r1",
      title: "Content-addressed",
      body: "There is no mutable “latest” pointer for a dependency; a stage references an exact artifact id.",
      status: "",
      tone: "verified",
    },
    {
      id: "r2",
      title: "Retired artifacts stay readable",
      body: "Retired artifacts remain readable for replay.",
      status: "",
      tone: "context",
    },
    {
      id: "r3",
      title: "Validation needs evidence",
      body: "A checkpoint without a data manifest and metrics cannot be VALIDATED.",
      status: "",
      tone: "failure",
    },
    {
      id: "r4",
      title: "Rollback is explicit",
      body: "Rollback selects a previous artifact id explicitly.",
      status: "",
      tone: "execution",
    },
    {
      id: "r5",
      title: "No automatic download",
      body: "No checkpoint is downloaded or modified by this blueprint.",
      status: "",
      tone: "context",
    },
  ];

  const artifact: ProcessStep[] = [
    { id: "f1", title: "artifact_id, stage, version, created_at" },
    { id: "f2", title: "files: path, sha256, bytes" },
    { id: "f3", title: "training_data_manifest, split" },
    { id: "f4", title: "hyperparameters, seed" },
    { id: "f5", title: "metrics: name, value, n, split" },
    { id: "f6", title: "calibration_version" },
    { id: "f7", title: "compatible_schema_versions" },
    { id: "f8", title: "parent_artifact_id" },
    { id: "f9", title: "status: PROVISIONAL | VALIDATED | RETIRED" },
  ];

  const drift: ProcessStep[] = [
    { id: "d1", title: "Input distribution" },
    { id: "d2", title: "Calibration error" },
    { id: "d3", title: "Conflict rate" },
    { id: "d4", title: "Abstention rate" },
  ];

  const process: ProcessStep[] = [
    {
      id: "s1",
      title: "Collect outcomes with valid provenance",
      body: "",
      status: "",
      tone: "input",
    },
    {
      id: "s2",
      title: "Freeze a regression suite",
      body: "Including negative cases.",
      status: "",
      tone: "execution",
    },
    {
      id: "s3",
      title: "Train on a train split; select on validation",
      body: "",
      status: "",
      tone: "execution",
    },
    {
      id: "s4",
      title: "Evaluate on held-out",
      body: "Check calibration and forgetting.",
      status: "",
      tone: "model",
    },
    {
      id: "s5",
      title: "Register the artifact",
      body: "Keep the previous version for rollback.",
      status: "",
      tone: "verified",
    },
    {
      id: "s6",
      title: "Audit the change",
      body: "",
      status: "",
      tone: "context",
    },
  ];

  return (
    <IllustrationFigure title="Continual learning and model evolution" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">Allowed updates</h4>
      <FigureCardGrid items={allowed} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Prohibited</h4>
      <FigureCardGrid items={prohibited} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The update process
      </h4>
      <ProcessFigure steps={process} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Model artifact contract
      </h4>
      <FigureCardGrid items={artifact} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Registry rules
      </h4>
      <FigureCardGrid items={registry} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Drift monitoring
      </h4>
      <FigureCardGrid items={drift} columns={2} />

      <FigureNote tone="failure">
        A drift alarm triggers revalidation, not automatic retraining. The probabilistic inference
        engine is not trained as a recurrent updater: the filter's mathematics is fixed, and only
        its model parameters — process and measurement noise, transition parameters — may be fit by
        likelihood.
      </FigureNote>
      <FigureNote tone="failure">
        Memory updates and model-parameter updates are different operations with different
        registries and different safeguards. Storing a new episode changes no weights; promoting a
        new checkpoint does not rewrite historical memories.
      </FigureNote>
    </IllustrationFigure>
  );
}

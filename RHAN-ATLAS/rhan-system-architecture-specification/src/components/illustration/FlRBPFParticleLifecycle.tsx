// FL-RBPF Particle Lifecycle — one inference epoch
// Authoritative source: 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";

export interface FlRBPFParticleLifecycleProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * One-epoch particle lifecycle illustration.
 *
 * The eight steps and their order come from FL_RBPF_SPECIFICATION.md §1, where
 * the order is normative: no component may reorder them without a new ADR.
 *
 * This illustration is not normative. Particle weights, assignment
 * enumeration, and MH rejuvenation are documented in the authoritative
 * specification. Readers should refer to the source documents for formal
 * definitions and verified behavior.
 */
export function FlRBPFParticleLifecycle({ sourceRef, caption }: FlRBPFParticleLifecycleProps) {
  const sweeps = sourceRef?.includes("FIXED_LAG") ? "two MH sweeps" : "MH sweeps";

  const steps: ProcessStep[] = [
    {
      id: "canonicalize",
      title: "Canonicalize O_t",
      body: "Collapse exact retransmissions to one witness, compile provenance and dependence records, and reject schema-incompatible records before inference.",
      status: "step 1",
      tone: "input",
    },
    {
      id: "propagate",
      title: "Propagate each parent particle",
      body: "For each of the 512 parent particles, propagate existence, motion, birth/death, and categorical state using the transition prior.",
      status: "step 2a",
      tone: "execution",
    },
    {
      id: "enumerate",
      title: "Enumerate at most 64 assignments",
      body: "Murty for additive assignment, branch-and-bound otherwise. Sample exactly one assignment uniformly from the enumerated set.",
      status: "step 2b–c",
      tone: "execution",
    },
    {
      id: "weight",
      title: "Compute the weight increment",
      body: "One target/proposal log-weight increment per sampled assignment.",
      status: "step 2d",
      tone: "model",
    },
    {
      id: "update",
      title: "Update the UKFs and categorical posteriors",
      body: "Update each associated or birth UKF with its geometry measurement, update categorical posteriors, and apply each dependent evidence group once. Emit exactly one candidate child — 512 candidates in total.",
      status: "step 2e–h",
      tone: "verified",
    },
    {
      id: "normalize",
      title: "Normalize log weights once",
      body: "A single log-sum-exp normalization over the complete epoch batch.",
      status: "step 3",
      tone: "model",
    },
    {
      id: "ess",
      title: "Compute ESS and resample if needed",
      body: "If ESS < 0.5 × N_retained (= 256), systematic resample once. Otherwise, do not resample.",
      status: "step 4",
      tone: "failure",
    },
    {
      id: "mh",
      title: "Rejuvenate the lag",
      body: `If the lag is full and step 4 resampled, run ${sweeps} over the lag. Otherwise skip rejuvenation and record the reason.`,
      status: "step 5",
      tone: "failure",
    },
    {
      id: "checkpoint",
      title: "Advance the lag and checkpoint the boundary",
      body: "If the lag is full: set tau = t - L + 1, write the forward filtering boundary checkpoint at tau, drop epochs older than tau, and advance the window to [tau, t].",
      status: "step 6",
      tone: "verified",
    },
    {
      id: "smooth",
      title: "Compute smoothed marginals",
      body: "Reweight the retained lag using only factors with epoch > tau. Factors at or before tau are already in the checkpoint and are not re-applied.",
      status: "step 7",
      tone: "model",
    },
    {
      id: "publish",
      title: "Write the belief snapshot",
      body: "Increment the belief version, append audit entries, and record the inference status.",
      status: "step 8",
      tone: "verified",
    },
  ];

  const distinctions: ProcessStep[] = [
    {
      id: "resample",
      title: "Resampling is a weight equalization",
      body: "One uniform draw, weights become uniform, ancestry ids are preserved, the particle count stays at 512.",
      status: "step 4",
      tone: "context",
    },
    {
      id: "mh",
      title: "MH is a state-space move",
      body: "A move in the lag state space. It never creates a new assignment, observation, or factor.",
      status: "step 5",
      tone: "context",
    },
    {
      id: "separate",
      title: "The two are distinct",
      body: "A resample does not imply MH unless the lag is full, and MH never creates new evidence.",
      status: "steps 4 and 5",
      tone: "failure",
    },
  ];

  return (
    <IllustrationFigure title="FL-RBPF one-epoch lifecycle" sourceRef={sourceRef} caption={caption}>
      <ProcessFigure steps={steps} />
      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Steps 4 and 5 are different operations
      </h4>
      <FigureCardGrid items={distinctions} columns={3} />
      <FigureNote tone="failure">
        The step order is normative. No component may reorder these steps without a new ADR. The
        lifecycle is enforced by the <code>14_VALIDATION/harness/verify_runtime_lifecycle.py</code>{" "}
        harness.
      </FigureNote>
    </IllustrationFigure>
  );
}

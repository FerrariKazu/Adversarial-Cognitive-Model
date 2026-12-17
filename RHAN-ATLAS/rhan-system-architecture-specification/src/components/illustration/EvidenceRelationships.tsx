// Evidence Relationships illustration
// Authoritative source: 04_OBSERVATION_AND_EVIDENCE/COMPLEMENTARITY.md,
// 04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md, 04_OBSERVATION_AND_EVIDENCE/CONFLICT_MODEL.md,
// 04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md, 04_OBSERVATION_AND_EVIDENCE/RELIABILITY_AND_QUALITY.md,
// 04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface EvidenceRelationshipsProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Illustration of the evidence relationship vocabulary.
 *
 * The figure separates three things that are often conflated:
 *   - the factor itself (a proposition-scoped likelihood),
 *   - the dependence relation between factors (how they may be combined),
 *   - the conflict between factors (a property of the factor set).
 *
 * It also records the separation between provenance facts and statistical
 * dependence, and the rule that unknown dependence is not independence.
 */
export function EvidenceRelationships({ sourceRef, caption }: EvidenceRelationshipsProps) {
  const factorKinds: ProcessStep[] = [
    {
      id: "binary",
      title: "Binary proposition factor",
      body: "A log-likelihood ratio over the two proposition states.",
      status: "φ_g",
      tone: "model",
      aside: (
        <div className="mt-2 overflow-x-auto">
          <MathText latex={String.raw`\ell_g = \log p(E_g \mid H{=}1, M_g) - \log p(E_g \mid H{=}0, M_g)`} />
        </div>
      ),
    },
    {
      id: "multistate",
      title: "Multi-state proposition factor",
      body: "The full state vector is retained; it is never collapsed to a scalar unless the downstream update explicitly marginalizes.",
      status: "φ_g",
      tone: "model",
      aside: (
        <div className="mt-2 overflow-x-auto">
          <MathText latex={String.raw`[p(E_g \mid s_1), \ldots, p(E_g \mid s_K)]`} />
        </div>
      ),
    },
    {
      id: "reliability",
      title: "Reliability-modulated factor",
      body: "Reliability is a separate variable from the factor and is not the softmax confidence. Uncalibrated reliability is recorded as unknown rather than assumed.",
      status: "r_g",
      tone: "model",
    },
    {
      id: "neutral",
      title: "Neutral factor (certificate required)",
      body: "neutral=true requires a valid certificate and makes the factor contribute exactly zero. Without a certificate the factor is applied with its stated likelihood.",
      status: "certificate",
      tone: "execution",
    },
  ];

  const relations: ProcessStep[] = [
    {
      id: "exact",
      title: "Exact duplicate",
      body: "Same observation, collapsed to one witness before factor compilation.",
      status: "exact_duplicate",
      tone: "verified",
    },
    {
      id: "acquisition",
      title: "Acquisition relationship",
      body: "acquisition_id, session and sensor record shared capture conditions. This is a provenance fact, not by itself statistical dependence.",
      status: "same_acquisition",
      tone: "context",
    },
    {
      id: "source",
      title: "Shared physical source",
      body: "A verified common cause recorded as DependenceRecord.source_group.",
      status: "same_source",
      tone: "context",
    },
    {
      id: "latent",
      title: "Shared latent",
      body: "A joint likelihood is used only with a valid certificate. The group is one factor, not a product of marginals.",
      status: "shared_latent",
      tone: "execution",
    },
    {
      id: "near",
      title: "Near duplicate",
      body: "A probabilistic relation only. It may change a reliability estimate or add a sensitivity candidate. It never establishes exact identity and never collapses a record.",
      status: "near_duplicate",
      tone: "context",
    },
    {
      id: "unknown",
      title: "Unknown dependence",
      body: "A sensitivity model set is required. The independent model is one candidate in the set, never the default answer.",
      status: "unknown",
      tone: "failure",
    },
  ];

  return (
    <IllustrationFigure title="Evidence relationships and dependence" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">The factor itself</h4>
      <FigureCardGrid items={factorKinds} columns={2} />

      <h4 className="mb-2 mt-6 text-sm font-semibold uppercase tracking-wide text-slate-400">Dependence relations</h4>
      <FigureCardGrid items={relations} columns={3} />

      <h4 className="mb-2 mt-6 text-sm font-semibold uppercase tracking-wide text-slate-400">What each relation is not</h4>
      <FigureNote tone="failure">
        Evidence dependence is not a scene relationship. Two observations may share a physical cause
        without sharing scene geometry, and scene-proximate observations may be statistically
        independent. Dependence class and relation type are stored separately.
      </FigureNote>
      <FigureNote tone="failure">
        Unknown dependence is not independence. It triggers the sensitivity model set: the
        authoritative object is the set or range over the candidates, and a decision that changes
        across candidates is marked <code>SENSITIVE</code> and cannot be reported as a single
        authoritative posterior.
      </FigureNote>
      <FigureNote tone="failure">
        Complementarity requires a verified shared latent. Two observations provide more joint
        information than the sum of their marginal informations only when they share a nuisance
        variable and differ on the signal. The capability is <code>UNSUPPORTED</code>: the system
        may represent a shared latent and compute a joint factor, but it may not claim
        complementarity recognition without a benchmark with a known shared nuisance, a joint-latent
        model that beats a marginal model, and an ablation isolating the joint term.
      </FigureNote>
      <FigureNote tone="failure">
        Contradictory evidence is not a dependence relation and not a scene contradiction. It is a
        property of the factor set relative to a proposition. Opposing evidence is retained, never
        averaged away; resolution requires new evidence or an explicit context variable, not weight
        tuning.
      </FigureNote>
    </IllustrationFigure>
  );
}

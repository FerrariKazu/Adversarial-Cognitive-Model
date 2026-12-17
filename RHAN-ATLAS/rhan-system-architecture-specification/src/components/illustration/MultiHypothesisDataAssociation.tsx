// Multi-Hypothesis Data Association — illustrated scene
// Authoritative source: 05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md, 05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md
// License: illustrative only — not normative

import { useEffect, useRef, useState } from "react";

export interface MultiHypothesisDataAssociationProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Illustration of multi-hypothesis data association.
 *
 * Shows a scene with multiple entities and multiple observations, demonstrating
 * why multiple assignment hypotheses are possible. Explains:
 *   - One-to-one matching constraints
 * - Alternative assignments
 * - Additive assignment (Murty k-best enumeration)
 * - Non-additive assignment (branch-and-bound search)
 * - Assignment hypothesis vs. particle hypothesis
 *
 * This illustration is not normative. Assignment algorithms and constraints
 * are documented in the authoritative specification. Readers should refer
 * to the source documents for formal definitions and verified behavior.
 */
export function MultiHypothesisDataAssociation({ sourceRef, caption }: MultiHypothesisDataAssociationProps) {
  const [rendered, setRendered] = useState(false);

  useEffect(() => {
    setRendered(true);
  }, []);

  return (
    <section className="mb-16" style={{ position: 'relative' }}>
      <svg
        width="100%"
        height="550"
        viewBox="0 0 1200 550"
        style={{ display: 'block', margin: '0 auto' }}
        role="img"
        aria-label="Multi-hypothesis data association illustration"
      >
        <defs>
          <marker id="arrowhead" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" fill="currentColor">
            <polygon points="0 0, 8 4, 0 8" fill="currentColor" />
          </marker>
          {/* Entity color: sky blue */}
          <pattern id="entityPattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="5" fill="rgb(59 130 246)" />
          </pattern>
          {/* Observation color: orange */}
          <pattern id="obsPattern" width="20" height="20" patternUnits="userSpaceOnUse">
            <circle cx="10" cy="10" r="5" fill="rgb(236 72 153)" />
          </pattern>
        </defs>

        {/* === Scene: 3 entities, 4 observations === */}
        {/* Entity 1 */}
        <g transform="translate(150, 100)">
          <circle cx="40" cy="40" r="30" fill="url(#entityPattern)" />
          <text x="40" y="45" text-anchor="middle" font-family="ui-sans-serif" font-size="10" fill="rgb(59 130 246)">
            Entity 1
          </text>
        </g>

        {/* Entity 2 */}
        <g transform="translate(450, 120)">
          <circle cx="40" cy="40" r="30" fill="url(#entityPattern)" />
          <text x="40" y="45" text-anchor="middle" font-family="ui-sans-serif" font-size="10" fill="rgb(59 130 246)">
            Entity 2
          </text>
        </g>

        {/* Entity 3 */}
        <g transform="translate(750, 100)">
          <circle cx="40" cy="40" r="30" fill="url(#entityPattern)" />
          <text x="40" y="45" text-anchor="middle" font-family="ui-sans-serif" font-size="10" fill="rgb(59 130 246)">
            Entity 3
          </text>
        </g>

        {/* Observations (4) */}
        {/* Obs 1 */}
        <g transform="translate(250, 300)">
          <circle cx="30" cy="30" r="18" fill="url(#obsPattern)" />
          <text x="30" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="8" fill="rgb(236 72 153)">
            Obs 1
          </text>
        </g>

        {/* Obs 2 */}
        <g transform="translate(550, 320)">
          <circle cx="30" cy="30" r="18" fill="url(#obsPattern)" />
          <text x="30" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="8" fill="rgb(236 72 153)">
            Obs 2
          </text>
        </g>

        {/* Obs 3 */}
        <g transform="translate(850, 300)">
          <circle cx="30" cy="30" r="18" fill="url(#obsPattern)" />
          <text x="30" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="8" fill="rgb(236 72 153)">
            Obs 3
          </text>
        </g>

        {/* Obs 4 */}
        <g transform="translate(350, 440)">
          <circle cx="30" cy="30" r="18" fill="url(#obsPattern)" />
          <text x="30" y="40" text-anchor="middle" font-family="ui-sans-serif" font-size="8" fill="rgb(236 72 153)">
            Obs 4
          </text>
        </g>

        {/* Assignment Hypothesis A: E1→O1, E2→O2, E3→O3, O4→clutter */}
        <g transform="translate(150, 300)">
          <line x1="40" y1="40" x2="250" y2="300" stroke="rgb(59 130 246)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <line x1="110" y1="90" x2="550" y2="320" stroke="rgb(59 130 246)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <line x1="180" y1="140" x2="850" y2="300" stroke="rgb(59 130 246)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <line x1="300" y1="250" x2="350" y2="440" stroke="rgb(59 130 246)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <text x="300" y="280" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgb(59 130 246)">
            Hyp A
          </text>
        </g>

        {/* Assignment Hypothesis B: E1→O2, E2→O3, E3→O4, O1→clutter */}
        <g transform="translate(500, 330)">
          <line x1="40" y1="40" x2="550" y2="320" stroke="rgb(167 135 245)" stroke-width="2" stroke-dasharray="2 4" marker-end="url(#arrowhead)" />
          <line x1="110" y1="90" x2="850" y2="300" stroke="rgb(167 135 245)" stroke-width="2" stroke-dasharray="2 4" marker-end="url(#arrowhead)" />
          <line x1="180" y1="140" x2="350" y2="440" stroke="rgb(167 135 245)" stroke-width="2" stroke-dasharray="2 4" marker-end="url(#arrowhead)" />
          <text x="650" y="350" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgb(167 135 245)">
            Hyp B
          </text>
        </g>

        {/* Assignment Hypothesis C: E1→O1, E2→O4, E3→O3, O2→clutter */}
        <g transform="translate(850, 350)">
          <line x1="40" y1="40" x2="250" y2="300" stroke="rgb(236 72 153)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <line x1="180" y1="140" x2="350" y2="440" stroke="rgb(236 72 153)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <line x1="750" y1="100" x2="350" y2="440" stroke="rgb(236 72 153)" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowhead)" />
          <text x="650" y="380" text-anchor="middle" font-family="ui-sans-serif" font-size="9" fill="rgb(236 72 153)">
            Hyp C
          </text>
        </g>

        {/* Murty k-best explanation box */}
        <g transform="translate(150, 500)">
          <rect width="400" height="40" fill="rgba(59 130 246, 0.1)" />
          <text x="20" y="28" font-family="ui-sans-serif" font-size="9" fill="rgb(59 130 246)">
            Murty k-best: enumerates top-k assignment hypotheses by weight, preserves
            additive partition structure; does not merge hypotheses with different
            identity/association history.
          </text>
        </g>

        {/* B&B explanation box */}
        <g transform="translate(650, 500)">
          <rect width="400" height="40" fill="rgba(167 135 245, 0.1)" />
          <text x="20" y="28" font-family="ui-sans-serif" font-size="9" fill="rgb(167 135 245)">
            Branch-and-bound: recursively partitions search space, prunes branches
            where residual bound &lt; threshold; non-additive; may miss some
            hypotheses if threshold too aggressive.
          </text>
        </g>

        {/* Key distinction box */}
        <g transform="translate(1050, 500)">
          <rect width="140" height="40" fill="rgba(16 185 129, 0.1)" />
          <text x="5" y="28" font-family="ui-sans-serif" font-size="9" fill="rgb(16 185 129)">
            Assignment hypothesis ≠ particle hypothesis. A particle carries a
            weighted set of assignment hypotheses; the overall particle state
            integrates over all hypotheses.
          </text>
        </g>
      </svg>

      {sourceRef && (
        <button
          onClick={() => window.open(`/doc/${sourceRef}`, '_blank')}
          className="mt-3 text-xs text-cyan-300 underline decoration-dotted hover:text-cyan-200 block mx-auto"
        >
          Open source: {sourceRef}
        </button>
      )}

      {caption && (
        <p className="mt-3 text-xs text-slate-400 text-center">
          {caption}
        </p>
      )}
    </section>
  );
}

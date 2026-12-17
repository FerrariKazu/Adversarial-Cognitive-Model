/**
 * Analytic ESS plot — SVG, deterministic, no data.
 *
 * For normalized weights w̃_k the identity
 *     ESS = 1 / Σ_k w̃_k²  =  N / (1 + CV²)
 * is exact, where CV² = Var(w)/E[w]² is the squared coefficient of variation
 * of the normalized weights (proof: Σ w̃_k² = 1/N + Σ(w̃_k − 1/N)² and
 * CV² = N·Σ w̃_k² − 1). The curve below is that identity, not experimental
 * data. The resampling trigger ESS < 0.5·N corresponds to CV² > 1; depletion
 * ESS → 1 corresponds to CV² → N − 1.
 */
import { NaturalSvgFrame } from "./visual/NaturalSvg";

export function EssAnalyticPlot({ diagramId }: { diagramId: string }) {
  const W = 720;
  const H = 380;
  const pad = { l: 62, r: 24, t: 28, b: 52 };
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const cvMax = 4;
  const x = (cv: number) => pad.l + (cv / cvMax) * iw;
  const y = (r: number) => pad.t + (1 - r) * ih; // r = ESS/N in [0,1]

  const pts: string[] = [];
  for (let i = 0; i <= 200; i++) {
    const cv = (i / 200) * cvMax;
    pts.push(`${x(cv).toFixed(2)},${y(1 / (1 + cv * cv)).toFixed(2)}`);
  }

  return (
    <figure className="rounded-xl border border-slate-800 bg-slate-900/30 p-4">
      <NaturalSvgFrame naturalWidth={W}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          width={W}
          height={H}
          className="block h-auto w-full"
          role="img"
          aria-label="Analytic ESS curve"
          data-diagram={diagramId}
        >
          {/* grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((r) => (
            <g key={r}>
              <line x1={pad.l} y1={y(r)} x2={W - pad.r} y2={y(r)} stroke="#1e293b" strokeWidth="1" />
              <text x={pad.l - 8} y={y(r) + 4} textAnchor="end" fontSize="12" fill="#64748b">
                {r.toFixed(2)}
              </text>
            </g>
          ))}
          {[0, 1, 2, 3, 4].map((cv) => (
            <g key={cv}>
              <line x1={x(cv)} y1={pad.t} x2={x(cv)} y2={pad.t + ih} stroke="#1e293b" strokeWidth="1" />
              <text x={x(cv)} y={pad.t + ih + 18} textAnchor="middle" fontSize="12" fill="#64748b">
                {cv}
              </text>
            </g>
          ))}
          {/* axis labels */}
          <text x={pad.l + iw / 2} y={H - 10} textAnchor="middle" fontSize="13" fill="#94a3b8">
            CV² of normalized weights (CV² = N·Σ w̃² − 1)
          </text>
          <text
            x={16}
            y={pad.t + ih / 2}
            textAnchor="middle"
            fontSize="13"
            fill="#94a3b8"
            transform={`rotate(-90 16 ${pad.t + ih / 2})`}
          >
            ESS / N
          </text>
          {/* resample threshold ESS/N = 0.5  ⇔  CV² = 1 */}
          {/* The annotations cross the threshold lines, so each one carries a
              background-coloured stroke that knocks the line out from behind
              the glyphs. `paint-order` draws that stroke first. */}
          <line x1={x(1)} y1={pad.t} x2={x(1)} y2={pad.t + ih} stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="5 4" />
          <line x1={pad.l} y1={y(0.5)} x2={W - pad.r} y2={y(0.5)} stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="5 4" />
          <text
            x={x(1) + 8}
            y={pad.t + 14}
            fontSize="12"
            fill="#fbbf24"
            paintOrder="stroke"
            stroke="#0f172a"
            strokeWidth="4"
            strokeLinejoin="round"
          >
            resample trigger: ESS &lt; 0.5·N ⇔ CV² &gt; 1
          </text>
          {/* depletion marker ESS/N → 1/N (shown for N = 512: ~0.002, on axis) */}
          <text
            x={pad.l + 6}
            y={pad.t + ih - 8}
            fontSize="12"
            fill="#f87171"
            paintOrder="stroke"
            stroke="#0f172a"
            strokeWidth="4"
            strokeLinejoin="round"
          >
            depletion: ESS → 1 (CV² → N − 1; off-scale right for N = 512)
          </text>
          {/* curve */}
          <polyline points={pts.join(" ")} fill="none" stroke="#22d3ee" strokeWidth="2.5" />
          {/* labelled points */}
          <circle cx={x(0)} cy={y(1)} r="4" fill="#22d3ee" />
          <text
            x={x(0) + 8}
            y={y(1) - 8}
            fontSize="12"
            fill="#67e8f9"
            paintOrder="stroke"
            stroke="#0f172a"
            strokeWidth="4"
            strokeLinejoin="round"
          >
            uniform weights: CV² = 0, ESS = N (512)
          </text>
          <circle cx={x(1)} cy={y(0.5)} r="4" fill="#f59e0b" />
          <text
            x={x(1) + 8}
            y={y(0.5) + 18}
            fontSize="12"
            fill="#fbbf24"
            paintOrder="stroke"
            stroke="#0f172a"
            strokeWidth="4"
            strokeLinejoin="round"
          >
            ESS = 256
          </text>
        </svg>
      </NaturalSvgFrame>
      <figcaption className="mt-3 text-xs leading-6 text-slate-400">
        Analytic identity, not experimental data: ESS/N = 1/(1+CV²) for normalized weights, with the RHAN-ATLAS operating
        points marked. Depletion (ESS ≤ 1+1e-9) and the impossible interval ESS &lt; 1 are defined in{" "}
        <code className="font-mono">IMPORTANCE_WEIGHTING.md §6</code>; the 0.5·N trigger in{" "}
        <code className="font-mono">RESAMPLING_AND_REJUVENATION.md §1</code>.
      </figcaption>
    </figure>
  );
}

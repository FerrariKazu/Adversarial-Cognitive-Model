/**
 * Fixed-lag window timeline — SVG, deterministic, drawn from the normative
 * parameters in FIXED_LAG_SMOOTHING.md and FL_RBPF_SPECIFICATION.md §2:
 * L = 30 epochs capped at 2.0 s capture time; τ = t − L + 1; the boundary
 * checkpoint at τ is the forward-filtering posterior; smoothing at τ uses
 * only factors with epoch > τ. Epoch indices are schematic (equal spacing);
 * the 2.0 s cap is capture-time, not epoch count.
 *
 * The canvas is drawn at a natural size and framed by `NaturalSvgFrame`, so
 * the labels never scale below 12 px. Every caption sits on its own line
 * inside the bar it describes.
 */
import { NaturalSvgFrame } from "./visual/NaturalSvg";

export function LagWindowDiagram({ diagramId }: { diagramId: string }) {
  const W = 860;
  const H = 272;
  const pad = { l: 30, r: 30 };
  const iw = W - pad.l - pad.r;
  const epochs = 40; // schematic epoch count
  const L = 30;
  const barY = 88;
  const barH = 44;
  const axisY = 158;
  const factorY = 196;
  const factorH = 20;
  const ex = (i: number) => pad.l + (i / (epochs - 1)) * iw;
  const tauIdx = epochs - L; // τ = t − L + 1 (0-based: epochs − L)

  return (
    <figure className="rounded-xl border border-slate-800 bg-slate-900/30 p-4">
      <NaturalSvgFrame naturalWidth={W}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          width={W}
          height={H}
          className="block h-auto w-full"
          role="img"
          aria-label="Fixed-lag window"
          data-diagram={diagramId}
        >
          {/* epoch axis */}
          <line x1={pad.l - 8} y1={axisY} x2={W - 22} y2={axisY} stroke="#334155" strokeWidth="1.5" />
          <text x={W - 12} y={axisY + 20} textAnchor="end" fontSize="12" fill="#94a3b8">
            epoch t →
          </text>
          {/* history before the window */}
          <rect x={ex(0)} y={barY} width={ex(tauIdx) - ex(0)} height={barH} fill="#1e293b" stroke="#334155" rx="4" />
          <text x={(ex(0) + ex(tauIdx)) / 2} y={barY + barH / 2 + 4} textAnchor="middle" fontSize="12" fill="#94a3b8">
            checkpointed · not in live lag
          </text>
          {/* live lag window */}
          <rect x={ex(tauIdx)} y={barY} width={ex(epochs - 1) - ex(tauIdx)} height={barH} fill="#164e63" stroke="#06b6d4" strokeWidth="1.5" rx="4" />
          <text x={(ex(tauIdx) + ex(epochs - 1)) / 2} y={barY + barH / 2 + 4} textAnchor="middle" fontSize="12" fill="#a5f3fc">
            live lag: d(τ..t), L = {L} epochs (≤ 2.0 s capture)
          </text>
          {/* τ boundary */}
          <line x1={ex(tauIdx)} y1={barY - 18} x2={ex(tauIdx)} y2={axisY} stroke="#f59e0b" strokeWidth="2" />
          <text x={ex(tauIdx)} y={barY - 26} textAnchor="middle" fontSize="12" fill="#fbbf24">
            τ = t − L + 1 = {tauIdx + 1}
          </text>
          <text x={ex(tauIdx) + 8} y={axisY + 20} fontSize="12" fill="#fbbf24">
            forward-filtering boundary checkpoint written here (never the smoothed marginal)
          </text>
          {/* t marker */}
          <circle cx={ex(epochs - 1)} cy={axisY} r="4" fill="#e2e8f0" />
          <text x={ex(epochs - 1)} y={axisY - 12} textAnchor="middle" fontSize="12" fill="#e2e8f0">
            t
          </text>
          {/* factor windows */}
          <rect x={ex(0)} y={factorY} width={ex(tauIdx) - ex(0)} height={factorH} fill="#0f172a" stroke="#334155" rx="3" />
          <text x={(ex(0) + ex(tauIdx)) / 2} y={factorY + factorH + 20} textAnchor="middle" fontSize="12" fill="#94a3b8">
            factors ≤ τ: already in w_τ
          </text>
          <text x={(ex(0) + ex(tauIdx)) / 2} y={factorY + factorH + 38} textAnchor="middle" fontSize="12" fill="#64748b">
            not re-applied
          </text>
          <rect x={ex(tauIdx)} y={factorY} width={ex(epochs - 1) - ex(tauIdx)} height={factorH} fill="#052e16" stroke="#10b981" rx="3" />
          <text x={(ex(tauIdx) + ex(epochs - 1)) / 2} y={factorY + factorH + 20} textAnchor="middle" fontSize="12" fill="#6ee7b7">
            factors (τ, t]: the only inputs
          </text>
          <text x={(ex(tauIdx) + ex(epochs - 1)) / 2} y={factorY + factorH + 38} textAnchor="middle" fontSize="12" fill="#059669">
            to the smoothing reweight at τ
          </text>
        </svg>
      </NaturalSvgFrame>
      <figcaption className="mt-3 text-xs leading-6 text-slate-400">
        Window semantics per <code className="font-mono">FIXED_LAG_SMOOTHING.md</code> and{" "}
        <code className="font-mono">FL_RBPF_SPECIFICATION.md §2</code>: the smoothed marginal at τ reweights stored
        trajectories with factors from (τ, t] only; MH rejuvenation runs on the retained lag only when the window is full
        AND the epoch resampled; C1-C verified checkpoint/MH (PASS in supported domain) and smoothing (PARTIAL,
        independent-smoother-supported domain).
      </figcaption>
    </figure>
  );
}

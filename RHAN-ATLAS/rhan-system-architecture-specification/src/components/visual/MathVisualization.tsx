import { useEffect, useRef, useState } from "react";
import "katex/dist/katex.min.css";

export interface MathVisualizationProps {
  title: string;
  visualizationId: string;
  latex: string;
  displayMode?: boolean;
  caption?: string;
  sourceRef?: string;
  annotations?: { label: string; latex: string }[];
  copyable?: boolean;
}

export function MathVisualization({
  title,
  visualizationId,
  latex,
  displayMode = true,
  caption,
  sourceRef,
  annotations = [],
  copyable = true,
}: MathVisualizationProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [rendered, setRendered] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let mounted = true;
    async function render() {
      try {
        const katex = await import("katex");
        if (mounted && containerRef.current) {
          katex.default.render(latex, containerRef.current, {
            displayMode,
            throwOnError: false,
            strict: false,
            output: "html",
            trust: true,
          });
          setRendered(true);
        }
      } catch (err) {
        if (mounted) {
          setError(err instanceof Error ? err.message : "Failed to render math");
        }
      }
    }
    render();
    return () => { mounted = false; };
  }, [visualizationId, latex, displayMode]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(latex);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback for non-secure contexts
      const textarea = document.createElement("textarea");
      textarea.value = latex;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      document.body.removeChild(textarea);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/30 bg-rose-500/5 p-6">
        <h4 className="text-rose-300 font-semibold mb-2">{title}</h4>
        <pre className="text-sm text-rose-200 bg-slate-900/50 p-4 rounded overflow-x-auto">
          {error}
        </pre>
        <p className="mt-2 text-xs text-slate-500">LaTeX source:</p>
        <pre className="text-xs text-slate-400 bg-slate-900/50 p-4 rounded overflow-x-auto max-h-64">
          {latex}
        </pre>
        {caption && <p className="mt-2 text-xs text-slate-500">{caption}</p>}
        {sourceRef && <p className="mt-1 text-xs font-mono text-slate-600">Source: {sourceRef}</p>}
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/30 overflow-hidden">
      <div className="border-b border-slate-800 px-4 py-3 flex items-center justify-between">
        <h3 className="text-lg font-semibold text-white">{title}</h3>
        {copyable && (
          <button
            onClick={handleCopy}
            className={`rounded px-2 py-1 text-xs font-mono transition-colors ${
              copied
                ? "bg-emerald-500/20 text-emerald-300"
                : "bg-slate-800 text-slate-400 hover:bg-slate-700"
            }`}
            aria-label="Copy LaTeX"
          >
            {copied ? "Copied!" : "Copy LaTeX"}
          </button>
        )}
      </div>
      <div className="p-4 overflow-x-auto">
        {!rendered && (
          <div className="flex items-center justify-center text-slate-500 py-8">
            Rendering math…
          </div>
        )}
        {/* KaTeX writes into this div imperatively; it is always childless in
            JSX so React never reconciles (or removeChild) its contents. */}
        <div ref={containerRef} />
      </div>
      {annotations.length > 0 && (
        <div className="px-4 pb-4 border-b border-slate-800">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
            Annotations
          </h4>
          <div className="grid gap-2 sm:grid-cols-2">
            {annotations.map((ann, i) => (
              <div key={i} className="text-sm">
                <span className="text-slate-500">{ann.label}:</span>
                <MathVisualization
                  title=""
                  visualizationId={`${visualizationId}-ann-${i}`}
                  latex={ann.latex}
                  displayMode={false}
                  copyable={false}
                />
              </div>
            ))}
          </div>
        </div>
      )}
      {(caption || sourceRef) && (
        <div className="px-4 py-3 border-t border-slate-800 text-xs text-slate-500">
          {caption && <p>{caption}</p>}
          {sourceRef && (
            <p className="mt-1 font-mono text-slate-600">
              Source: {sourceRef}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

// Pre-built mathematical visualizations for common RHAN formulas
export const RHAN_MATH = {
  importanceWeight: {
    title: "Importance Weight",
    latex: `w_t^{(i)} \\propto \\frac{p(z_t | x_t^{(i)}) p(x_t^{(i)} | x_{t-1}^{(i)})}{q(x_t^{(i)} | x_{t-1}^{(i)}, z_t)}`,
    annotations: [
      { label: "Likelihood", latex: `p(z_t | x_t^{(i)})` },
      { label: "Transition prior", latex: `p(x_t^{(i)} | x_{t-1}^{(i)})` },
      { label: "Proposal", latex: `q(x_t^{(i)} | x_{t-1}^{(i)}, z_t)` },
    ],
  },
  effectiveSampleSize: {
    title: "Effective Sample Size (ESS)",
    latex: `\\text{ESS} = \\frac{1}{\\sum_{i=1}^N (\\tilde{w}_t^{(i)})^2}`,
    annotations: [
      { label: "Normalized weight", latex: `\\tilde{w}_t^{(i)} = w_t^{(i)} / \\sum_j w_t^{(j)}` },
    ],
  },
  ukfSigmaPoints: {
    title: "SR-UKF Sigma Points",
    latex: `\\mathcal{X}_0 = \\hat{x}, \\quad \\mathcal{X}_i = \\hat{x} + (\\sqrt{(L+\\lambda)P})_i, \\quad \\mathcal{X}_{i+L} = \\hat{x} - (\\sqrt{(L+\\lambda)P})_i`,
    annotations: [
      { label: "Mean", latex: `\\hat{x}` },
      { label: "Covariance sqrt", latex: `\\sqrt{(L+\\lambda)P}` },
      { label: "Scaling", latex: `\\lambda = \\alpha^2(L+\\kappa) - L` },
    ],
  },
  fixedLagSmoothing: {
    title: "Fixed-Lag Smoothing",
    latex: `p(x_{t-L} | z_{1:t}) = \\int p(x_{t-L} | x_{t-L+1}) p(x_{t-L+1} | z_{1:t}) \\, dx_{t-L+1}`,
    annotations: [
      { label: "Lag", latex: `L` },
      { label: "Backward recursion", latex: `p(x_{k} | z_{1:t})` },
    ],
  },
  murtyCost: {
    title: "Murty k-Best Assignment Cost",
    latex: `C(\\pi) = \\sum_{i=1}^n c_{i, \\pi(i)} + \\sum_{(i,j) \\in \\text{conflicts}} \\gamma_{ij}`,
    annotations: [
      { label: "Assignment cost", latex: `c_{i, \\pi(i)}` },
      { label: "Conflict penalty", latex: `\\gamma_{ij}` },
    ],
  },
  bbResidualBound: {
    title: "Branch-and-Bound Residual Bound",
    latex: `r(\\pi) = \\min_{x \\in \\mathcal{X}} \\| z - H x \\|_{\\Sigma}^2 \\quad \\text{s.t.} \\quad x \\text{ consistent with } \\pi`,
    annotations: [
      { label: "Residual", latex: `r(\\pi)` },
      { label: "Mahalanobis distance", latex: `\\| \\cdot \\|_{\\Sigma}^2` },
    ],
  },
  beliefUpdate: {
    title: "Belief State Update",
    latex: `b_t(x) = \\eta \\, p(z_t | x) \\int p(x | x') b_{t-1}(x') \\, dx'`,
    annotations: [
      { label: "Normalization", latex: `\\eta` },
      { label: "Measurement model", latex: `p(z_t | x)` },
      { label: "Transition model", latex: `p(x | x')` },
    ],
  },
  uncertaintyPropagation: {
    title: "Uncertainty Propagation (Covariance)",
    latex: `P_{t|t-1} = F_t P_{t-1|t-1} F_t^\\top + Q_t, \\quad P_{t|t} = (I - K_t H_t) P_{t|t-1}`,
    annotations: [
      { label: "Prediction", latex: `P_{t|t-1}` },
      { label: "Update", latex: `P_{t|t}` },
      { label: "Kalman gain", latex: `K_t` },
    ],
  },
  voiComputation: {
    title: "Value of Information",
    latex: `\\text{VOI}(a) = \\mathbb{E}_{z \\sim p(z|a)} [ U(b^{a,z}) ] - U(b) - \\text{cost}(a)`,
    annotations: [
      { label: "Expected utility", latex: `\\mathbb{E}[U(b^{a,z})]` },
      { label: "Current utility", latex: `U(b)` },
      { label: "Action cost", latex: `\\text{cost}(a)` },
    ],
  },
};
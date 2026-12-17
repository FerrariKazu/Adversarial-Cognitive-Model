import { EvidenceBadge } from "../components/EvidenceStatus";
import type { EvidenceLevel } from "../lib/docs";

interface Demonstration {
  id: string;
  title: string;
  objective: string;
  researchQuestion: string;
  ambitions: string[];
  status: EvidenceLevel;
  config: {
    modelVersion?: string;
    checkpoint?: string;
    dataset?: string;
    split?: string;
    hashes?: Record<string, string>;
    seeds?: number[];
    test?: string;
    result?: string;
  };
  runId?: string;
  inputs?: string[];
  outputs?: string[];
  metrics?: Record<string, number | string>;
  visualizations?: { type: string; path: string; caption: string }[];
  limitations: string[];
  claimsSupported: string[];
  claimsNotSupported: string[];
  reproductionInstructions?: string;
}

const DEMONSTRATIONS: Demonstration[] = [
  // Empty state demonstrations - these will be populated as waves complete
  {
    id: "wave5-vertical-slice",
    title: "Wave 5: First Vertical Slice (RGB → Detection → Association → FL-RBPF → Decision)",
    objective: "End-to-end integration of perception, evidence compilation, FL-RBPF inference, and decision/abstention on real data",
    researchQuestion: "Does the complete RHAN pipeline maintain calibrated beliefs and valid abstention on held-out sequences?",
    ambitions: ["SS1-Sensors", "SS3-Entity Association", "SS7-Belief Engine", "SS11-Decision System"],
    status: "NR",
    config: {
      dataset: "ImageNet-100 (held-out)",
      split: "test",
    },
    limitations: [
      "Wave 5 not yet implemented",
      "Requires G5 gate (real-data perception thresholds) to pass first",
      "No checkpoint available for full pipeline",
    ],
    claimsSupported: [],
    claimsNotSupported: ["Full pipeline calibration", "Real-data abstention validity", "End-to-end evidence sufficiency"],
    reproductionInstructions: "Run gate2_measure.py with --out after Wave 4 completes",
  },
  {
    id: "gate2-calibration",
    title: "Gate 2: E2 Posterior Calibration + E5 Learn-Then-Test Stopping",
    objective: "Verify ECE_15 ≤ 0.03 (PASS) or ≤ 0.05 (INCONCLUSIVE) on 800-scene test pool; selective committed error ≤ 0.10 with α=0.10, δ=0.10",
    researchQuestion: "Does the FL-RBPF posterior calibrate on real data, and does LTT stopping achieve ≥25% look savings?",
    ambitions: ["SS7-Belief Engine", "SS9-Active Perception"],
    status: "NR",
    config: {
      checkpoint: "checkpoints/foundation_ff_112_seed17_final_d00fb750.pth",
      dataset: "ImageNet-100 class-split",
      seeds: [17, 42, 99],
    },
    limitations: [
      "Gate 2 runs not yet executed",
      "Requires Wave 3 G5 (perception thresholds) and Wave 4 (evidence/belief integration)",
    ],
    claimsSupported: [],
    claimsNotSupported: ["E2 calibration on real data", "E5 stopping efficiency ≥25%"],
    reproductionInstructions: "Run scripts/rhan_im/gate2_measure.py for seeds 17,42,99 then gate2_aggregate.py",
  },
  {
    id: "duplicate-invariance",
    title: "Structural Guarantee: Exact Duplicate Invariance",
    objective: "Demonstrate bitwise posterior invariance under exact retransmission (TV = 0.00000)",
    researchQuestion: "Does the canonicalization + ledger guarantee hold under adversarial duplicate injection?",
    ambitions: ["SS2-Observation Manager", "SS5-Evidence Relationships"],
    status: "C3",
    config: {
      test: "V3.1 workbench duplicate injection suite",
      result: "TV 0.00000 bitwise (baseline 0.033)",
    },
    limitations: [
      "Validated on synthetic textures only (V3.1)",
      "Real-image duplicate invariance not evaluated",
      "Hash-scheme versioning unresolved (U-10)",
    ],
    claimsSupported: ["Deterministic exact-duplicate collapse", "Posterior bitwise invariance"],
    claimsNotSupported: ["Real-image duplicate invariance", "Near-duplicate handling"],
    reproductionInstructions: "Run V3.1 workbench duplicate tests in research/rhan_v3_1_structural_evidence/",
  },
  {
    id: "verified-untrusted-neutrality",
    title: "Structural Guarantee: Verified-Untrusted Neutrality",
    objective: "Demonstrate certified untrusted factor produces zero posterior shift (TV = 0.00000)",
    researchQuestion: "Does the gate-with-certificate mechanism correctly neutralize unverified evidence?",
    ambitions: ["SS4-Evidence Factor Compiler", "SS6-Reliability Engine"],
    status: "C3",
    config: {
      test: "V3.1 workbench verified-untrusted suite",
      result: "TV 0.00000 (baseline 0.474)",
    },
    limitations: [
      "Validated on synthetic textures only (V3.1)",
      "Certificate precondition validity on real data untested",
    ],
    claimsSupported: ["Conditional neutrality under valid certificate"],
    claimsNotSupported: ["Real-data certificate validity", "General untrusted-evidence handling"],
    reproductionInstructions: "Run V3.1 workbench untrusted tests in research/rhan_v3_1_structural_evidence/",
  },
  {
    id: "assignment-oracle-agreement",
    title: "Discrete Assignment: Murty + B&B Agreement with Exact Oracle",
    objective: "Verify assignment enumeration matches exact oracle on exhaustive and bounded cases",
    researchQuestion: "Do the Murty k-best and branch-and-bound algorithms produce correct assignment sets with valid residual bounds?",
    ambitions: ["SS3-Entity Association", "FL-RBPF Assignment"],
    status: "C3",
    config: {
      test: "Wave 2 test suite (171/171 tests)",
      result: "Exhaustive enumeration (60 cases) + bounded (48 cases)",
    },
    limitations: [
      "Synthetic assignment problems only",
      "Real perception assignment complexity not evaluated",
    ],
    claimsSupported: ["Murty k-best correctness", "B&B residual bound validity", "Partition disjointness"],
    claimsNotSupported: ["Real-data assignment scalability", "Joint multi-camera assignment"],
    reproductionInstructions: "Run Wave 2 test suite: pytest tests/rhan_im/test_gate2.py -k assignment",
  },
];

function formatHash(hash?: string) {
  if (!hash) return "—";
  return hash.length > 16 ? `${hash.slice(0, 16)}…` : hash;
}

export default function Demonstrations() {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-24 pt-10 sm:px-8">
      <header className="mb-10">
        <h1 className="text-3xl font-semibold text-white sm:text-4xl">Demonstrations</h1>
        <p className="mt-3 max-w-3xl leading-7 text-slate-400">
          This section presents actual RHAN execution records — not illustrative architecture diagrams. Each demonstration
          documents a specific research question, the system configuration, provenance, results, and explicit limitations.
          Claims are separated into <span className="text-emerald-300">supported</span> and <span className="text-rose-300">not supported</span>.
        </p>
        <div className="mt-4 rounded-lg border border-amber-500/30 bg-amber-500/5 p-4 text-sm text-amber-200">
          <strong className="text-amber-300">Current status:</strong> No full-pipeline demonstrations exist yet. Wave 5 (first vertical slice)
          requires Gate 5 (real-data perception thresholds) which has not been run. The entries below document structural guarantees
          validated in prior research (V3.1) and discrete assignment correctness (Wave 2), plus planned demonstrations for future gates.
        </div>
      </header>

      <div className="space-y-8">
        {DEMONSTRATIONS.map((demo) => (
          <section key={demo.id} className="rounded-2xl border border-slate-800 bg-slate-900/30 overflow-hidden">
            {/* Header */}
            <div className="border-b border-slate-800 p-5 sm:p-6">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-baseline gap-3 mb-2">
                    <span className="font-mono text-xs text-slate-500">{demo.id}</span>
                    <h2 className="text-xl font-semibold text-white">{demo.title}</h2>
                    <EvidenceBadge level={demo.status} size="md" />
                  </div>
                  <p className="text-slate-400 max-w-4xl">{demo.objective}</p>
                </div>
              </div>
            </div>

            <div className="p-5 sm:p-6 space-y-6">
              {/* Research Question */}
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">Research Question</h3>
                <p className="text-slate-300">{demo.researchQuestion}</p>
              </div>

              {/* Ambitions */}
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">Relevant Ambitions</h3>
                <div className="flex flex-wrap gap-2">
                  {demo.ambitions.map((a) => (
                    <span key={a} className="rounded-full border border-slate-700 bg-slate-900/50 px-3 py-1 text-xs text-slate-300">
                      {a}
                    </span>
                  ))}
                </div>
              </div>

              {/* Configuration */}
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">System Configuration</h3>
                  <dl className="space-y-2 text-sm">
                    {demo.config.modelVersion && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Model</dt>
                        <dd className="font-mono text-slate-300">{demo.config.modelVersion}</dd>
                      </div>
                    )}
                    {demo.config.checkpoint && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Checkpoint</dt>
                        <dd className="font-mono text-slate-300 truncate">{demo.config.checkpoint}</dd>
                      </div>
                    )}
                    {demo.config.dataset && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Dataset</dt>
                        <dd className="text-slate-300">{demo.config.dataset}</dd>
                      </div>
                    )}
                    {demo.config.split && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Split</dt>
                        <dd className="text-slate-300">{demo.config.split}</dd>
                      </div>
                    )}
                    {demo.config.seeds && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Seeds</dt>
                        <dd className="font-mono text-slate-300">{demo.config.seeds.join(", ")}</dd>
                      </div>
                    )}
                    {demo.config.test && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Test</dt>
                        <dd className="text-slate-300">{demo.config.test}</dd>
                      </div>
                    )}
                    {demo.config.result && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Result</dt>
                        <dd className="font-mono text-emerald-300">{demo.config.result}</dd>
                      </div>
                    )}
                  </dl>
                </div>

                <div>
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">Provenance & Hashes</h3>
                  <dl className="space-y-2 text-sm">
                    {demo.config.hashes && Object.entries(demo.config.hashes).map(([k, v]) => (
                      <div key={k} className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0 font-mono text-xs">{k}</dt>
                        <dd className="font-mono text-slate-400 truncate">{formatHash(v)}</dd>
                      </div>
                    ))}
                    {demo.runId && (
                      <div className="flex gap-4">
                        <dt className="text-slate-500 w-32 shrink-0">Run ID</dt>
                        <dd className="font-mono text-slate-300">{demo.runId}</dd>
                      </div>
                    )}
                    {!demo.config.hashes && !demo.runId && (
                      <dd className="text-slate-500">No provenance hashes recorded</dd>
                    )}
                  </dl>
                </div>
              </div>

              {/* Metrics */}
              {demo.metrics && Object.keys(demo.metrics).length > 0 && (
                <div>
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">Metrics & Results</h3>
                  <div className="overflow-x-auto rounded-xl border border-slate-800">
                    <table className="w-full text-sm">
                      <thead className="bg-slate-900 text-slate-300">
                        <tr>
                          <th className="px-4 py-2 text-left font-semibold">Metric</th>
                          <th className="px-4 py-2 text-left font-semibold">Value</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(demo.metrics).map(([k, v]) => (
                          <tr key={k} className="border-t border-slate-800/50">
                            <td className="px-4 py-2 text-slate-400 font-mono">{k}</td>
                            <td className="px-4 py-2 text-white font-mono">{String(v)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Visualizations */}
              {demo.visualizations && demo.visualizations.length > 0 && (
                <div>
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">Visualizations</h3>
                  <div className="grid gap-4 sm:grid-cols-2">
                    {demo.visualizations.map((viz, i) => (
                      <div key={i} className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
                        <div className="text-xs text-slate-500 mb-1">{viz.type}</div>
                        <div className="aspect-video rounded-lg bg-slate-900 flex items-center justify-center">
                          <span className="text-slate-600">[Visualization: {viz.path}]</span>
                        </div>
                        <p className="mt-2 text-xs text-slate-500">{viz.caption}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Claims Supported */}
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-emerald-500/80 mb-2 flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-emerald-500" /> Claims Supported
                  </h3>
                  <ul className="space-y-1">
                    {demo.claimsSupported.length > 0 ? (
                      demo.claimsSupported.map((c) => (
                        <li key={c} className="text-sm text-emerald-300 flex items-center gap-2">
                          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                          {c}
                        </li>
                      ))
                    ) : (
                      <li className="text-sm text-slate-500">None</li>
                    )}
                  </ul>
                </div>

                <div>
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-rose-500/80 mb-2 flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-rose-500" /> Claims NOT Supported
                  </h3>
                  <ul className="space-y-1">
                    {demo.claimsNotSupported.map((c) => (
                      <li key={c} className="text-sm text-rose-300 flex items-center gap-2">
                        <span className="h-1.5 w-1.5 rounded-full bg-rose-500" />
                        {c}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Limitations */}
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-widest text-amber-500/80 mb-2 flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-amber-500" /> Limitations
                </h3>
                <ul className="space-y-1 text-sm text-slate-400">
                  {demo.limitations.map((l) => (
                    <li key={l} className="flex items-start gap-2">
                      <span className="mt-1 h-1.5 w-1.5 rounded-full bg-amber-500 shrink-0" />
                      {l}
                    </li>
                  ))}
                </ul>
              </div>

              {/* Reproduction */}
              {demo.reproductionInstructions && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
                  <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-500 mb-2">Reproduction Instructions</h3>
                  <pre className="text-sm font-mono text-slate-300 whitespace-pre-wrap">{demo.reproductionInstructions}</pre>
                </div>
              )}
            </div>
          </section>
        ))}
      </div>

      {/* Framework note */}
      <section className="mt-12 rounded-xl border border-slate-800 bg-slate-900/30 p-6">
        <h2 className="text-xl font-semibold text-white">Demonstration Framework</h2>
        <p className="mt-3 text-slate-400">
          This framework is designed to accommodate future RHAN execution records as implementation waves complete.
          Each demonstration entry follows a structured schema capturing:
        </p>
        <ul className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3 text-sm text-slate-300">
          <li>• Objective & research question</li>
          <li>• Relevant architectural ambitions</li>
          <li>• System configuration (model, checkpoint, dataset)</li>
          <li>• Provenance hashes & run identifiers</li>
          <li>• Inputs, outputs, metrics</li>
          <li>• Visualizations (images, videos, interactive)</li>
          <li>• Explicit limitations</li>
          <li>• Claims supported / NOT supported</li>
          <li>• Reproduction instructions</li>
        </ul>
        <p className="mt-4 text-slate-400">
          New demonstrations are added by extending the <code className="rounded bg-slate-800 px-1.5 text-cyan-200">DEMONSTRATIONS</code>
          array in <code className="rounded bg-slate-800 px-1.5 text-cyan-200">src/pages/Demonstrations.tsx</code>. No redesign required.
        </p>
      </section>
    </div>
  );
}
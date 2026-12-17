import { GROUPS, DOCS, MANIFEST } from "../lib/docs";
import { gateLabel, getCapability, getGateCounts, getGateRows, getStatusSnapshot, type GateState } from "../lib/status";
import { GlossaryTerm } from "../components/GlossaryTerm";

const AMBITIONS = [
  { code: "SS1", alt: "ENC", name: "Sensors & Modality Encoders", purpose: "Produce typed perceptual measurements with calibrated uncertainty", layer: 1 },
  { code: "SS2", alt: "OBM", name: "Observation Manager", purpose: "Validate, canonicalize, timestamp, and preserve observations with provenance", layer: 1 },
  { code: "SS3", alt: "EAE", name: "Entity Association & Perception", purpose: "Maintain entity hypotheses and probabilistic assignment", layer: 2 },
  { code: "SS4", alt: "EFC", name: "Evidence Factor Compiler", purpose: "Convert measurements into proposition-scoped likelihood factors", layer: 2 },
  { code: "SS5", alt: "ERE", name: "Evidence Relationship Engine", purpose: "Represent acquisition relationships, dependence, complementarity", layer: 2 },
  { code: "SS6", alt: "RUE", name: "Reliability & Uncertainty Engine", purpose: "Estimate and propagate reliability, quality, measurement/model uncertainty", layer: 2 },
  { code: "SS7", alt: "PBE", name: "Probabilistic Belief Engine (FL-RBPF)", purpose: "Central posterior over discrete/continuous hypotheses via Fixed-Lag RBPF", layer: 3 },
  { code: "SS8", alt: "PWM", name: "Predictive World Model", purpose: "Model entity/scene evolution, future states, observation predictions", layer: 3 },
  { code: "SS9", alt: "APE", name: "Active Perception Engine", purpose: "Evaluate whether acquiring new observations is worth cost and risk", layer: 3 },
  { code: "SS10", alt: "ACC", name: "Adaptive Computation Controller", purpose: "Allocate additional computation to existing observations and inference", layer: 3 },
  { code: "SS11", alt: "DAS", name: "Decision & Action System", purpose: "Produce decisions, abstentions, information requests, escalations", layer: 3 },
  { code: "SS12", alt: "MEM", name: "Memory Subsystem", purpose: "Episodic, semantic, world-state, procedural, and uncertainty/provenance memory", layer: 3 },
  { code: "SS13", alt: "AUD", name: "Audit & Provenance Infrastructure", purpose: "Reconstruct computational path from observations to decisions", layer: 0 },
];

const LAYERS = [
  { n: 0, title: "Cross-cutting", sub: "Audit, provenance, memory", color: "from-slate-500/20 to-slate-500/0 border-slate-500/40 text-slate-300" },
  { n: 1, title: "Signal → Evidence", sub: "Learned perception, deterministic bookkeeping", color: "from-sky-500/20 to-sky-500/0 border-sky-500/40 text-sky-300" },
  { n: 2, title: "Evidence Intelligence", sub: "Probabilistic inference over a ledger", color: "from-violet-500/20 to-violet-500/0 border-violet-500/40 text-violet-300" },
  { n: 3, title: "State · Prediction · Decision", sub: "Belief, world model, adaptive control", color: "from-emerald-500/20 to-emerald-500/0 border-emerald-500/40 text-emerald-300" },
];

const GATE_WAVES: Record<string, string> = {
  G0: "Wave 0.1",
  G1: "Wave 1",
  G2: "Wave 2",
  G3: "Wave 2",
  G4: "Wave 2",
  G5: "Wave 3",
  G6: "Wave 5",
  G7: "Wave 7",
  G8: "Wave 7",
  G9: "Wave 10",
};

const HERO_LOOP = [
  {
    step: "1",
    title: "Observe",
    sub: "Camera frames → typed measurements",
    detail: "Neural encoders extract detections and features, tagged with timestamps, calibration, and source provenance (SS1–SS2).",
    example: "Two crops from Frame #42 see a mug-like shape; both share one acquisition ID so they aren't counted twice.",
    badge: "border-sky-500/40 bg-sky-500/10 text-sky-300",
  },
  {
    step: "2",
    title: "Evidence",
    sub: "Measurements → calibrated factors",
    detail: "Each observation becomes a likelihood factor tied to a specific proposition, with shared sources grouped (SS3–SS6).",
    example: "Joint factor from Frame #42 gives 3:1 odds for 'ceramic cup'; a blurry later angle gives 1.4:1.",
    badge: "border-violet-500/40 bg-violet-500/10 text-violet-300",
  },
  {
    step: "3",
    title: "Belief",
    sub: "Factors → 512-particle posterior",
    detail: "The FL-RBPF belief engine tracks competing object identities and continuous 3D/plane state via UKFs (SS7–SS8, SS12).",
    example: "Posterior reaches 75% 'cup', 25% 'bowl'—retaining the conflict instead of forcing 99% certainty.",
    badge: "border-cyan-500/40 bg-cyan-500/10 text-cyan-300",
  },
  {
    step: "4",
    title: "Decide",
    sub: "Belief → act, sense, compute, or abstain",
    detail: "If confident, act. If unsure, choose between taking a new view (VOI) or re-analyzing frames (VOC), or emit ABSTAIN (SS9–SS11).",
    example: "If the task requires 90% certainty, the system requests one more camera angle—or abstains if budget is spent.",
    badge: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  },
];

function GateBadge({ state }: { state: GateState }) {
  const label = gateLabel(state);
  if (state === "pass") return <span className="rounded border border-emerald-500/30 bg-emerald-500/15 px-2 py-0.5 text-xs font-medium text-emerald-300">{label}</span>;
  if (state === "fail") return <span className="rounded border border-rose-500/30 bg-rose-500/15 px-2 py-0.5 text-xs font-medium text-rose-300">{label}</span>;
  return <span className="rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-xs font-medium text-slate-400">{label}</span>;
}

const OPEN_ITEMS = [
  { id: "U-01", title: "Amendments 1.2/1.3 absent — clause-level comparison incomplete", severity: "HIGH" },
  { id: "U-05", title: "Wave 3 G5 not run — no real-data perception thresholds or calibration", severity: "HIGH" },
  { id: "U-09", title: "legacy/stage1cd/FINDINGS.md absent — ADR-014/015 cannot quote original", severity: "MEDIUM" },
  { id: "U-10", title: "MANIFEST.sha256 migration policy undefined — hash rotation untested", severity: "MEDIUM" },
];

export default function Home({ go }: { go: (p: string) => void }) {
  const docCount = DOCS.length;
  const categoryCounts = new Map<string, number>();
  for (const doc of DOCS) {
    categoryCounts.set(doc.category, (categoryCounts.get(doc.category) || 0) + 1);
  }
  const totalWords = DOCS.reduce((sum, d) => sum + d.words, 0);
  const totalMinutes = Math.round(totalWords / 220);
  const totalDiagrams = DOCS.reduce((sum, d) => sum + d.diagrams.length, 0);

  const gates = getGateRows();
  const gateCounts = getGateCounts();
  const statusSnapshot = getStatusSnapshot();
  const flrbpfCapability = getCapability("FL-RBPF");
  const ukfCapability = getCapability("Square-root UKF");
  const gatesPassed = gateCounts.pass;
  const gatesTotal = gates.length;

  const authorityCounts = new Map<string, number>();
  for (const doc of DOCS) {
    authorityCounts.set(doc.authority, (authorityCounts.get(doc.authority) || 0) + 1);
  }

  return (
    <div className="mx-auto max-w-7xl overflow-x-hidden px-4 pb-24 pt-6 sm:px-8 sm:pt-8">
      {/* 1. FRONT DOOR: Plain-language intro */}
      <header className="mb-10">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400 sm:text-sm">
          RHAN-ATLAS · Visual Perception Architecture
        </p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight text-white sm:text-5xl">
          How RHAN turns camera frames into honest decisions
        </h1>
        <p className="mt-4 max-w-3xl text-base leading-7 text-slate-300 sm:text-lg sm:leading-8">
          <GlossaryTerm term="RHAN">RHAN</GlossaryTerm> (<em>Reliable Adaptive Visual Perception</em>) is a visual
          perception system that separates <strong>what a neural network sees</strong> from{" "}
          <strong>how sure the system should be</strong>. Instead of outputting a single overconfident label per image,
          it tracks competing object hypotheses with a probabilistic engine (<GlossaryTerm term="FL-RBPF" />), avoids
          double-counting correlated views (<GlossaryTerm term="Dependence" />), and explicitly chooses to act, gather a
          better view (<GlossaryTerm term="VOI">VOI</GlossaryTerm>), or <GlossaryTerm term="Abstention">abstain</GlossaryTerm>.
        </p>

        {/* Action buttons — wrapped cleanly for mobile */}
        <div className="mt-6 flex flex-wrap items-center gap-2.5">
          <button
            onClick={() => {
              const first = DOCS.find((d) => d.file === "MASTER_SPECIFICATION.md");
              go(first ? `/doc/${first.num}` : "/doc/00");
            }}
            className="rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:opacity-90 sm:px-4 sm:text-sm"
          >
            Start Reading: Master Spec
          </button>
          <button
            onClick={() => go("/architecture-atlas")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-500 hover:text-cyan-300 sm:px-4 sm:text-sm"
          >
            Architecture Atlas
          </button>
          <button
            onClick={() => go("/glossary")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-500 hover:text-cyan-300 sm:px-4 sm:text-sm"
          >
            Glossary & Codes
          </button>
          <button
            onClick={() => go("/demonstrations")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-500 hover:text-cyan-300 sm:px-4 sm:text-sm"
          >
            Worked Demonstrations
          </button>
        </div>
      </header>

      {/* 2. HERO LOOP DIAGRAM + WORKED EXAMPLE */}
      <section className="mb-12" aria-labelledby="hero-loop-heading">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 id="hero-loop-heading" className="text-xl font-semibold text-white sm:text-2xl">
              The Core Loop (End-to-End Example)
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Suppose a camera sees a cup on a cluttered table. Here is how RHAN decides how sure it is:
            </p>
          </div>
          <span className="text-xs text-slate-500">
            Hover dotted terms like <GlossaryTerm term="SS1–SS13" /> or <GlossaryTerm term="UKF" /> for definitions
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {HERO_LOOP.map((stage) => (
            <div
              key={stage.step}
              className="flex min-w-0 flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/40 p-4"
            >
              <div>
                <div className="flex items-center gap-2.5">
                  <span className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full border font-mono text-xs font-bold ${stage.badge}`}>
                    {stage.step}
                  </span>
                  <div>
                    <h3 className="text-base font-semibold text-white">{stage.title}</h3>
                    <p className="text-xs text-slate-400">{stage.sub}</p>
                  </div>
                </div>
                <p className="mt-3 text-sm leading-6 text-slate-300">{stage.detail}</p>
              </div>
              <div className="mt-4 rounded-lg border border-slate-800/80 bg-slate-950/60 p-3 text-xs leading-5 text-slate-400">
                <span className="font-semibold text-cyan-300">Cup example: </span>
                {stage.example}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 3. PROMOTED READING PATHS */}
      <section className="mb-14">
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-xl font-semibold text-white sm:text-2xl">Where to Start: Recommended Reading Paths</h2>
            <p className="mt-1 text-sm text-slate-400">
              The full archive has {docCount} documents—pick a 4-document path matched to your goal instead of reading top to bottom.
            </p>
          </div>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <PathCard
            title="1. Architectural Overview"
            description="Start here for the plain-language contract and 3 core separations"
            steps={[
              "MASTER_SPECIFICATION.md",
              "00_PROJECT_CHARTER/SYSTEM_IDENTITY.md",
              "02_SYSTEM_ARCHITECTURE/EXECUTIVE_ARCHITECTURE.md",
              "18_REFERENCE_EXAMPLES/FIVE_VIEW_INFERENCE_EXAMPLE.md",
            ]}
            go={go}
            color="cyan"
          />
          <PathCard
            title="2. Mathematical Core"
            description="FL-RBPF particles, Murty assignment, UKF, and belief state"
            steps={[
              "05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md",
              "05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md",
              "05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md",
              "06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md",
            ]}
            go={go}
            color="violet"
          />
          <PathCard
            title="3. Implementation Roadmap"
            description="Dependency-ordered waves with exit gates"
            steps={[
              "15_IMPLEMENTATION_ROADMAP/MASTER_ROADMAP.md",
              "15_IMPLEMENTATION_ROADMAP/CRITICAL_PATH.md",
              "15_IMPLEMENTATION_ROADMAP/WAVE_00_SPECIFICATION.md",
              "15_IMPLEMENTATION_ROADMAP/WAVE_01_FOUNDATIONS.md",
            ]}
            go={go}
            color="emerald"
          />
          <PathCard
            title="4. Validation & Evidence"
            description="How capabilities are verified and gated (G0–G9)"
            steps={[
              "14_VALIDATION/VERIFICATION_STRATEGY.md",
              "14_VALIDATION/ACCEPTANCE_MATRIX.md",
              "CONSISTENCY_REPORT.md",
              "IMPLEMENTATION_STATUS.md",
            ]}
            go={go}
            color="sky"
          />
        </div>
      </section>

      {/* 4. ARCHITECTURE LAYERS */}
      <section className="mb-14">
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-xl font-semibold text-white sm:text-2xl">
              System Architecture — <GlossaryTerm term="SS1–SS13">13 Subsystems</GlossaryTerm> in 4 Layers
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Each subsystem has both a numbered ID (<code className="text-cyan-300">SS1–SS13</code>) and a 3-letter dossier code (<code className="text-violet-300">ENC, OBM, …</code>).
            </p>
          </div>
          <button onClick={() => go("/glossary")} className="text-xs font-medium text-cyan-400 hover:underline">
            View full SS ↔ code crosswalk →
          </button>
        </div>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {LAYERS.map((layer) => (
            <div key={layer.n} className="min-w-0 rounded-xl border border-slate-800 bg-slate-900/30 p-5">
              <div className="mb-2 flex items-baseline gap-2">
                <span className="font-mono text-xs text-slate-500">L{layer.n}</span>
                <h3 className="font-semibold text-white">{layer.title}</h3>
              </div>
              <p className="mb-4 text-xs text-slate-400">{layer.sub}</p>
              <ul className="space-y-2.5">
                {AMBITIONS.filter((a) => a.layer === layer.n).map((a) => (
                  <li key={a.code} className="text-sm text-slate-300">
                    <div className="flex items-baseline gap-2">
                      <span className="font-mono text-xs font-semibold text-cyan-400 shrink-0">{a.code}</span>
                      <span className="font-mono text-[11px] text-slate-500 shrink-0">({a.alt})</span>
                      <span className="font-medium text-white">{a.name}</span>
                    </div>
                    <p className="mt-0.5 pl-8 text-xs leading-5 text-slate-400">{a.purpose}</p>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* 5. ENGINEERING & VERIFICATION STATUS (Moved below architecture explanation) */}
      <div className="mb-6 border-t border-slate-800/80 pt-10">
        <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">Engineering & Verification Status</p>
        <h2 className="mt-1 text-2xl font-semibold text-white">Archive Metrics, Acceptance Gates & Open Items</h2>
      </div>

      {/* Quick stats */}
      <div className="mb-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
        <StatCard label="Documents" value={docCount} subtitle={`${totalMinutes} min total`} color="cyan" />
        <StatCard label="Concept Areas" value={categoryCounts.size} subtitle="Sidebar sections" color="sky" />
        <StatCard label="Gates Passed" value={`${gatesPassed}/${gatesTotal}`} subtitle={gatesPassed === gatesTotal ? "All clear" : "In progress"} color={gatesPassed === gatesTotal ? "emerald" : "amber"} />
        <StatCard label="Mermaid Diagrams" value={totalDiagrams} subtitle="Plus semantic figures" color="emerald" />
        <StatCard label="ADRs" value={authorityCounts.get("L2_ADR") || 0} subtitle="Design decisions" color="violet" />
        <StatCard label="Manifest" value={MANIFEST.length} subtitle="SHA-256 tracked" color="cyan" />
      </div>

      {/* Quick tools strip */}
      <div className="mb-12 flex flex-wrap gap-2.5">
        <button onClick={() => go("/fl-rbpf-spec")} className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-500 hover:text-cyan-300">
          ◆ FL-RBPF Spec Benchmark
        </button>
        <button onClick={() => go("/diagrams")} className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-violet-500 hover:text-violet-300">
          ◇ Diagram Gallery ({totalDiagrams})
        </button>
        <button onClick={() => go("/manifest")} className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-500 hover:text-cyan-300">
          ✓ Verify Manifest ({MANIFEST.length} files)
        </button>
      </div>

      {/* Acceptance Gates */}
      <section className="mb-12">
        <h3 className="mb-3 text-xl font-semibold text-white">
          Acceptance Gates (<GlossaryTerm term="G0–G9">G0–G9</GlossaryTerm>, Cumulative)
        </h3>
        <p className="mb-4 text-sm text-slate-400">
          Acceptance Matrix v{statusSnapshot.acceptanceVersion} · {statusSnapshot.acceptanceDate}. A later gate cannot be claimed while an earlier one fails.
        </p>
        <div className="min-w-0 max-w-full overflow-x-auto rounded-lg border border-slate-800">
          <table className="w-full text-xs sm:text-sm">
            <thead className="bg-slate-900 text-slate-300">
              <tr>
                <th className="px-4 py-3 text-left font-semibold">Gate</th>
                <th className="px-4 py-3 text-left font-semibold">Requirement</th>
                <th className="px-4 py-3 text-left font-semibold">Status</th>
                <th className="hidden px-4 py-3 text-left font-semibold sm:table-cell">Wave</th>
              </tr>
            </thead>
            <tbody>
              {gates.map((gate) => (
                <tr key={gate.id} className="border-t border-slate-800/50 hover:bg-slate-900/30">
                  <td className="px-4 py-3 font-mono text-sky-300">{gate.id}</td>
                  <td className="px-4 py-3 text-slate-300">{gate.requirement}</td>
                  <td className="px-4 py-3"><GateBadge state={gate.state} /></td>
                  <td className="hidden px-4 py-3 font-mono text-slate-500 sm:table-cell">{GATE_WAVES[gate.id] ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Open Items */}
      <section className="mb-12">
        <h3 className="mb-4 flex items-center gap-2 text-xl font-semibold text-white">
          <span className="h-2 w-2 rounded-full bg-amber-500" /> Open & Unresolved Items
        </h3>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {OPEN_ITEMS.map((item) => (
            <div key={item.id} className="rounded-xl border border-slate-800 bg-slate-900/30 p-4">
              <div className="mb-1 flex items-baseline gap-2">
                <span className="font-mono text-xs text-amber-400">{item.id}</span>
                <span className={`text-xs font-medium ${item.severity === "HIGH" ? "text-rose-300" : "text-amber-300"}`}>{item.severity}</span>
              </div>
              <p className="text-sm text-slate-400">{item.title}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Documentation Categories */}
      <section className="mb-12">
        <h3 className="mb-4 text-xl font-semibold text-white">Browse by Category ({categoryCounts.size} Areas)</h3>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {Array.from(categoryCounts.entries())
            .filter(([cat]) => cat !== "ROOT")
            .sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }))
            .map(([cat, count]) => {
              const group = GROUPS.find((g) => g.category === cat);
              return (
                <button
                  key={cat}
                  onClick={() => go(`/doc/${group?.nums[0] || "00"}`)}
                  className="rounded-xl border border-slate-800 bg-slate-900/30 p-4 text-left transition hover:border-cyan-500 hover:bg-slate-900/50"
                >
                  <div className="mb-2 flex items-baseline justify-between">
                    <span className="font-mono text-xs text-slate-500">{cat}</span>
                    <span className="font-mono text-sm text-cyan-300">{count} docs</span>
                  </div>
                  <h4 className="text-sm font-semibold text-white">{group?.name || cat}</h4>
                </button>
              );
            })}
        </div>
      </section>

      {/* Implementation Progress */}
      <section>
        <h3 className="mb-4 text-xl font-semibold text-white">Implementation Progress (<GlossaryTerm term="Waves">Waves</GlossaryTerm>)</h3>
        <div className="space-y-4">
          <WaveProgress
            wave="Wave 0.1"
            title="Consistency Closure"
            status="PASS"
            details={[
              "11 JSON Schemas validated (Draft 2020-12)",
              "22 positive/negative fixtures pass",
              "Source-authority archive created",
              "All harness scripts PASS",
            ]}
          />
          <WaveProgress
            wave="Wave 0.2"
            title="Exact-Enumeration Oracle"
            status="PASS"
            details={[
              "Exhaustive recursion for small bounded problems",
              "Log-space partition, MAP, marginals, result hash",
              "21/21 oracle tests pass",
              "Independent reference for Murty/B&B verification",
            ]}
          />
          <WaveProgress
            wave="Wave 1"
            title="Foundational Runtime"
            status="PASS"
            details={[
              "11 canonical schemas as immutable dataclasses",
              "Observation manager: hashing, canonicalization, duplicates",
              "Evidence factor/group/dependence records + neutral certificate",
              "Audit hash chain + SQLite index",
              "101/101 Wave 1 tests pass",
            ]}
          />
          <WaveProgress
            wave="Wave 1.1"
            title="Hardening Audit"
            status="PASS"
            details={[
              "JSON Schema Draft 2020-12 enforced (Draft 7 removed)",
              "All records recursively frozen (MappingProxyType/tuples)",
              "126/126 focused tests pass",
            ]}
          />
          <WaveProgress
            wave="Wave 2"
            title="Discrete Assignment & Enumeration"
            status="PASS"
            details={[
              "Canonical detection-to-choice model with N_max",
              "Murty k-best for additive + B&B for non-additive",
              "171/171 tests pass (incl. 10 adversarial + 7 zero-mass)",
            ]}
          />
          <WaveProgress
            wave="Wave 3"
            title="Visual Perception Subsystem"
            status="PARTIAL"
            details={[
              "DINOv2 ViT-B/14 encoder + FPN + deformable decoder",
              "Calibration machinery (temp/vector scaling, ECE-15, Brier, NLL)",
              "18/18 Wave 3 contract tests pass; 189/189 full regression",
              "G5 NOT RUN — real-data holdout & calibration pending",
            ]}
          />
          <WaveProgress
            wave="Wave 4–11"
            title="Belief, World Model, Active, Memory, Causal, Unification"
            status="NOT RUN"
            details={[
              `FL-RBPF: ${flrbpfCapability.level}`,
              `Square-root UKF: ${ukfCapability.level}`,
              `World model: ${getCapability("World model").level}`,
              `Active sensing / computation: ${getCapability("Active sensing / computation").level}`,
              `Memory: ${getCapability("Memory").level}`,
              `Causal registry: ${getCapability("Causal registry").level}`,
            ]}
          />
        </div>
      </section>
    </div>
  );
}

function StatCard({ label, value, subtitle, color }: { label: string; value: string | number; subtitle: string; color: string }) {
  const colors: Record<string, string> = {
    cyan: "border-cyan-500/40 bg-cyan-500/5 text-cyan-300",
    sky: "border-sky-500/40 bg-sky-500/5 text-sky-300",
    violet: "border-violet-500/40 bg-violet-500/5 text-violet-300",
    emerald: "border-emerald-500/40 bg-emerald-500/5 text-emerald-300",
    amber: "border-amber-500/40 bg-amber-500/5 text-amber-300",
    blue: "border-blue-500/40 bg-blue-500/5 text-blue-300",
    slate: "border-slate-500/40 bg-slate-500/5 text-slate-300",
  };
  return (
    <div className={`rounded-xl border p-4 ${colors[color]}`}>
      <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-bold tracking-tight text-white">{value}</p>
      <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
    </div>
  );
}

function PathCard({ title, description, steps, go, color }: { title: string; description: string; steps: string[]; go: (p: string) => void; color: string }) {
  const colors: Record<string, string> = {
    cyan: "border-cyan-500/40 bg-cyan-500/5 text-cyan-300",
    violet: "border-violet-500/40 bg-violet-500/5 text-violet-300",
    emerald: "border-emerald-500/40 bg-emerald-500/5 text-emerald-300",
    sky: "border-sky-500/40 bg-sky-500/5 text-sky-300",
  };
  const resolveNum = (file: string) => DOCS.find((d) => d.file === file)?.num ?? "00";
  return (
    <div className={`w-full min-w-0 rounded-xl border p-4 text-left ${colors[color]}`}>
      <h3 className="font-semibold text-white">{title}</h3>
      <p className="mt-1 text-xs leading-5 text-slate-400">{description}</p>
      <ol className="mt-3 space-y-1.5">
        {steps.map((step, i) => {
          const target = DOCS.find((d) => d.file === step);
          return (
            <li key={step} className="min-w-0">
              <button
                type="button"
                onClick={() => go(`/doc/${resolveNum(step)}`)}
                className="flex w-full min-w-0 items-start gap-2 rounded px-1 py-0.5 text-left text-xs text-slate-300 transition hover:bg-slate-900/60 hover:text-cyan-300"
              >
                <span className="shrink-0 font-mono text-slate-500">{i + 1}.</span>
                <span className="min-w-0 truncate font-medium">{target?.title ?? step}</span>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

interface WaveProgressProps {
  wave: string;
  title: string;
  status: "PASS" | "PARTIAL" | "NOT RUN";
  details: string[];
}

function WaveProgress({ wave, title, status, details }: WaveProgressProps) {
  const statusColors = {
    PASS: "bg-emerald-500/15 border-emerald-500/30 text-emerald-300",
    PARTIAL: "bg-amber-500/15 border-amber-500/30 text-amber-300",
    "NOT RUN": "bg-slate-800 border-slate-700 text-slate-500",
  };
  const badgeColors = {
    PASS: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    PARTIAL: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    "NOT RUN": "bg-slate-800 text-slate-500 border-slate-700",
  };

  return (
    <div className={`rounded-xl border p-4 ${statusColors[status]}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-xs text-slate-500">{wave}</span>
          <h4 className="font-semibold text-white">{title}</h4>
          <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${badgeColors[status]}`}>{status}</span>
        </div>
      </div>
      <ul className="mt-3 space-y-1.5 text-sm text-slate-300">
        {details.map((d, i) => (
          <li key={i} className="flex items-start gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-slate-500" />
            {d}
          </li>
        ))}
      </ul>
    </div>
  );
}

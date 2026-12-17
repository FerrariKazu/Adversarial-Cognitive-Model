export interface GlossaryEntry {
  term: string;
  aliases?: string[];
  short: string;
  detail: string;
  category: "System" | "Inference" | "Evidence" | "Verification" | "Crosswalk";
}

export const GLOSSARY: GlossaryEntry[] = [
  {
    term: "RHAN",
    aliases: ["RHAN-ATLAS"],
    short: "Reliable Adaptive Visual Perception (legacy dossier name: Recurrent Hybrid Attention Network).",
    detail:
      "The integrated visual perception architecture. Modern blueprint docs define RHAN as Reliable Adaptive Visual Perception; older dossier sections occasionally use the legacy expansion 'Recurrent Hybrid Attention Network'—both refer to the same system. ATLAS stands for Architecture, Theory, Learning, Audit & Systems.",
    category: "System",
  },
  {
    term: "SS1–SS13",
    aliases: ["SS1", "SS2", "SS3", "SS4", "SS5", "SS6", "SS7", "SS8", "SS9", "SS10", "SS11", "SS12", "SS13"],
    short: "The 13 numbered subsystems of RHAN across 4 architectural layers.",
    detail:
      "SS1–SS2 convert camera frames into tracked, timestamped observations (Signal → Evidence). SS3–SS6 turn observations into calibrated likelihood factors with dependence and reliability tracking (Evidence Intelligence). SS7–SS12 maintain the probabilistic belief, world model, active control, and memory. SS13 provides cross-cutting audit & provenance.",
    category: "System",
  },
  {
    term: "ENC / OBM / EAE",
    aliases: ["ENC", "OBM", "EAE", "EFC", "ERE", "RUE", "PBE", "PWM", "APE", "ACC", "DAS", "MEM", "AUD"],
    short: "3-letter dossier subsystem codes that map 1-to-1 onto SS1–SS13.",
    detail:
      "Some dossier sections group or abbreviate subsystems with 3-letter codes: ENC (Encoders → SS1), OBM (Observation Manager → SS2), EAE (Entity Association → SS3), EFC (Evidence Factor Compiler → SS4), ERE (Evidence Relationship Engine → SS5), RUE (Reliability & Uncertainty → SS6), PBE/FL-RBPF (Probabilistic Belief → SS7), PWM (Predictive World Model → SS8), APE (Active Perception → SS9), ACC (Adaptive Computation → SS10), DAS (Decision & Action → SS11), MEM (Memory → SS12), AUD (Audit → SS13).",
    category: "Crosswalk",
  },
  {
    term: "FL-RBPF",
    aliases: ["RBPF"],
    short: "Fixed-Lag Rao-Blackwellized Particle Filter — the core probabilistic belief engine (SS7).",
    detail:
      "Combines particles for discrete choices (which object is which, whether an object exists) with an exact analytical Gaussian tracker (UKF) inside each particle for continuous state (position, velocity). 'Fixed-lag' means it can revise recent decisions within a short 30-epoch (≤ 2 s) window when late evidence arrives.",
    category: "Inference",
  },
  {
    term: "UKF",
    aliases: ["Square-root UKF"],
    short: "Unscented Kalman Filter — tracks continuous position, size, and velocity inside each particle.",
    detail:
      "A sigma-point Kalman filter that propagates continuous object states through nonlinear motion/camera models without needing analytic Jacobians. The square-root form keeps covariance matrices numerically positive-definite.",
    category: "Inference",
  },
  {
    term: "ESS",
    short: "Effective Sample Size — measures how many of the 512 particles still carry meaningful probability mass.",
    detail:
      "When a few particles dominate the weight, ESS drops (particle degeneracy). When ESS falls below threshold, FL-RBPF triggers systematic resampling and Metropolis-Hastings rejuvenation to restore hypothesis diversity.",
    category: "Inference",
  },
  {
    term: "Proposition",
    aliases: ["proposition-scoped"],
    short: "A specific, testable statement about the world (e.g., 'Object 3 is a ceramic cup').",
    detail:
      "In RHAN, evidence is never a generic 'confidence score'. Every likelihood factor is scoped to an explicit proposition H so probabilities can be combined without double-counting.",
    category: "Evidence",
  },
  {
    term: "Provenance",
    short: "The tamper-evident lineage recording which camera frame, encoder, and calibration produced a piece of evidence.",
    detail:
      "Tracks acquisition_id, model version, and calibration artifact. Without provenance, the system cannot tell whether two agreeing measurements came from two independent views or the same frame processed twice.",
    category: "Evidence",
  },
  {
    term: "Dependence",
    short: "Shared-source correlation between two measurements (e.g., two crops from the same image).",
    detail:
      "If two measurements share an acquisition or latent source, multiplying their likelihoods independently would double-count evidence. RHAN's Evidence Relationship Engine (SS5) groups dependent factors into joint factors.",
    category: "Evidence",
  },
  {
    term: "VOI / VOC",
    aliases: ["VOI", "VOC"],
    short: "Value of Information (taking a new camera view) vs Value of Computation (re-analyzing existing frames).",
    detail:
      "Active sensing (SS9) evaluates VOI to decide if moving/acquiring a new frame is worth the cost. Adaptive computation (SS10) evaluates VOC to decide if spending more compute on existing frames reduces uncertainty—without ever treating re-computation as independent evidence.",
    category: "System",
  },
  {
    term: "Abstention",
    aliases: ["ABSTAIN"],
    short: "Explicitly refusing to emit a confident label when evidence is insufficient or conflicting.",
    detail:
      "When conflict severity is too high or posterior confidence fails to clear the task threshold after bounded sensing/compute, SS11 emits ABSTAIN with an escalation reason instead of guessing.",
    category: "System",
  },
  {
    term: "G0–G9",
    aliases: ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"],
    short: "Cumulative acceptance gates (G0 through G9) that verify each capability before release.",
    detail:
      "Gates are strictly cumulative: a later gate cannot be claimed while an earlier gate fails or has not run. G0–G4 cover schemas, runtime, and discrete enumeration; G5 covers real-data visual perception & holdout; G6–G9 cover belief, world model, active control, and end-to-end integration.",
    category: "Verification",
  },
  {
    term: "Waves",
    aliases: ["Wave 0.1", "Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 5"],
    short: "Dependency-ordered implementation stages (Wave 0.1 through Wave 11).",
    detail:
      "Each wave implements a vertical slice of subsystems and must pass its corresponding acceptance gate(s) before the next dependent wave is unlocked.",
    category: "Verification",
  },
  {
    term: "Claim level C0",
    aliases: ["C0", "C1", "C2", "C3", "claim level"],
    short: "Evidence grading scale (C0 = unverified/structural, up to C3 = held-out empirical validation).",
    detail:
      "Prevents architectural specifications or synthetic unit tests from being presented as real-world empirical proof. Real-data holdout claims require G5+ clearance.",
    category: "Verification",
  },
];

export const SUBSYSTEM_CROSSWALK = [
  { ss: "SS1", code: "ENC", name: "Sensors & Modality Encoders", layer: "L1: Signal → Evidence", role: "Turn raw RGB frames into typed detections & features with uncertainty." },
  { ss: "SS2", code: "OBM", name: "Observation Manager", layer: "L1: Signal → Evidence", role: "Validate, hash, timestamp, and deduplicate observations with provenance." },
  { ss: "SS3", code: "EAE", name: "Entity Association & Perception", layer: "L2: Evidence Intelligence", role: "Track which detection belongs to which object hypothesis (Murty / B&B)." },
  { ss: "SS4", code: "EFC", name: "Evidence Factor Compiler", layer: "L2: Evidence Intelligence", role: "Convert measurements into calibrated, proposition-scoped likelihood factors." },
  { ss: "SS5", code: "ERE", name: "Evidence Relationship Engine", layer: "L2: Evidence Intelligence", role: "Detect shared sources so dependent views are grouped, never double-counted." },
  { ss: "SS6", code: "RUE", name: "Reliability & Uncertainty Engine", layer: "L2: Evidence Intelligence", role: "Estimate sensor quality, occlusion, and calibration reliability." },
  { ss: "SS7", code: "PBE", name: "Probabilistic Belief Engine (FL-RBPF)", layer: "L3: State · Prediction · Decision", role: "Maintain 512-particle discrete/continuous posterior over a 30-epoch lag." },
  { ss: "SS8", code: "PWM", name: "Predictive World Model", layer: "L3: State · Prediction · Decision", role: "Forecast how objects and uncertainty evolve over the next steps." },
  { ss: "SS9", code: "APE", name: "Active Perception Engine", layer: "L3: State · Prediction · Decision", role: "Decide when acquiring a new observation (VOI) justifies the cost." },
  { ss: "SS10", code: "ACC", name: "Adaptive Computation Controller", layer: "L3: State · Prediction · Decision", role: "Allocate extra compute (VOC) to existing frames without faking new evidence." },
  { ss: "SS11", code: "DAS", name: "Decision & Action System", layer: "L3: State · Prediction · Decision", role: "Emit decisions, explicit ABSTAINs, or escalation requests." },
  { ss: "SS12", code: "MEM", name: "Memory Subsystem", layer: "L3: State · Prediction · Decision", role: "Store episodic, semantic, world-state, and uncertainty/provenance records." },
  { ss: "SS13", code: "AUD", name: "Audit & Provenance Infrastructure", layer: "L0: Cross-cutting", role: "Hash-chained audit log reconstructing every decision back to raw frames." },
];

const TERM_LOOKUP = new Map<string, GlossaryEntry>();
for (const entry of GLOSSARY) {
  TERM_LOOKUP.set(entry.term.toLowerCase(), entry);
  for (const alias of entry.aliases ?? []) {
    TERM_LOOKUP.set(alias.toLowerCase(), entry);
  }
}

export function findGlossaryEntry(term: string): GlossaryEntry | undefined {
  return TERM_LOOKUP.get(term.trim().toLowerCase());
}

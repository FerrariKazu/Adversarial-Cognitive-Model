const test = require('node:test');
const assert = require('node:assert/strict');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const { loadTsModule } = require('./load-module.cjs');

require.extensions['.css'] = () => {};

const components = {
  gate: 'src/components/illustration/GateDependency.tsx',
  memory: 'src/components/illustration/MemoryHierarchy.tsx',
  training: 'src/components/illustration/TrainingDataFlow.tsx',
};

function render(path, exportName) {
  const module = loadTsModule(path);
  return renderToStaticMarkup(React.createElement(module[exportName]));
}

function plainText(html) {
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function assertSemanticFigure(html) {
  assert.match(html, /<figure/);
  assert.match(html, /<figcaption/);
  assert.doesNotMatch(html, /<svg|<linearGradient|window\.open/);
  assert.doesNotMatch(plainText(html), /\(not in bundle\)/);
}

test('GateDependency renders every current gate outcome and separates G5 execution from acceptance', () => {
  const status = loadTsModule('src/lib/status.ts');
  const snapshot = status.getStatusSnapshot();
  assert.equal(status.getGate('G3').state, 'pass');
  assert.equal(status.getGate('G4').state, 'fail');
  assert.equal(status.getGate('G5').state, 'notrun');

  const html = render(components.gate, 'GateDependency');
  const text = plainText(html);
  assertSemanticFigure(html);
  assert.match(text, new RegExp(`Acceptance Matrix v${snapshot.acceptanceVersion}`));
  assert.ok(text.includes('14_VALIDATION/ACCEPTANCE_MATRIX.md'));

  for (const gate of snapshot.gates) {
    const row = `${gate.id} ${status.gateLabel(gate.state)} ${gate.requirement}`;
    assert.match(text, new RegExp(escapeRegExp(row)), gate.id);
  }

  assert.match(text, /G5 may execute independently of G4/);
  assert.match(text, /G5 PASS cannot be claimed while G4 FAILs/);
  assert.doesNotMatch(text, /Always PASS|CO3D|S0\s*→|S12/);
});

test('MemoryHierarchy distinguishes four documented stores from the undefined fifth class', () => {
  const html = render(components.memory, 'MemoryHierarchy');
  const text = plainText(html);
  assertSemanticFigure(html);

  // The four documented stores, each with the role it plays relative to the
  // authoritative belief state.
  for (const store of [
    'History: episodic memory APPEND-ONLY',
    'Versioned knowledge: semantic memory VERSIONED',
    'Projection: world-state memory DERIVED VIEW',
    'Versioned policy: procedural memory VERSIONED',
  ]) {
    assert.ok(text.includes(store), store);
  }
  assert.ok(text.includes('Authoritative: the belief snapshot SOURCE OF TRUTH'));

  // The fifth class is named in the registry but has no document. The figure
  // must say so rather than invent a tier for it.
  assert.ok(text.includes('Named but undefined: uncertainty/provenance memory AI-005 OPEN'));
  assert.match(text, /no 09_MEMORY document defines its store contract/);
  assert.match(text, /must not be presented as one/);

  assert.match(text, /only authoritative state/);
  assert.match(text, /not a competing truth/);
  assert.match(text, /Replay never re-counts evidence/);
  assert.match(text, /Replay never re-counts evidence, and deleted evidence cannot return as a new witness/);
  assert.match(text, /A re-identification adds a same_entity hypothesis/);

  for (const source of [
    'MASTER_SPECIFICATION.md',
    '02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md',
    '09_MEMORY/EPISODIC_MEMORY.md',
    '09_MEMORY/SEMANTIC_MEMORY.md',
    '09_MEMORY/WORLD_STATE_MEMORY.md',
    '09_MEMORY/PROCEDURAL_MEMORY.md',
    '15_IMPLEMENTATION_ROADMAP/WAVE_08_MEMORY.md',
    '14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md',
  ]) {
    assert.ok(text.includes(source), source);
  }
  assert.doesNotMatch(text, /15_MEMORY_AND_CONTINUAL_LEARNING|CO3D|S0\s*→|S12/);
});

test('TrainingDataFlow enforces validation-only calibration and locked-test isolation', () => {
  const html = render(components.training, 'TrainingDataFlow');
  const text = plainText(html);
  assertSemanticFigure(html);

  const snapshot = loadTsModule('src/lib/status.ts').getStatusSnapshot();
  assert.match(text, /Train — fit model parameters TRAIN SEQUENCES ONLY/);
  assert.match(text, /Validation — select models MODEL SELECTION/);
  assert.match(text, /Calibration — fit and freeze VALIDATION ONLY/);
  assert.match(text, /Locked test — final evaluation NO TUNING/);
  assert.match(text, /freeze and hash the versioned calibration artifact/i);
  assert.match(text, /No path returns from locked test to training or calibration/);
  assert.match(text, new RegExp(`G7 \\(calibration and abstention\\) is NOT RUN \\(Acceptance Matrix v${snapshot.acceptanceVersion}, ${snapshot.acceptanceDate}\\)`));

  assert.match(text, /Dependence supervision/);
  assert.match(text, /provenance certificate is only an inclusion criterion, not dependence ground truth/);
  assert.match(text, /Reliability supervision/);
  assert.match(text, /reference-model error is not a reliability label/i);
  assert.match(text, /Association supervision/);
  assert.match(text, /structured global assignment target/);
  assert.match(text, /CO3D provides object-centric sequences and category labels/);

  for (const source of [
    '10_TRAINING/TRAINING_ARCHITECTURE.md',
    '10_TRAINING/DATA_AND_SUPERVISION.md',
    '10_TRAINING/OBJECTIVES_AND_LOSSES.md',
    '10_TRAINING/CALIBRATION.md',
    '14_VALIDATION/ACCEPTANCE_MATRIX.md',
  ]) {
    assert.ok(text.includes(source), source);
  }
  assert.doesNotMatch(text, /\bS(?:[0-9]|1[0-2])\b|Native annotations|Derived annotations|Unavailable supervision|Stage dependency graph/);
});

const test = require('node:test');
const assert = require('node:assert/strict');
const { loadTsModule } = require('./load-module.cjs');

test('flowchart labels quote pipes and produce balanced node shapes', () => {
  const { generateMermaidCode } = loadTsModule('src/components/visual/DataFlowDiagram.tsx');
  const code = generateMermaidCode([
    { id: 'canonicalize', label: '1. Canonicalize O_t', type: 'transform', ports: { inputs: ['raw_observations'], outputs: ['canonical_O_t, provenance, dependence'] } },
    { id: 'snapshot', label: '8. Belief Snapshot', type: 'sink', ports: { inputs: ['smoothed_marginals, status'], outputs: ['belief_snapshot'] } },
  ], [{ from: 'canonicalize', to: 'snapshot', label: 'next' }]);
  assert.ok(code.includes('canonicalize["1. Canonicalize O_t<br/>IN: raw_observations<br/>OUT: canonical_O_t, provenance, dependence"]'));
  assert.ok(code.includes('snapshot[["8. Belief Snapshot<br/>IN: smoothed_marginals, status<br/>OUT: belief_snapshot"]]'));
  assert.ok(!code.includes(' | OUT:'));
  assert.ok(!code.includes('snapshot])'));
});

test('sequence diagrams contain no flowchart-only style or classDef commands', () => {
  const { generateSequenceMermaidCode, STANDARD_PARTICIPANTS, PIPELINE_MESSAGES } = loadTsModule('src/components/visual/SequenceDiagram.tsx');
  const participants = [STANDARD_PARTICIPANTS.camera, STANDARD_PARTICIPANTS.visualEncoder, STANDARD_PARTICIPANTS.detector];
  const code = generateSequenceMermaidCode(participants, PIPELINE_MESSAGES.perceptionFrame, true);
  assert.ok(!code.includes('  style '));
  assert.ok(!code.includes('classDef'));
  assert.ok(code.includes('sequenceDiagram'));
  assert.ok(code.includes('  autonumber'));
  assert.ok(code.includes('Camera ->> VisualEncoder: raw frames at epoch t'));

  const lifecycle = generateSequenceMermaidCode(participants, [
    { from: 'VisualEncoder', to: 'Detector', label: 'association_costs', type: 'async', activation: true },
    { from: 'Detector', to: 'VisualEncoder', label: 'k_best_assignments, residual_bounds', type: 'return', deactivation: true },
    { from: 'VisualEncoder', to: 'Detector', label: 'correction at epoch τ: restore checkpoint', type: 'sync' },
  ]);
  assert.ok(lifecycle.includes('  activate Detector'));
  assert.ok(!lifecycle.includes('  activate VisualEncoder'));
  assert.ok(lifecycle.includes('correction at epoch τ — restore checkpoint'));
});

test('sequence labels never emit Mermaid statement separators', () => {
  const { generateSequenceMermaidCode, sanitizeSequenceText } = loadTsModule('src/components/visual/SequenceDiagram.tsx');
  const participants = [
    { id: 'SS7', label: 'Belief engine (SS7)' },
    { id: 'Audit', label: 'Audit log (SS13)' },
  ];
  const code = generateSequenceMermaidCode(participants, [
    { from: 'SS7', to: 'Audit', label: 'write NEW belief version; old version remains in history' },
    { from: 'Audit', to: 'SS7', label: 'note with a colon: and a semicolon; inside', note: 'audit note; with semicolon' },
  ]);
  // `;` is a Mermaid statement separator: an unescaped one splits the label
  // into a second statement and breaks the parse. `:` is the message delimiter.
  assert.ok(!/:\s*[^"\n]*;/.test(code.split('\n').filter((l) => l.includes(' ->> ') || l.includes(' -->> ')).join('\n')));
  assert.ok(code.includes('write NEW belief version, old version remains in history'));
  assert.ok(code.includes('note with a colon — and a semicolon, inside'));
  assert.ok(code.includes('audit note, with semicolon'));
  assert.equal(sanitizeSequenceText('a; b'), 'a, b');
  assert.equal(sanitizeSequenceText('a: b'), 'a — b');
});

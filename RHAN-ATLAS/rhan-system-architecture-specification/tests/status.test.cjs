const test = require('node:test');
const assert = require('node:assert/strict');
const { loadTsModule } = require('./load-module.cjs');

test('one selector exposes the current acceptance snapshot and gate states', () => {
  const status = loadTsModule('src/lib/status.ts');
  const snapshot = status.getStatusSnapshot();
  assert.equal(snapshot.acceptanceVersion, '1.9');
  assert.equal(snapshot.acceptanceDate, '2026-11-29');
  assert.equal(status.getGate('G3').state, 'pass');
  assert.equal(status.getGate('G4').state, 'fail');
  assert.equal(status.getGate('G5').state, 'notrun');
  assert.deepEqual(status.getGateCounts(), { pass: 4, fail: 1, notrun: 5, unknown: 0 });
});

test('capability text comes from Implementation Status rather than page-local claims', () => {
  const status = loadTsModule('src/lib/status.ts');
  assert.match(status.getCapability('FL-RBPF').level, /Implemented/);
  assert.match(status.getCapability('Square-root UKF').level, /Implemented/);
  assert.match(status.getCapability('Memory').level, /Specified/);
});

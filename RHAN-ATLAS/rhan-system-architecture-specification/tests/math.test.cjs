const test = require('node:test');
const assert = require('node:assert/strict');
const { loadTsModule } = require('./load-module.cjs');

test('RHAN plain notation converts conservatively to KaTeX', () => {
  const { notationToLatex } = loadTsModule('src/lib/math.ts');
  assert.equal(notationToLatex('S = H P H^T + R'), 'S = H P H^{T} + R');
  assert.equal(notationToLatex('Q_ij,t'), 'Q_{ij,t}');
  assert.equal(notationToLatex('c_{i,e} > g'), 'c_{i,e} > g');
  assert.equal(notationToLatex('w^(k)'), 'w^{(k)}');
  assert.equal(notationToLatex('φ_g'), '\\phi_{g}');
  assert.match(notationToLatex('logsumexp'), /operatorname\{logsumexp\}/);
});

test('math detection excludes schema fields, paths, and ordinary identifiers', () => {
  const { looksLikeMath } = loadTsModule('src/lib/math.ts');
  assert.equal(looksLikeMath('Q_ij,t'), true);
  assert.equal(looksLikeMath('c_{i,e} > g'), true);
  assert.equal(looksLikeMath('R_g'), true);
  assert.equal(looksLikeMath('L_traj'), true);
  assert.equal(looksLikeMath('schema_version'), false);
  assert.equal(looksLikeMath('belief_version'), false);
  assert.equal(looksLikeMath('05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md'), false);
  assert.equal(looksLikeMath('raw_frames[t]'), false);
  assert.equal(looksLikeMath('AI-002 remains OPEN. This figure uses the register\'s derived ΔVOI convention and the normative documents still require reconciliation.'), false);
  assert.equal(looksLikeMath('p_θ(a | O, T) = exp(s_θ(a))'), true);
  assert.equal(looksLikeMath('w^(k)'), true);
  assert.equal(looksLikeMath('S = H P H^T + R'), true);
  // Prose that merely contains "=" is not a formula.
  assert.equal(looksLikeMath('1000 T=1 cases, 200 T=2 cases; after C1-C:'), false);
  assert.equal(looksLikeMath('per-detection KL median 0.00856, p95 0.08103'), false);
  // Multi-word identifiers are literals, not formulas.
  assert.equal(looksLikeMath('OUT_OF_SCOPE'), false);
  assert.equal(looksLikeMath('L_assoc_aux'), false);
  assert.equal(looksLikeMath('unique_discrete_histories'), false);
  assert.equal(looksLikeMath('MH_SKIPPED_NO_RESAMPLE'), false);
  assert.equal(looksLikeMath('search_node_cap=4096'), false);
});

test('notation conversion never produces a double subscript', () => {
  const { notationToLatex } = loadTsModule('src/lib/math.ts');
  assert.equal(notationToLatex('OUT_OF_SCOPE'), 'OUT\\_OF\\_SCOPE');
  assert.equal(notationToLatex('L_assoc_aux'), 'L\\_assoc\\_aux');
  assert.equal(notationToLatex('Q_ij,t'), 'Q_{ij,t}');
  assert.equal(notationToLatex('w_t'), 'w_{t}');
  assert.equal(notationToLatex('x_{t-1}'), 'x_{t-1}');
});

test('a snake_case schema name is not algebra', () => {
  // `same_entity` must not become "same" with the subscript "entity". The
  // base decides: an ordinary word names a field or an enum value, a
  // symbol-like base (short, Greek, a math function, all-caps) is algebra.
  const { looksLikeMath, isIdentifierToken } = loadTsModule('src/lib/math.ts');

  for (const identifier of [
    'same_entity',
    'verified_identity',
    'ess_fraction',
    'frame_id',
    'conflict_type',
    'same_entity(i,j)',
    'has_scope()',
    'require_frozen',
  ]) {
    assert.equal(isIdentifierToken(identifier), true, identifier);
    assert.equal(looksLikeMath(identifier), false, identifier);
  }

  // A name with two underscores is already excluded by the multi-word rule.
  assert.equal(looksLikeMath('unique_discrete_histories'), false);

  // Genuine algebra keeps its subscript reading.
  for (const formula of [
    'Q_ij',
    'Q_ij,t',
    'w_t',
    'p_θ',
    'L_assoc',
    'M_rem',
    'N_unused',
    'c_{i,e}',
    'w^(k)',
    'phi_g',
    'lambda_s',
    'logvar_u',
    'margin_m',
    'max_detections',
    'rho_mean',
    'log_likelihoods',
    'tau_conf',
    'sqrt_cov',
    'ESS_k',
  ]) {
    assert.equal(isIdentifierToken(formula), false, formula);
  }

  // A named metric is an identifier on its own, and algebra inside a formula.
  // `Brier_prior` alone names a baseline; `Brier_RHAN - Brier_prior` is an
  // expression, and the expression stays algebra.
  assert.equal(isIdentifierToken('Brier_prior'), true);
  assert.equal(looksLikeMath('Brier_prior'), false);
  assert.equal(looksLikeMath('ΔBrier = Brier_RHAN − Brier_prior'), true);
  // A spelled-out multi-underscore name stays a literal: it was never
  // algebra, and the identifier rule does not change that.
  assert.equal(looksLikeMath('delta_Brier = Brier_RHAN − Brier_prior'), false);

  // A whole formula is never an identifier, whatever its parts.
  assert.equal(isIdentifierToken('delta_Brier = Brier_RHAN − Brier_prior'), false);
});

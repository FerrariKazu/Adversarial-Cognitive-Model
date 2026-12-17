const GREEK: Record<string, string> = {
  α: "\\alpha", β: "\\beta", γ: "\\gamma", δ: "\\delta", ε: "\\epsilon", ζ: "\\zeta",
  η: "\\eta", θ: "\\theta", ι: "\\iota", κ: "\\kappa", λ: "\\lambda", μ: "\\mu",
  ν: "\\nu", ξ: "\\xi", π: "\\pi", ρ: "\\rho", σ: "\\sigma", τ: "\\tau",
  υ: "\\upsilon", φ: "\\phi", χ: "\\chi", ψ: "\\psi", ω: "\\omega",
  Γ: "\\Gamma", Δ: "\\Delta", Θ: "\\Theta", Λ: "\\Lambda", Ξ: "\\Xi",
  Π: "\\Pi", Σ: "\\Sigma", Υ: "\\Upsilon", Φ: "\\Phi", Ψ: "\\Psi", Ω: "\\Omega",
};

const OPERATORS: Record<string, string> = {
  "×": "\\times", "·": "\\cdot", "−": "-", "∞": "\\infty", "±": "\\pm",
  "∑": "\\sum", "∏": "\\prod", "≤": "\\le", "≥": "\\ge", "≠": "\\ne",
  "≈": "\\approx", "∈": "\\in", "∝": "\\propto", "→": "\\to", "↦": "\\mapsto",
  "⇒": "\\Rightarrow", "⇔": "\\iff", "∂": "\\partial", "∇": "\\nabla",
  "ℓ": "\\ell", "…": "\\ldots", "∀": "\\forall", "∃": "\\exists",
  "∅": "\\emptyset", "∧": "\\land", "∨": "\\lor", "¬": "\\neg",
  "≡": "\\equiv", "⊆": "\\subseteq", "⊂": "\\subset", "∪": "\\cup",
  "∩": "\\cap", "⊗": "\\otimes", "≪": "\\ll", "≫": "\\gg", "≜": "\\triangleq",
};

/** Combining marks that carry a mathematical accent. */
const COMBINING: Record<string, string> = {
  "\u0300": "\\grave", "\u0301": "\\acute", "\u0302": "\\hat", "\u0303": "\\tilde",
  "\u0304": "\\bar", "\u0306": "\\breve", "\u0307": "\\dot", "\u0308": "\\ddot",
  "\u030c": "\\check",
};

/** Decode the HTML entities that appear in blueprint source notation. */
function decodeEntities(text: string): string {
  return text.replace(/&(lt|gt|nbsp|quot|amp|hellip|times|minus|#39);/g, (match, name) => {
    switch (name) {
      case "lt": return "<";
      case "gt": return ">";
      case "nbsp": return " ";
      case "quot": return '"';
      case "amp": return "\\&";
      case "hellip": return "\\ldots";
      case "times": return "\\times";
      case "minus": return "-";
      case "#39": return "'";
      default: return match;
    }
  });
}

const SUPERSCRIPT_DIGITS: Record<string, string> = {
  "⁰": "^{0}", "¹": "^{1}", "²": "^{2}", "³": "^{3}", "⁴": "^{4}",
  "⁵": "^{5}", "⁶": "^{6}", "⁷": "^{7}", "⁸": "^{8}", "⁹": "^{9}",
};

/**
 * Replace a symbol with a LaTeX command. A control word must be terminated,
 * otherwise "Δt" becomes the undefined command "\Deltat". The separator is
 * added only when the next character is a letter, so "\phi_{g}" keeps its
 * subscript attached to the symbol.
 */
function replaceWithCommand(text: string, symbol: string, command: string): string {
  if (!text.includes(symbol)) return text;
  let out = "";
  let index = 0;
  for (;;) {
    const at = text.indexOf(symbol, index);
    if (at < 0) break;
    out += text.slice(index, at);
    const next = text[at + symbol.length];
    out += next && /[A-Za-z]/.test(next) ? `${command} ` : command;
    index = at + symbol.length;
  }
  return out + text.slice(index);
}

const ORDINARY_SNAKE_PREFIX = /^(?:raw|schema|belief|model|calibration|ontology|producer|encoder|acquisition|entity|detection|evidence|measurement|posterior|prior|canonical|smoothed|normalized|candidate|updated|lag|retained|rejuvenated|world|dependency|version|manifest|source|frame|object|sequence|dataset|annotation|assignment|association|particle|checkpoint|factor|relation|scene|sensor|session|policy|runtime|config|status|error|result|query|holdout|comparator|category|ground|evaluation|training|validation|test|input|output|metadata|resource|decision|action|event|state|trace|hash|artifact|content|payload|image|mask|box|class|color|visibility|geometry|objectness|acquisition|schema)_/i;

/**
 * Lowercase words that are legitimate inside a formula. Any other lowercase
 * word of three or more letters is treated as prose, which keeps fragments
 * such as "1000 T=1 cases, 200 T=2 cases" out of the math renderer.
 */
const MATH_WORDS = new Set([
  "exp", "log", "ln", "sin", "cos", "tan", "sqrt", "diag", "tr", "det", "inv",
  "var", "cov", "max", "min", "argmin", "argmax", "sum", "prod", "softmax",
  "sigmoid", "logsumexp", "logit", "id", "dim", "rank", "norm", "sup", "inf",
  "abs", "mod", "rem", "hat", "bar", "tilde", "vec", "mat", "sym", "null",
  "none", "true", "false",
]);

function hasProseWord(text: string): boolean {
  for (const word of text.match(/[a-z]{3,}/g) ?? []) {
    if (!MATH_WORDS.has(word)) return true;
  }
  return false;
}

/**
 * Greek letters spelled out. `phi_g` and `Lambda_g` are algebra; `same_entity`
 * is a field name. The distinction is the base, not the underscore.
 */
const GREEK_NAMES = new Set([
  "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota",
  "kappa", "lambda", "mu", "nu", "xi", "omicron", "rho", "sigma", "tau",
  "upsilon", "phi", "chi", "psi", "omega", "varepsilon", "vartheta",
]);

/**
 * A plain `word_word` name, optionally with an argument list: `same_entity`,
 * `verified_identity`, `same_entity(i,j)`.
 */
const IDENTIFIER_TOKEN = /^([A-Za-z][A-Za-z0-9]*)_([A-Za-z0-9]+)(\([^()]*\))?$/;

/**
 * True when a token is a schema field, an enum value, or a function name
 * rather than algebra.
 *
 * The test is the base. A symbol-like base (`Q`, `λ`, `log`, `ESS`, `rho`)
 * keeps the subscript reading; an ordinary English word does not. Without
 * this, `same_entity` renders as "same" with the subscript "entity", which
 * changes the meaning of a field name and breaks the reading order.
 *
 * A one-character suffix is always algebra (`w_t`, `logvar_u`, `margin_m`).
 */
export function isIdentifierToken(value: string): boolean {
  const text = value.trim();
  const match = IDENTIFIER_TOKEN.exec(text);
  if (!match) return false;
  const [, base, suffix] = match;
  if (suffix.length < 2) return false;
  if (base.length <= 2) return false;
  if (GREEK_NAMES.has(base.toLowerCase())) return false;
  if (MATH_WORDS.has(base.toLowerCase())) return false;
  if (/^[A-Z]{2,}$/.test(base)) return false;
  if (/[Α-Ωα-ω]/.test(base)) return false;
  if (/\d/.test(base)) return false;
  return true;
}

/** True when the braces in the text are balanced. */
export function hasBalancedBraces(text: string): boolean {
  let depth = 0;
  for (const character of text) {
    if (character === "{") depth += 1;
    else if (character === "}") {
      depth -= 1;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

/** A path-like token: a relative path, an absolute path, or a known file name. */
function looksLikePath(text: string): boolean {
  if (/(^|[\s(=])\.{0,2}\//.test(text)) return true;
  if (/\.[A-Za-z0-9]{1,6}\b/.test(text) && /[\/\\]/.test(text)) return true;
  return /\.(?:md|json|py|tsx?|cjs|html|sha256|xml|ya?ml|yaml|txt|csv)\b/i.test(text);
}

export function looksLikeMath(value: string): boolean {
  const text = value.trim();
  if (!text || text.length > 240 || /[\\`]/.test(text)) return false;
  if (looksLikePath(text)) return false;
  if (ORDINARY_SNAKE_PREFIX.test(text)) return false;
  if (/^(?:raw_frames|log_weight_inc|factors_>tau)\b/i.test(text)) return false;
  // Unbalanced braces mean the text is a schema fragment, not a formula.
  // Subscripting it would produce invalid LaTeX (end_{ns}}).
  if (/[{}]/.test(text) && !hasBalancedBraces(text)) return false;
  const wordCount = text.split(/\s+/).length;
  const hasEquationOperator = /(?:=|<=|>=|<|>|≤|≥|≠|≈|∈|∝|→|\^)/.test(text);
  if (wordCount > 36 || (wordCount > 14 && !hasEquationOperator)) return false;

  const underscoreCount = (text.match(/_/g) ?? []).length;
  // Greek letters are an unambiguous math marker.
  if (/[Α-Ωα-ωφπλρτΓΣΔξℓθμσαβκχΩε]/.test(text)) return true;
  // Braced subscripts, e.g. c_{i,e} or p_{i,j,k}.
  if (/_\{/.test(text)) return true;
  // Explicit superscript notation, e.g. H^T or w^(k).
  if (/\^(?:\([^)]+\)|[A-Za-z0-9]+)/.test(text)) return true;
  // A multi-word snake_case identifier (OUT_OF_SCOPE, L_assoc_aux) is an enum
  // literal or a schema field, not a formula. Subscripting every underscore
  // would also produce a KaTeX double-subscript error.
  if (underscoreCount >= 2) return false;
  // A plain `word_word` name whose base is an ordinary word is a schema
  // field, an enum value, or a function name — not algebra. `same_entity`
  // must not become "same" with the subscript "entity".
  if (isIdentifierToken(text)) return false;
  // A single subscript, e.g. Q_ij or w_t.
  if (/^(?:[A-Za-z][A-Za-z0-9]*|[a-z])_/.test(text) && /_(?:\{|[A-Za-z0-9])/.test(text)) return true;
  if (hasEquationOperator && /[A-Za-zΑ-Ωα-ω]/.test(text)) {
    if (hasProseWord(text)) return false;
    if (wordCount > 12) return false;
    return true;
  }
  return false;
}

export function notationToLatex(value: string): string {
  let out = decodeEntities(value.trim());
  if (!out) return out;

  // Multi-word identifiers stay literal. Subscripting every underscore would
  // produce a KaTeX double-subscript error (OUT_OF_SCOPE -> OUT_{OF}_{SCOPE}).
  const literals: string[] = [];
  out = out.replace(/([A-Za-z][A-Za-z0-9]*)((?:_[A-Za-z0-9]+){2,})/g, (_match, base, rest) => {
    const words = rest.split("_").filter(Boolean);
    literals.push(`${base}\\_${words.join("\\_")}`);
    return `\u0000LIT${literals.length - 1}\u0000`;
  });

  // Accents written as a base letter plus a combining mark, e.g. "Δ̂".
  out = out.replace(/([\u0391-\u03C9A-Za-z0-9])([\u0300-\u036f])/g, (_match, base, mark) => {
    const command = COMBINING[mark];
    return command ? `${command}{${base}}` : `${base}${mark}`;
  });

  for (const [digit, command] of Object.entries(SUPERSCRIPT_DIGITS)) out = out.split(digit).join(command);

  out = out.replace(/logsumexp/gi, "LOGSUMEXPPLACEHOLDER");
  for (const [symbol, command] of Object.entries(GREEK)) out = replaceWithCommand(out, symbol, command);
  for (const [symbol, command] of Object.entries(OPERATORS)) out = replaceWithCommand(out, symbol, command);

  out = out.replace(/\^\(([^)]+)\)/g, "^{($1)}");
  out = out.replace(/\^([A-Za-z0-9]+)/g, "^{$1}");
  // A comma only continues the subscript when the next part has no subscript
  // of its own: Q_ij,t -> Q_{ij,t}, but M_rem,N_unused -> M_{rem},N_{unused}.
  out = out.replace(/_([A-Za-z0-9]+(?:,(?![A-Za-z0-9]+_)[A-Za-z0-9]+)*)/g, "_{$1}");
  out = replaceWithCommand(out, ">=", "\\ge");
  out = replaceWithCommand(out, "<=", "\\le");
  out = replaceWithCommand(out, "!=", "\\ne");

  // KaTeX has no \diag, \tr, \argmin or \argmax; use named operators.
  out = out.replace(/\b(diag|blockdiag|tr)\b/g, "\\operatorname{$1}");
  out = out.replace(/\b(argmin|argmax)\b/g, "\\operatorname*{$1}");
  out = out.replace(/\b(log|exp|max|min|det|dim|ker|deg|gcd|hom|lg|ln|pr|sec|sin|sinh|sup|tan|tanh)\b/g, "\\$1");
  out = out.replace(/\b(KL|ESS|NLL|BCE|ECE)\b/g, "\\mathrm{$1}");
  out = out.replace(/LOGSUMEXPPLACEHOLDER/g, "\\operatorname{logsumexp}");
  out = out.replace(/%/g, "\\%");
  out = out.replace(/\u0000LIT(\d+)\u0000/g, (_match, slot) => literals[Number(slot)]);
  return out;
}

export function humanizeIdentifier(value: string): string {
  return value
    .replace(/_>/g, " after ")
    .replace(/\[t\]/g, " at epoch t")
    .replace(/\[k\]/g, " for particle k")
    .replace(/_/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

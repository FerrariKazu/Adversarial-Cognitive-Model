"""Enumerate every underscore token in the blueprint corpus, grouped by base.

Used to decide which `base_suffix` tokens are algebra and which are schema
identifiers, before changing the math detector.
"""
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/home/ferrarikazu/Adversarial Cognitive Model/RHAN-ATLAS")
OUT = ROOT / "rhan-system-architecture-specification" / "src" / "lib" / "generated-docs.ts"

TOKEN = re.compile(r"\b([A-Za-zΑ-Ωα-ω][A-Za-z0-9Α-Ωα-ω]*)_([A-Za-z0-9{}(),.\-+~|−/]*)\b")

text = OUT.read_text(encoding="utf-8")
bases = Counter()
samples = {}
for match in TOKEN.finditer(text):
    base, suffix = match.group(1), match.group(2)
    bases[base] += 1
    samples.setdefault(base, suffix)

MATH_WORDS = {
    "exp", "log", "ln", "sin", "cos", "tan", "sqrt", "diag", "tr", "det", "inv",
    "var", "cov", "max", "min", "argmin", "argmax", "sum", "prod", "softmax",
    "sigmoid", "logsumexp", "logit", "id", "dim", "rank", "norm", "sup", "inf",
    "abs", "mod", "rem", "hat", "bar", "tilde", "vec", "mat", "sym", "null",
    "none", "true", "false",
}
GREEK_CHARS = set("αβγδεζηθικλμνξορστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")
GREEK_NAMES = {
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota",
    "kappa", "lambda", "mu", "nu", "xi", "omicron", "rho", "sigma", "tau",
    "upsilon", "phi", "chi", "psi", "omega", "varepsilon", "vartheta",
}


def is_symbol_like(base: str, suffix: str) -> bool:
    """True when `base_suffix` reads as algebra rather than a snake_case name."""
    if suffix.startswith("{"):
        return True  # a braced subscript is explicit algebra
    if len(base) <= 2:
        return True
    if base.lower() in MATH_WORDS:
        return True
    if base.lower() in GREEK_NAMES:
        return True
    if any(character in GREEK_CHARS for character in base):
        return True
    if len(base) > 1 and base.isupper():
        return True
    if any(character.isdigit() for character in base):
        return True
    return False


identifiers = []
for base, count in sorted(bases.items()):
    suffix = samples[base]
    if not is_symbol_like(base, suffix):
        identifiers.append((base, suffix, count))

print(f"distinct bases: {len(bases)}")
print(f"bases that would stop being algebra: {len(identifiers)}\n")
for base, suffix, count in sorted(identifiers, key=lambda row: -row[2]):
    print(f"  {base}_{suffix:<30} x{count}")

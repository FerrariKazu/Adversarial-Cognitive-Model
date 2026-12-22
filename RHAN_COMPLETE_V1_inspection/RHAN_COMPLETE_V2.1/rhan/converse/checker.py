"""Deterministic, heuristic grounding checker for conversation replies (NO language model)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .facts import Facts

CAVEAT_TEMPLATE = (
    "Confidence values are UNVALIDATED unless a calibration certificate is attached; "
    "this build ships none."
)

MAX_REPLY_CHARS = 1200

# Fixed schema / glossary tokens that are NOT class claims.
_GLOSSARY = {
    "request_evidence", "accept", "retain", "revise", "abstain",
    "n_eff", "tau_accept", "ledger", "ledger_head", "ledger_count",
    "top_class", "accepted_class", "abstain_reasons", "contradiction_views",
    "unfamiliar_views", "unfamiliar_part", "views_taken", "class_names",
    "reliability", "unvalidated", "validated", "observed", "predicted",
    "inferred", "p_top", "log_margin", "evidence_ids", "belief_hash",
    "source_doc", "preregistration_status", "scope", "development",
    "decision", "belief", "spent", "budget", "reasons", "view", "views",
    "top", "classes", "replay", "rhan", "ok", "nan", "none", "true", "false",
    "never", "always", "total", "class", "part", "parts", "ledger_head",
    "views_taken", "n_eff", "p_top", "reliability", "scope",
}

# Common capitalised sentence starters and ordinary words: not class claims.
_COMMON_CAPITALISED = {
    "the", "this", "that", "these", "those", "it", "its", "there", "here",
    "a", "an", "if", "in", "when", "for", "no", "yes", "i", "you", "we",
    "they", "he", "she", "but", "and", "or", "so", "as", "at", "by", "on",
    "of", "to", "from", "with", "look", "based", "according", "however",
    "note", "answer", "question", "system", "decision", "top", "belief",
    "views", "view", "evidence", "confidence", "reliability", "scope",
    "accepted", "reason", "reasons", "class", "classes", "unvalidated",
    "ledger", "part", "parts", "unknown", "more", "less", "next", "final",
    "result", "results", "the", "this", "so", "because", "also", "only",
    "not", "all", "some", "any", "each", "every", "both", "one", "two",
    "first", "second", "last", "current", "following", "summary", "in short",
    "unsure", "certain", "sure", "likely", "unlikely", "possible", "impossible",
    "unclear", "clear", "correct", "wrong", "valid", "invalid", "same", "different",
    "reliable", "unreliable", "high", "low", "empty", "full", "ready", "done",
    "good", "bad", "real", "fake", "observed", "predicted", "inferred",
}

# Known-class object claims: 'is a/the X', 'looks like X', 'accepted X', 'identified X'.
_OBJECT_CLASS_REF_RE = re.compile(
    r"\b(?:"
    r"looks\s+like(?:\s+(?:a|an|the))?"
    r"|identified(?:\s+as)?(?:\s+(?:a|an|the))?"
    r"|accepted(?:\s+as)?(?:\s+(?:a|an|the))?"
    r"|it\s+is(?:\s+(?:a|an|the))?"
    r"|is\s+(?:a|an|the)"
    r")\s+([A-Za-z][A-Za-z0-9_-]*)\b",
    re.IGNORECASE,
)

_CLASS_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")

_DECISION_SYNONYMS = {
    "ACCEPT": {"accept", "accepts", "accepted", "approve", "approved", "pass", "passed", "ok"},
    "RETAIN": {"retain", "retains", "retained", "keep", "kept"},
    "REVISE": {"revise", "revises", "revised", "re-inspect", "reinspect", "recheck"},
    "REQUEST_EVIDENCE": {"request evidence", "requests evidence", "requested evidence",
                         "request more evidence", "requests more evidence", "requested more evidence",
                         "more views", "take another view", "need more data", "request_evidence"},
    "ABSTAIN": {"abstain", "abstains", "abstained", "uncertain", "hand to a human", "cannot decide"},
}

# Subject + decision verb claims such as 'The system abstains because it is unsure.'
_DECISION_VERB_CLAIM_RE = re.compile(
    r"\b(?:the\s+)?(?:system|model|assistant|rhan|it|this)\s+(?:currently\s+|now\s+)?"
    r"(abstain(?:s|ed)?|accept(?:s|ed)?|retain(?:s|ed)?|revise(?:s|d)?|"
    r"request(?:s|ed)?(?:\s+(?:more\s+)?evidence)?|request_evidence)\b",
    re.IGNORECASE,
)

# Lower-case object noun claims after 'is a / is the / looks like / it is'.
_OBJECT_NOUN_CLAIM_RE = re.compile(
    r"\b(?:looks\s+like(?:\s+(?:a|an|the))?|it\s+is(?:\s+(?:a|an|the))?|is\s+(?:a|an|the))\s+"
    r"([A-Za-z][A-Za-z0-9_-]*)\b",
    re.IGNORECASE,
)

_CERTAINTY_RE = re.compile(
    r"\b(definitely|certainly|guaranteed|always|surely|undoubtedly)\b|100%",
    re.IGNORECASE,
)

_DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩０１２３４５６７８９",
    "01234567890123456789",
)


def _normalise_digits(text: str) -> str:
    return text.translate(_DIGIT_MAP)


def _extract_numbers(text: str) -> List[str]:
    norm = _normalise_digits(text)
    # Allow a trailing sentence period, but not digits attached to words or another decimal.
    return re.findall(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w]|\.\d)", norm)


def _decimals(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def _fact_values(facts: Facts) -> List[float]:
    vals: List[float] = [
        float(facts.n_eff), float(facts.spent), float(facts.views_taken),
        float(facts.ledger_count),
    ]
    if facts.budget is not None:
        vals.append(float(facts.budget))
    for v in facts.belief.values():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        vals.append(fv)
        vals.append(fv * 100.0)
    for i in list(facts.contradiction_views) + list(facts.unfamiliar_views):
        vals.append(float(i))
    return vals


def _number_allowed(raw_num: str, values: List[float]) -> bool:
    try:
        f = float(raw_num)
    except ValueError:
        return False
    d = _decimals(raw_num)
    for v in values:
        if abs(v - f) < 1e-9:
            return True
        try:
            if round(v, d) == round(f, d):
                return True
        except (TypeError, ValueError):
            continue
    return False


def _allow_tokens(facts: Facts) -> set:
    allowed = {str(c).casefold() for c in facts.class_names}
    allowed |= _GLOSSARY
    return allowed


def _class_claims(raw: str) -> List[str]:
    """Only capitalised or quoted tokens that match the class-name pattern."""
    claims: List[str] = []
    # Quoted / backticked single tokens
    for m in re.finditer(r"[`'\"]([^`'\"]+)[`'\"]", raw):
        tok = m.group(1).strip()
        if _CLASS_TOKEN_RE.match(tok):
            claims.append(tok)
    # Capitalised tokens
    for m in _WORD_RE.finditer(raw):
        tok = m.group(0)
        if tok[0].isupper() and len(tok) > 1:
            claims.append(tok)
    return claims


def _explicit_decision_claims(raw: str) -> List[str]:
    """Capture whole decision claims such as 'the decision is ACCEPT'."""
    claims: List[str] = []
    # decision is X / decision: X / final decision = X
    for m in re.finditer(
        r"\b(?:the\s+)?(?:final\s+)?decision\s*(?:is|was|=|:)\s*([A-Za-z_]+(?:\s+[A-Za-z_]+){0,3})",
        raw, re.IGNORECASE,
    ):
        seg = m.group(1).strip().lower()
        seg = re.sub(r"^(?:to|a|an)\s+", "", seg)
        claims.append(seg)
    # "the decision is not to accept" style: treat as containing decision phrase
    for m in re.finditer(r"\b(?:outcome|verdict)\s*(?:is|was|=|:)\s*([A-Za-z_]+(?:\s+[A-Za-z_]+){0,3})",
                         raw, re.IGNORECASE):
        claims.append(m.group(1).strip().lower())
    for m in _DECISION_VERB_CLAIM_RE.finditer(raw):
        claims.append(m.group(1).strip().lower())
    return claims


def _object_noun_claims(raw: str) -> List[str]:
    return [m.group(1) for m in _OBJECT_NOUN_CLAIM_RE.finditer(raw)]


def _claim_matches_decision(seg: str, decision: str) -> bool:
    syns = _DECISION_SYNONYMS.get(decision, {decision.lower(), decision.lower().replace("_", " ")})
    flat = seg.lower().replace("_", " ")
    for syn in syns:
        s = syn.lower().replace("_", " ")
        if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", flat):
            return True
    return False


def _any_other_decision(seg: str, actual: str) -> bool:
    for dec in _DECISION_SYNONYMS:
        if dec == actual:
            continue
        if _claim_matches_decision(seg, dec):
            return True
    return False



_IRREGULAR_PLURALS = {
    "child": "children", "person": "people", "man": "men", "woman": "women",
    "mouse": "mice", "goose": "geese", "tooth": "teeth", "foot": "feet",
    "leaf": "leaves", "knife": "knives", "wife": "wives", "life": "lives",
    "half": "halves", "self": "selves", "calf": "calves", "thief": "thieves",
}
_IRREGULAR_SINGULARS = {v: k for k, v in _IRREGULAR_PLURALS.items()}


def _plural_forms(word: str) -> set:
    """Simple plural forms for a (lower-case) class name."""
    forms = {word + "s", word + "es"}
    if word in _IRREGULAR_PLURALS:
        forms.add(_IRREGULAR_PLURALS[word])
    return forms


def _known_class_variants(facts: Facts) -> dict:
    """Map lower-case singular/plural word forms to their class name."""
    variants: dict = {}
    for c in facts.class_names:
        base = str(c).casefold()
        variants[base] = base
        for form in _plural_forms(base):
            variants[form] = base
        # Also accept an irregular singular if the class itself is plural.
        if base in _IRREGULAR_SINGULARS:
            variants[_IRREGULAR_SINGULARS[base]] = base
    return variants


def _in_negated_context(text: str, start: int, end: int) -> bool:
    """Heuristic: is this mention in a negated or alternative context?"""
    before = text[max(0, start - 24):start]
    after = text[end:end + 24]
    if re.search(r"(?:not|rather than|instead of|other than|except|nor|no)\s+(?:a|an|the)?\s*$",
                 before, re.IGNORECASE):
        return True
    if re.search(r"^\s*(?:is|are|was|were)?\s*not\b", after, re.IGNORECASE):
        return True
    return False



@dataclass
class CheckResult:
    ok: bool
    violations: List[str] = field(default_factory=list)


def check_reply(text: str, facts: Facts) -> CheckResult:
    violations: List[str] = []
    raw = text or ""
    norm_text = _normalise_digits(raw)

    # output caps
    if not raw.strip():
        violations.append("empty reply")
    if len(raw) > MAX_REPLY_CHARS:
        violations.append("too long")
    if re.search(r"https?://", raw, re.IGNORECASE):
        violations.append("contains url")
    if re.search(r"\[[^\]]*\]\([^)]*\)", raw):
        violations.append("contains markdown link")
    if "```" in raw:
        violations.append("contains code block")

    # decision consistency: only explicit decision claims are checked, as a whole.
    for seg in _explicit_decision_claims(raw):
        if _any_other_decision(seg, facts.decision):
            violations.append("wrong decision")
            break

    # certainty wording (word boundaries; 100% handled separately)
    if facts.decision != "ACCEPT":
        if _CERTAINTY_RE.search(raw):
            violations.append("overconfident wording")

    # unsupported calibrated/certified claims
    if re.search(r"\bcalibrated\b|\bcertified\b", raw, re.IGNORECASE):
        rel = str(facts.reliability).lower()
        prereg = str(facts.preregistration_status).lower()
        if "calibrat" not in rel and "certif" not in rel and "certif" not in prereg:
            violations.append("unsupported calibration claim")

    # numbers: allow a number if it equals a fact value rounded to the same decimals
    nums = _extract_numbers(norm_text)
    values = _fact_values(facts)
    for n in nums:
        if not _number_allowed(n, values):
            violations.append("invented number: %s" % n)

    # class/part names
    allowed = _allow_tokens(facts)
    flagged_class_claims = set()
    for cand in _class_claims(raw) + _object_noun_claims(raw):
        cf = cand.casefold()
        if cf in flagged_class_claims:
            continue
        if cf in allowed or cf in _COMMON_CAPITALISED:
            continue
        if re.fullmatch(r"-?\d+(?:\.\d+)?", cand):
            continue
        flagged_class_claims.add(cf)
        violations.append("unknown class/part name: %s" % cand)

    # known class named as the object must equal the accepted class (candidates are allowed
    # only when the decision withholds; negated alternatives such as 'not the banana' are not claims)
    known_classes = {str(c).casefold() for c in facts.class_names}
    if known_classes:
        accepted = (str(facts.accepted_class).casefold()
                    if facts.accepted_class is not None else None)
        top = str(facts.top_class).casefold()
        allowed_classes = {x for x in (top, accepted) if x}
        allow_candidates = str(facts.decision).upper() in ("ABSTAIN", "REQUEST_EVIDENCE")
        flagged_wrong = set()
        # A mention of any known class (singular or plural) other than the top or accepted
        # class is a violation unless it is a candidate in a withhold decision or sits in a
        # clearly negated/alternative context.
        if not allow_candidates:
            variants = _known_class_variants(facts)
            for m in re.finditer(r"[A-Za-z][A-Za-z0-9_-]*", raw):
                word = m.group(0)
                cls = variants.get(word.casefold())
                if cls is None or cls in allowed_classes or cls in flagged_wrong:
                    continue
                if _in_negated_context(raw, m.start(), m.end()):
                    continue
                flagged_wrong.add(cls)
                violations.append("wrong class: %s" % word)
        for m in _OBJECT_CLASS_REF_RE.finditer(raw):
            tok = m.group(1)
            cf = tok.casefold()
            if cf not in known_classes:
                continue
            # In withhold decisions candidate names may be discussed, but an assertive
            # identity claim ('it is a X') of a wrong known class is still a wrong claim.
            if allow_candidates and "it" not in m.group(0).lower():
                continue
            if accepted is None or cf != accepted:
                if cf not in flagged_wrong:
                    flagged_wrong.add(cf)
                    violations.append("wrong class: %s" % tok)

    # NOTE: the UNVALIDATED caveat is appended deterministically by the session.
    # The checker only judges the model's own sentences.
    return CheckResult(ok=(len(violations) == 0), violations=violations)

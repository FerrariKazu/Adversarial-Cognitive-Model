"""Reproduce the portal's Markdown preprocessor offline and report injected math."""
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "../../14_VALIDATION/ACCEPTANCE_MATRIX.md")
source = SRC.read_text(encoding="utf-8")


def looks_like_math(value):
    text = value.strip()
    if not text or len(text) > 240 or re.search(r"[\\`]", text):
        return False
    if "/" in text or re.search(r"\.(?:md|json|py|tsx?|cjs|html|sha256|xml|ya?ml)\b", text, re.I):
        return False
    if re.match(r"^[a-z][a-z0-9]*_[a-z0-9_]*$", text):
        return False
    if re.match(r"^(?:raw_frames|log_weight_inc|factors_>tau)\b", text, re.I):
        return False
    word_count = len(text.split())
    has_eq = bool(re.search(r"(?:=|<=|>=|<|>|≤|≥|≠|≈|∈|∝|→|\^)", text))
    if word_count > 36 or (word_count > 14 and not has_eq):
        return False
    if re.search(r"[Α-Ωα-ωφπλρτΓΣΔξℓθμσαβκχΩε]", text):
        return True
    if re.search(r"\^|_\{|_(?:\{?[A-Za-z0-9]+(?:,[A-Za-z0-9]+)*\}?)", text):
        if re.match(r"^(?:[A-Z][A-Za-z0-9]*|[a-z])_", text):
            return True
    if has_eq and re.search(r"[A-Za-zΑ-Ωα-ω]", text):
        return True
    return False


def notation_to_latex(value):
    return value


def mathify_bare_notation(src):
    with_display = "\n".join(
        (lambda t: f"$$\n{notation_to_latex(t)}\n$$" if (
            t and not re.match(r"^[#|\-*>`]", t) and re.search(r"[=<>^]", t) and looks_like_math(t)
        ) else line)(line.strip())
        for line in src.split("\n")
    )
    out_lines = []
    for line in with_display.split("\n"):
        if re.match(r"^\s*\|", line):
            out_lines.append(line)
            continue
        pieces = re.split(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$)", line)
        rebuilt = []
        for index, part in enumerate(pieces):
            if index % 2 == 1:
                rebuilt.append(part)
                continue
            rebuilt.append(re.sub(
                r"(?<![A-Za-z0-9_/.-])([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_{},.]+)(?![A-Za-z0-9_/.-])",
                lambda m: f"${notation_to_latex(m.group(1))}$" if looks_like_math(m.group(1)) else m.group(1),
                part,
            ))
        out_lines.append("".join(rebuilt))
    return "\n".join(out_lines)


def preprocess(src):
    fence_parts = re.split(r"(```[\s\S]*?```)", src)
    result = []
    for idx, part in enumerate(fence_parts):
        if idx % 2 == 1:
            result.append(part)
            continue
        is_table_row = bool(re.match(r"^\s*\|", part))
        inline_parts = re.split(r"(`[^`\n]+`)", part)
        rebuilt = []
        for j, seg in enumerate(inline_parts):
            if j % 2 == 1 or is_table_row:
                rebuilt.append(seg)
                continue
            out = re.sub(r"\\\[([\s\S]*?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", seg)
            out = re.sub(r"\\\(([\s\S]*?)\\\)", lambda m: f"${m.group(1).strip()}$", out)
            rebuilt.append(mathify_bare_notation(out))
        result.append("".join(rebuilt))
    return "".join(result)


prepared = preprocess(source)
print("fence chunk count:", len(re.split(r"(```[\s\S]*?```)", source)))
print("backtick count:", source.count("`"))
for i, line in enumerate(prepared.split("\n"), 1):
    if "$" in line and "| G5 |" not in line:
        print(f"{i:4d} INJECTED: {line[:220]}")
print("---- lines containing '| G5 |' ----")
for i, line in enumerate(prepared.split("\n"), 1):
    if "| G5 |" in line:
        print(f"{i:4d}: {line[:400]}")

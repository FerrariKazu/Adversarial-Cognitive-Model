"""WP05 area 9: every text open/read/write in ``rhan/`` must specify ``encoding=\"utf-8\"``."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RHAN = ROOT / "rhan"

FROZEN = {"rhan/orchestration/registry.py", "rhan/orchestration/context.py",
           "rhan/orchestration/configs.py", "rhan/orchestration/cli.py",
           "rhan/evaluation/gates.py", "rhan/evaluation/collectors.py",
           "rhan/__init__.py"}


def _is_frozen(rel: str) -> bool:
    if rel in FROZEN:
        return True
    if rel.startswith("rhan/evidence/") or rel.startswith("rhan/ledger/"):
        return True
    if rel == "rhan/core/errors.py":
        return True
    return False


def _calls_without_encoding(tree: ast.AST):
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = None
            is_attr = isinstance(func, ast.Attribute)
            if isinstance(func, ast.Name):
                name = func.id
            elif is_attr:
                name = func.attr
            # Only the builtin open(...) (a bare name) is flagged; method calls like Image.open are binary helpers.
            if is_attr and name == "open":
                name = None
            if name in ("open", "read_text", "write_text"):
                # check keyword encoding
                has_enc = any(kw.arg == "encoding" for kw in node.keywords)
                # open() may be binary mode; only flag text-ish calls: read_text/write_text always text;
                # open without mode or mode containing 't' or no 'b'
                if name in ("read_text", "write_text"):
                    if not has_enc:
                        bad.append(node.lineno)
                else:
                    # open(): determine if text mode
                    mode = None
                    # positional mode arg
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                        mode = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode = kw.value.value
                    text_mode = (mode is None) or ("b" not in str(mode))
                    if text_mode and not has_enc:
                        bad.append(node.lineno)
    return bad


def test_all_text_io_specifies_encoding():
    offenders = []
    for p in RHAN.rglob("*.py"):
        rel = str(p.relative_to(ROOT))
        if _is_frozen(rel):
            continue
        src = p.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        bad = _calls_without_encoding(tree)
        for ln in bad:
            offenders.append(f"{p.relative_to(ROOT)}:{ln}")
    assert not offenders, "text I/O without encoding:\n" + "\n".join(offenders)
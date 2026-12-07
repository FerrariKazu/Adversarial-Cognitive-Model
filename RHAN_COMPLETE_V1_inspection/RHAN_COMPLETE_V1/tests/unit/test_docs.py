"""The documentation tells the truth about the code it describes: every command it shows exists with exactly those flags, every link and file it names exists, and every blocker, decision and
gate id it cites is real.  (It cannot check that the *prose* is right; it checks everything that can be checked mechanically, because that is what rots first.)"""
from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from rhan.evaluation.blockers import BLOCKERS
from rhan.evaluation.gates import default_gate_specs
from rhan.orchestration.cli import build_parser

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", ROOT / "kaggle" / "README.md", ROOT / "configs" / "README.md", ROOT / "BLOCKERS.md", *sorted((ROOT / "docs").glob("*.md"))]
CLI = "rhan.orchestration.cli"


def text_of(p):
    return p.read_text(encoding="utf-8")


def exact_flags(command):
    sp = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    return {s for a in sp.choices[command]._actions for s in a.option_strings if s.startswith("--")}


HELP = {}


def script_flags(script, sub=None):
    key = (script, sub)
    if key not in HELP:
        r = subprocess.run([sys.executable, str(ROOT / script), *([sub] if sub else []), "--help"], capture_output=True, text=True, timeout=120, cwd="/")
        assert r.returncode == 0, (script, sub, r.stderr[-300:])
        HELP[key] = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", r.stdout))
    return HELP[key]


def bash_commands(doc):
    for block in re.findall(r"```bash\n(.*?)```", text_of(doc), re.S):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            line = line.strip()
            if re.match(r"python (-m rhan\.|[\w/]+\.py)", line):                                # not `python -m venv` and the like
                yield line


def check_command(doc, line):
    toks = shlex.split(re.sub(r"<[^>]+>", "x", line), comments=True)
    if toks[1:3] == ["-m", CLI]:
        cmd, args = toks[3], toks[4:]
        flags = {t for t in args if t.startswith("--")}
        assert flags <= exact_flags(cmd), (doc.name, line, sorted(flags - exact_flags(cmd)))
        build_parser().parse_args([cmd, *args])
        return
    script = toks[1]
    assert (ROOT / script).is_file(), (doc.name, line)
    rest = toks[2:]
    sub = rest[0] if rest and not rest[0].startswith("-") and script in ("kaggle/session_manager.py", "kaggle/checkpoint_manager.py") else None
    flags = {t for t in rest if t.startswith("--")}
    assert flags <= script_flags(script, sub), (doc.name, line, sorted(flags - script_flags(script, sub)))


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_python_command_in_a_bash_block_is_real(doc):
    for line in bash_commands(doc):
        check_command(doc, line)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_inline_rhan_commands_use_real_subcommands_and_flags(doc):
    for span in re.findall(r"`((?:rhan|python -m rhan\.orchestration\.cli) [^`]+)`", text_of(doc)):
        toks = span.replace("python -m rhan.orchestration.cli", "rhan").split()
        if len(toks) < 2 or toks[1].startswith("-") or toks[1].startswith("<"):
            continue
        cmd = toks[1]
        sp = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
        if cmd not in sp.choices:                                                            # prose such as `rhan export bundle`, or the package name
            continue
        flags = {t for t in toks[2:] if t.startswith("--")}
        assert flags <= exact_flags(cmd), (doc.name, span, sorted(flags - exact_flags(cmd)))


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_relative_links_and_named_files_exist(doc):
    t = text_of(doc)
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", t):
        if re.match(r"[a-z]+://|mailto:", target):
            continue
        assert (doc.parent / target).exists(), (doc.name, "broken link", target)
    for path in re.findall(r"`((?:rhan|configs|scripts|examples|notebooks|kaggle|tests|docs|requirements)/[\w./-]+\.(?:py|yaml|md|ipynb|txt))`", t):
        assert (ROOT / path).exists(), (doc.name, "named file does not exist", path)


def test_cited_blockers_decisions_and_gates_exist():
    decisions = text_of(ROOT / "IMPLEMENTATION_DECISIONS.md")
    gates = set(default_gate_specs())
    for doc in DOCS:
        t = text_of(doc)
        for b in set(re.findall(r"\bB-\d{3}\b", t)):
            assert b in BLOCKERS, (doc.name, "unknown blocker", b)
        for d in set(re.findall(r"\bD-\d{3}\b", t)):
            assert re.search(rf"(^|\n)(## )?{d}\b", decisions), (doc.name, "unknown decision", d)
        for g in set(re.findall(r"\bG\d{1,2}\b", t)):
            assert g in gates, (doc.name, "unknown gate", g)


def test_the_readme_statuses_do_not_overclaim():
    from pipeline_support import _VALIDATION_WORDS
    neg = re.compile(r"\b(no|not|nothing|never|none|without|cannot|neither|un\w+|empty)\b", re.I)
    for doc in (ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md"):
        for line in text_of(doc).splitlines():
            for m in _VALIDATION_WORDS.finditer(line):
                before = line[max(0, m.start() - 160):m.start()]
                after = line[m.end():m.end() + 40]
                assert neg.search(before) or neg.search(after) or "|" in line, (doc.name, line.strip()[:140])

#!/usr/bin/env python3
"""Transcribe a run directory into a Markdown results table (no new statistics)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


GATE_ORDER = ["G%d" % i for i in range(12)]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_ci(ci: Any) -> str:
    if not isinstance(ci, dict):
        return str(ci)
    est = ci.get("estimate")
    lo = ci.get("lo")
    hi = ci.get("hi")
    n = ci.get("n_clusters")
    lvl = ci.get("level")
    parts = []
    if est is not None:
        parts.append("est=%.4f" % est)
    if lo is not None and hi is not None:
        parts.append("[%.4f, %.4f]" % (lo, hi))
    if n is not None:
        parts.append("n=%s" % n)
    if lvl is not None:
        parts.append("level=%s" % lvl)
    return ", ".join(parts) if parts else str(ci)


def _gate_sort_key(p: Path) -> int:
    name = p.stem  # G0..G11
    digits = "".join(ch for ch in name if ch.isdigit())
    try:
        return int(digits)
    except ValueError:
        return 999


def build_table(run_dir: Path) -> str:
    run_dir = run_dir.resolve()
    lines: List[str] = []
    lines.append("# Results table")
    lines.append("")
    lines.append("Run directory: `%s`" % run_dir)
    lines.append("")

    gates_dir = run_dir / "gates"
    gate_files: List[Path] = []
    if gates_dir.is_dir():
        gate_files = sorted(gates_dir.glob("G*.json"), key=_gate_sort_key)

    # Prominent banner if any gate says counts_as_evidence is False.
    any_dev = False
    parsed_gates: List[Dict[str, Any]] = []
    for gf in gate_files:
        try:
            data = _read_json(gf)
        except Exception as e:
            parsed_gates.append({"_path": gf, "_error": str(e)})
            continue
        data["_path"] = gf
        parsed_gates.append(data)
        rep = data.get("report", data)
        if rep.get("counts_as_evidence") is False:
            any_dev = True
    if any_dev:
        lines.append("**development scope, counts_as_evidence=False**")
        lines.append("")

    # Gate summary table.
    lines.append("## Gates")
    lines.append("")
    lines.append("| Gate | Status | Scope | n_clusters | counts_as_evidence | evaluated_at |")
    lines.append("|---|---|---|---|---|---|")
    for data in parsed_gates:
        if "_error" in data:
            lines.append("| %s | (unreadable: %s) |  |  |  |  |" % (data["_path"].stem, data["_error"]))
            continue
        rep = data.get("report", data)
        gate_id = rep.get("gate_id", data.get("gate_id", data["_path"].stem))
        status = rep.get("status", "")
        scope = rep.get("scope", "")
        ncl = rep.get("n_clusters", "")
        cae = rep.get("counts_as_evidence", "")
        evat = rep.get("evaluated_at", "")
        lines.append("| %s | %s | %s | %s | %s | %s |" % (gate_id, status, scope, ncl, cae, evat))
    lines.append("")

    # Per-gate reasons.
    for data in parsed_gates:
        if "_error" in data:
            continue
        rep = data.get("report", data)
        gate_id = rep.get("gate_id", data["_path"].stem)
        reasons = rep.get("reasons", [])
        if reasons:
            lines.append("### %s reasons" % gate_id)
            for r in reasons:
                lines.append("- %s" % r)
            lines.append("")

    # Per-gate criteria.
    for data in parsed_gates:
        if "_error" in data:
            continue
        rep = data.get("report", data)
        gate_id = rep.get("gate_id", data["_path"].stem)
        crits = rep.get("criteria", [])
        if not crits:
            continue
        lines.append("### %s criteria" % gate_id)
        lines.append("")
        lines.append("| metric | estimate / interval | threshold | op | result |")
        lines.append("|---|---|---|---|---|")
        for c in crits:
            metric = c.get("metric", "")
            ci = c.get("ci")
            thr = c.get("threshold", "")
            op = c.get("op", "")
            res = c.get("result", "")
            lines.append("| %s | %s | %s | %s | %s |" % (metric, _fmt_ci(ci), thr, op, res))
        lines.append("")

    # G8 enforced-stop summaries.
    eval_dir = run_dir / "evaluation"
    g8_files: List[Path] = []
    if eval_dir.is_dir():
        for d in sorted(eval_dir.glob("g8_enforced-*")):
            for gf in sorted(d.glob("g8_summary.json")):
                g8_files.append(gf)
            # also nested model dirs
            for gf in sorted(d.glob("*/g8_summary.json")):
                g8_files.append(gf)
    # dedupe
    seen = set()
    uniq_g8 = []
    for gf in g8_files:
        if gf in seen:
            continue
        seen.add(gf)
        uniq_g8.append(gf)

    if uniq_g8:
        lines.append("## G8 enforced-stop summaries")
        lines.append("")
        for gf in uniq_g8:
            try:
                data = _read_json(gf)
            except Exception as e:
                lines.append("- %s: (unreadable: %s)" % (gf, e))
                continue
            models = data.get("models", {})
            for mname, m in models.items():
                lines.append("### %s / %s" % (gf.parent.name, mname))
                lines.append("")
                lines.append("- verdict: %s" % m.get("verdict"))
                lines.append("- exploratory: %s" % m.get("exploratory"))
                lines.append("- episodes: %s" % m.get("episodes"))
                lines.append("- power_if_equal: %s" % m.get("power_if_equal"))
                lines.append("- fallback_rate: %s" % m.get("fallback_rate"))
                lines.append("- episodes_needed_for_80pct_power: %s" % m.get("episodes_needed_for_80pct_power"))
                crits = m.get("criteria", [])
                if crits:
                    lines.append("")
                    lines.append("| criterion | estimate | bound | limit | met |")
                    lines.append("|---|---|---|---|---|")
                    for c in crits:
                        lines.append("| %s | %s | %s | %s | %s |" % (
                            c.get("name"), c.get("estimate"), c.get("bound"), c.get("limit"), c.get("met")))
                ps = m.get("paired_spend")
                if isinstance(ps, dict):
                    lines.append("")
                    lines.append("paired_spend: estimate=%s lo=%s hi=%s n_clusters=%s" % (
                        ps.get("estimate"), ps.get("lo"), ps.get("hi"), ps.get("n_clusters")))
                notes = m.get("notes", [])
                if notes:
                    lines.append("")
                    for n in notes:
                        lines.append("- note: %s" % n)
                lines.append("")

    # Provenance block.
    lines.append("## Provenance")
    lines.append("")
    run_json = run_dir / "RUN.json"
    config_hash = None
    if run_json.is_file():
        try:
            rj = _read_json(run_json)
            config_hash = rj.get("config_hash") or rj.get("config_sha256")
        except Exception as e:
            lines.append("- RUN.json unreadable: %s" % e)
    lines.append("- config_hash (RUN.json): %s" % (config_hash if config_hash is not None else "(not found)"))
    lines.append("")
    lines.append("Files read:")
    read_files = list(gate_files) + [run_json] if run_json.is_file() else list(gate_files)
    read_files = read_files + uniq_g8
    for p in read_files:
        try:
            st = p.stat()
            mtime = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
        except Exception:
            mtime = "(unknown)"
        lines.append("- %s (mtime %s)" % (p, mtime))
    lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="make_results_table")
    ap.add_argument("run_dir", help="run directory (read-only)")
    ap.add_argument("--out", default=None, help="write markdown to this file (utf-8)")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print("ERROR: run_dir not found: %s" % run_dir, flush=True)
        return 1
    text = build_table(run_dir)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

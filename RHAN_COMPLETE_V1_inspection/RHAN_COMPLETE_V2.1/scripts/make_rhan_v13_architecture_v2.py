#!/usr/bin/env python3
"""Generate the clean RHAN COMPLETE V1.3 architecture figure, version 2 (SVG + PNG).

Version 2 keeps the same content as v1 but uses the sparse style of a model
architecture figure: titles, short mechanism words and status words only.
No paragraphs.

Mapping is unchanged (docs/ARCHITECTURE.md, docs/SCIENTIFIC_GATES.md,
docs/LIMITATIONS.md): S0-S9 stages, W0-W7 subsystems, the ten ambitions,
the gates and the exact measured numbers.
"""
from __future__ import annotations

import html
from pathlib import Path

W, H = 2720, 1520
FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"

# reference-style pastel fills
PINK = "#F8DEDE"
BLUE = "#CFE6F7"
GREEN = "#DCEDD8"
YELLOW = "#F3EFC6"
LAVENDER = "#E4E1EC"
ORANGE = "#FBE3C4"
TEAL = "#D6EDEB"
WHITE = "#FFFFFF"
INK = "#1C1C1C"

# status colours
S_GREEN, S_GREEN_BG = "#2E7D4F", "#DDF2E4"
S_AMBER, S_AMBER_BG = "#9A6400", "#FFF0C7"
S_RED, S_RED_BG = "#A33A3A", "#FBDADA"
S_SLATE, S_SLATE_BG = "#4A6572", "#E3EAF0"
S_PURPLE, S_PURPLE_BG = "#6B3FA0", "#EADCF7"
S_GREY, S_GREY_BG = "#8A8A8A", "#F0F0F0"
FEEDBACK = "#1F4E79"
DASH = "#555555"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


class SVG:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke=INK, sw=2.4, rx=10, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=2.4, dash=None, marker=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
                 f'stroke-width="{sw}" stroke-linecap="round"{extra}/>')

    def path(self, d, stroke=INK, sw=2.4, dash=None, marker=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linejoin="round" stroke-linecap="round"{extra}/>')

    def text(self, x, y, s, size=18, weight="normal", fill=INK, anchor="start", style=""):
        extra = f' font-style="{style}"' if style else ""
        self.add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{fill}" text-anchor="{anchor}"{extra}>{esc(s)}</text>')

    def chip(self, x, y, w, h, s, fill=WHITE, stroke=INK, size=12.5, text_fill=INK, dash=None):
        self.rect(x, y, w, h, fill, stroke, 1.5, rx=h / 2, dash=dash)
        self.text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, weight="bold",
                  fill=text_fill, anchor="middle")

    def save(self, path: Path) -> None:
        head = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            'role="img" aria-labelledby="title desc">\n'
            '<title id="title">RHAN COMPLETE V1.3 architecture, version 2</title>\n'
            '<desc id="desc">Perception as measured-evidence search: observe, represent, measure, record, '
            'integrate, resolve, decide, and seek more evidence.</desc>\n'
            '<defs>\n'
            f'  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>\n'
            f'  <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{FEEDBACK}"/></marker>\n'
            f'  <marker id="arrow-purple" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{S_PURPLE}"/></marker>\n'
            f'  <marker id="arrow-grey" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{DASH}"/></marker>\n'
            f'  <pattern id="hatch" width="14" height="14" patternTransform="rotate(45)" '
            f'patternUnits="userSpaceOnUse"><rect width="14" height="14" fill="{S_PURPLE_BG}"/>'
            f'<line x1="0" y1="0" x2="0" y2="14" stroke="#C6AEDF" stroke-width="5"/></pattern>\n'
            '</defs>\n'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>\n'
        )
        path.write_text(head + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


def node(svg: SVG, x, y, w, h, fill, title, ambition, mech, stage, gates="",
         status="", status_color=INK, ambition_color=INK):
    """One pipeline block: stage chip, title, ambition, mechanism words, status."""
    svg.rect(x, y, w, h, fill)
    svg.rect(x + 5, y + 10, 7, h - 20, status_color, status_color, 0, rx=3)
    if stage:
        cw = 52 if len(stage) <= 3 else 74
        svg.chip(x + w - cw - 16, y + 12, cw, 25, stage, size=12)
    svg.text(x + 30, y + 51, title, size=27, weight="bold")
    if status:
        svg.text(x + w - 20, y + 51, status, size=13.5, weight="bold",
                 fill=status_color, anchor="end")
    if ambition:
        svg.text(x + 30, y + 77, ambition, size=15.5, weight="bold", fill=ambition_color)
    if mech:
        svg.text(x + 30, y + 106, mech, size=14.5, fill="#333333")
    if gates:
        svg.text(x + w - 20, y + 106, gates, size=13, weight="bold", fill="#444444", anchor="end")


def build() -> SVG:
    s = SVG()

    # ---------------------------------------------------------------- header
    s.text(80, 84, "RHAN COMPLETE V1.3", size=46, weight="bold")
    s.text(80, 120, "Perception as measured-evidence search", size=20, fill="#333333")
    s.text(2640, 78, "development scope · sealed TEST never opened · no gate has passed",
           size=15, fill="#555555", anchor="end")
    s.line(80, 140, 2640, 140, INK, 2.0)

    # ---------------------------------------------------------------- spine
    x0, bw, bh, step = 650, 620, 124, 164
    ys = [175 + i * step for i in range(7)]

    node(s, x0, ys[0], bw, bh, PINK, "OBSERVE", "input contract",
         "multi-view images · camera pose · no labels", "S0",
         status="", status_color=S_GREY)
    node(s, x0, ys[1], bw, bh, GREEN, "REPRESENT", "6 · Object-Grounded Scenes",
         "frozen DINOv2 · mask head · slots · tracker", "S0–S2",
         gates="G2", status="+3.1 points", status_color=S_GREEN)
    node(s, x0, ys[2], bw, bh, YELLOW, "MEASURE", "1 · Calibrated Perception",
         "calibration · ensemble · evidential · shift", "S3",
         gates="G1 G3", status="partial", status_color=S_AMBER)
    node(s, x0, ys[3], bw, bh, LAVENDER, "RECORD", "2 · Evidence Ledger",
         "OBSERVED only · SHA-256 · hash chain", "W3",
         gates="no gate", status="built", status_color=S_SLATE)
    node(s, x0, ys[4], bw, bh, BLUE, "INTEGRATE", "3 · Evidence Integration",
         "dedupe · dependence · long-only · E = Σ a·s", "S4",
         gates="G4", status="not demonstrated", status_color=S_RED)
    node(s, x0, ys[5], bw, bh, ORANGE, "RESOLVE", "4 · Conflict and Revision",
         "contradiction types · detection AUROC 0.962", "S4",
         gates="G5", status="rule unresolved", status_color=S_RED)
    node(s, x0, ys[6], bw, bh, TEAL, "DECIDE", "decision protocol",
         "ACCEPT · RETAIN · REVISE · REQUEST_EVIDENCE · ABSTAIN", "W3",
         status="", status_color=S_GREY)

    for i in range(6):
        s.line(x0 + bw / 2, ys[i] + bh + 3, x0 + bw / 2, ys[i + 1] - 5, INK, 2.6, marker="arrow")

    # decision output
    s.line(x0 + bw / 2, ys[6] + bh + 3, x0 + bw / 2, 1333, INK, 2.6, marker="arrow")
    s.rect(x0, 1338, bw, 74, S_GREEN_BG, S_GREEN, 2.2, rx=10)
    s.text(x0 + bw / 2, 1366, "DECISION", size=19, weight="bold", anchor="middle", fill="#1E3B2A")
    s.text(x0 + bw / 2, 1392, "ACCEPT · RETAIN · REVISE · REQUEST_EVIDENCE · ABSTAIN",
           size=13, anchor="middle", fill="#1E3B2A")
    s.text(x0 + bw - 14, 1352, "G10", size=11.5, weight="bold", fill=S_GREEN, anchor="end")

    # ---------------------------------------------------------------- key
    kx, kw = 80, 470
    s.rect(kx, 175, kw, 585, WHITE, "#8A8A8A", 2.0, rx=12)
    s.text(kx + 22, 212, "KEY", size=20, weight="bold")
    ky = 272
    s.rect(kx + 20, ky - 24, 90, 44, BLUE, INK, 2.2, rx=6)
    s.line(kx + 120, ky - 2, kx + 168, ky - 2, INK, 2.6, marker="arrow")
    s.text(kx + 190, ky + 4, "observed, implemented", size=18)

    ky += 80
    s.line(kx + 20, ky - 2, kx + 168, ky - 2, S_PURPLE, 2.6, dash="8 5", marker="arrow-purple")
    s.text(kx + 190, ky + 4, "predicted / proposal", size=18)

    ky += 80
    s.rect(kx + 20, ky - 24, 90, 44, "url(#hatch)", S_PURPLE, 2.2, rx=6)
    s.text(kx + 190, ky + 4, "simulator only", size=18)

    ky += 80
    s.line(kx + 20, ky - 2, kx + 168, ky - 2, FEEDBACK, 6.0, marker="arrow-blue")
    s.text(kx + 190, ky + 4, "feedback control", size=18)

    ky += 80
    s.rect(kx + 20, ky - 24, 90, 44, WHITE, "#999999", 2.2, rx=6, dash="8 5")
    s.text(kx + 190, ky + 4, "not implemented", size=18)

    ky += 78
    for i, c in enumerate([S_AMBER, S_SLATE, S_RED, S_GREEN, S_PURPLE]):
        s.rect(kx + 20 + i * 30, ky - 24, 14, 44, c, c, 0, rx=3)
    s.text(kx + 190, ky + 4, "status bar", size=18)

    s.text(kx + 22, 810, "The loop carries no evidence.", size=15, fill="#444444")
    s.text(kx + 22, 834, "Only OBSERVED records enter the ledger.", size=15, fill="#444444")

    # ---------------------------------------------------------------- search
    sx, sw = 80, 470
    s.rect(sx, 1010, sw, 273, BLUE, INK, 2.4, rx=12)
    s.chip(sx + sw - 90, 1020, 70, 25, "S7–S8", size=12)
    s.text(sx + 22, 1052, "EVIDENCE-SEEKING", size=21, weight="bold")
    s.text(sx + sw - 20, 1076, "partial · G7 G8 G9", size=13.5, weight="bold",
           fill=S_AMBER, anchor="end")
    s.text(sx + 22, 1076, "5 · Evidence-Seeking", size=14, fill="#333333")

    rows = [("assess need", "stop or request"),
            ("plan next view", "info gain per cost"),
            ("guarded controller", "validator · fallback")]
    ry = 1092
    for name, detail in rows:
        s.rect(sx + 20, ry, sw - 40, 48, WHITE, "#BDBDBD", 1.4, rx=6)
        s.text(sx + 34, ry + 30, name, size=15.5, weight="bold")
        s.text(sx + sw - 34, ry + 30, detail, size=13, fill="#333333", anchor="end")
        ry += 56
    s.text(sx + 22, 1268, "cheaper at similar accuracy · S7 and S9 disagree",
           size=13, fill="#333333")

    # decision -> search (request evidence)
    s.line(646, 1221, 558, 1221, FEEDBACK, 5.0, marker="arrow-blue")

    # search -> observe (one new view returns to the pipeline)
    s.path("M554,1064 L610,1064 L610,237 L646,237", FEEDBACK, 6.0, marker="arrow-blue")
    s.add(f'<text x="596" y="700" font-family="{FONT}" font-size="13.5" font-weight="bold" '
          f'fill="{FEEDBACK}" text-anchor="middle" transform="rotate(-90 596 700)">'
          f'{esc("new observed view")}</text>')

    # ---------------------------------------------------------------- world model
    wx, ww = 1370, 1270
    s.rect(wx, 175, ww, 425, WHITE, "#8A8A8A", 2.0, rx=12)
    s.text(wx + 24, 210, "7 · Change and Prediction  (W4)", size=21, weight="bold")
    s.text(wx + ww - 22, 210, "simulator only · G5 G6", size=13.5, weight="bold",
           fill=S_PURPLE, anchor="end")

    # row 1: observed path
    r1y, r1h = 252, 130
    s.rect(wx + 30, r1y, 380, r1h, BLUE)
    s.text(wx + 52, r1y + 40, "Observed history", size=18, weight="bold")
    s.text(wx + 52, r1y + 68, "last views · poses", size=13.5, fill="#333333")
    s.text(wx + 52, r1y + 94, "OBSERVED", size=12.5, weight="bold", fill=S_SLATE)

    s.rect(wx + 435, r1y, 380, r1h, ORANGE)
    s.text(wx + 457, r1y + 40, "Passive model", size=18, weight="bold")
    s.text(wx + 457, r1y + 68, "S5 · feature residual", size=13.5, fill="#333333")
    s.text(wx + 457, r1y + 94, "decoder-free", size=12.5, fill="#333333")

    s.rect(wx + 840, r1y, 380, r1h, S_PURPLE_BG, S_PURPLE, 2.2, dash="9 6")
    s.text(wx + 862, r1y + 40, "Predicted future", size=18, weight="bold", fill=S_PURPLE)
    s.text(wx + 862, r1y + 68, "PREDICTED · never evidence", size=13.5, weight="bold", fill=S_PURPLE)
    s.text(wx + 862, r1y + 94, "no pixels", size=12.5, fill="#333333")

    s.line(wx + 413, r1y + r1h / 2, wx + 431, r1y + r1h / 2, INK, 2.6, marker="arrow")
    s.line(wx + 818, r1y + r1h / 2, wx + 836, r1y + r1h / 2, S_PURPLE, 2.6, dash="8 5",
           marker="arrow-purple")

    # row 2: simulated path
    r2y, r2h = 410, 120
    s.rect(wx + 30, r2y, 380, r2h, "url(#hatch)", S_PURPLE, 2.2, rx=10, dash="9 6")
    s.text(wx + 52, r2y + 40, "Simulated episodes", size=17, weight="bold", fill=S_PURPLE)
    s.text(wx + 52, r2y + 68, "controlled view world", size=13.5, fill="#333333")
    s.text(wx + 52, r2y + 94, "SIMULATED", size=12.5, weight="bold", fill=S_PURPLE)

    s.rect(wx + 435, r2y, 380, r2h, "url(#hatch)", S_PURPLE, 2.2, rx=10, dash="9 6")
    s.text(wx + 457, r2y + 40, "Action model", size=17, weight="bold", fill=S_PURPLE)
    s.text(wx + 457, r2y + 68, "S6 · action-conditioned", size=13.5, fill="#333333")
    s.text(wx + 457, r2y + 94, "simulator only · B-006", size=12.5, weight="bold", fill=S_PURPLE)

    s.line(wx + 413, r2y + r2h / 2, wx + 431, r2y + r2h / 2, S_PURPLE, 2.4, dash="8 5",
           marker="arrow-purple")

    # ---------------------------------------------------------------- horizon
    hx, hw = 1370, 1270
    s.rect(hx, 660, hw, 290, "#FCFCFC", "#777777", 2.2, rx=12, dash="12 8")
    s.text(hx + 24, 696, "HORIZON 8–10", size=20, weight="bold", fill="#444444")
    s.text(hx + hw - 22, 696, "conceptual extension only", size=14, fill="#666666", anchor="end")
    s.text(hx + 24, 722, "not yet general capabilities", size=14, fill="#666666")

    hbx = [hx + 30, hx + 445, hx + 860]
    hby, hbh = 745, 165
    horizon = [
        (hbx[0], "8 · Causal What-If", "closed SCMs · Bayesian", "simulation only · G9", True),
        (hbx[1], "9 · Cross-Modal Evidence", "vision only today", "not implemented", False),
        (hbx[2], "10 · Lifelong Refinement", "no continual learning", "not implemented", False),
    ]
    for x, title, mech, status, sim in horizon:
        if sim:
            s.rect(x, hby, 380, hbh, "url(#hatch)", S_PURPLE, 2.2, rx=10, dash="10 7")
            tcol, scol = S_PURPLE, S_PURPLE
        else:
            s.rect(x, hby, 380, hbh, WHITE, "#999999", 2.2, rx=10, dash="10 7")
            tcol, scol = "#333333", "#666666"
        s.text(x + 22, hby + 42, title, size=18, weight="bold", fill=tcol)
        s.text(x + 22, hby + 72, mech, size=13.5, fill="#333333")
        s.chip(x + 22, hby + 100, 172, 30, status,
               S_PURPLE_BG if sim else S_GREY_BG,
               S_PURPLE if sim else S_GREY, size=12.5,
               text_fill=scol, dash=None if sim else "5 4")

    # ---------------------------------------------------------------- provenance
    px, pw = 1370, 1270
    s.rect(px, 1010, pw, 273, WHITE, "#8A8A8A", 2.0, rx=12)
    s.text(px + 24, 1046, "PROVENANCE", size=20, weight="bold")
    s.text(px + pw - 22, 1046, "ledger admits OBSERVED only", size=13.5, fill="#555555", anchor="end")

    prow = [("solid", "OBSERVED → ledger"),
            ("purple", "PREDICTED → refused"),
            ("hatch", "SIMULATED → closed space")]
    ry = 1092
    for kind, label in prow:
        if kind == "solid":
            s.line(px + 28, ry, px + 112, ry, INK, 2.6, marker="arrow")
        elif kind == "purple":
            s.line(px + 28, ry, px + 112, ry, S_PURPLE, 2.6, dash="8 5", marker="arrow-purple")
        else:
            s.rect(px + 28, ry - 18, 84, 36, "url(#hatch)", S_PURPLE, 2.0, rx=6)
        s.text(px + 136, ry + 6, label, size=16, fill="#222222" if kind != "purple" else S_PURPLE)
        ry += 62

    # ---------------------------------------------------------------- caption
    s.text(W / 2, 1478, "Figure 2.  RHAN COMPLETE V1.3 — perception as measured-evidence search.",
           size=21, anchor="middle", fill=INK)
    s.text(W / 2, 1504, "W0–W7 subsystems · S0–S9 stages · 1–10 ambitions · gates G1–G10",
           size=14, anchor="middle", fill="#666666")

    return s


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "docs"
    out.mkdir(parents=True, exist_ok=True)
    svg_path = out / "RHAN_COMPLETE_V2.1.3_architecture_v2.svg"
    build().save(svg_path)
    print(f"wrote {svg_path}")


if __name__ == "__main__":
    main()

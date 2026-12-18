#!/usr/bin/env python3
"""Generate the RHAN COMPLETE V1.3 architecture figure (SVG + PNG).

The figure is built from the V1.3 implementation:
  * S0-S9 stages and W0-W7 subsystems (docs/ARCHITECTURE.md, rhan/orchestration/registry.py)
  * the evidence ledger and provenance boundary (rhan/ledger/ledger.py)
  * per-observation reliability (rhan/orchestration/stage_reliability.py)
  * set-mode integration and contradiction handling (rhan/evidence, rhan/belief)
  * active perception and the guarded controller (rhan/active_perception, rhan/controller)
  * the decoder-free world model (rhan/world_model)
  * the simulated causal engine (rhan/causal)
It is a scientific diagram, not a UI.  All shapes and text are vector elements.
"""
from __future__ import annotations

import html
from pathlib import Path

W, H = 3800, 2620
FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"

# architectural role fills
BLUE = "#E8F1FB"
GREEN = "#E9F7EC"
YELLOW = "#FFF6DA"
LAVENDER = "#F1EAFB"
ORANGE = "#FDEEE3"
PINK = "#FDE8EF"
TEAL = "#E6F6F5"
INDIGO = "#E8EAFB"
GREY = "#F4F5F7"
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

    def rect(self, x, y, w, h, fill, stroke=INK, sw=2.2, rx=10, dash=None, opacity=None):
        extra = ""
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            extra += f' opacity="{opacity}"'
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=2.2, dash=None, marker=None):
        extra = ""
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        if marker:
            extra += f' marker-end="url(#{marker})"'
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def path(self, d, stroke=INK, sw=2.2, fill="none", dash=None, marker=None):
        extra = ""
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        if marker:
            extra += f' marker-end="url(#{marker})"'
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def text(self, x, y, s, size=18, weight="normal", fill=INK, anchor="start", style="", opacity=None):
        extra = ""
        if style:
            extra += f' font-style="{style}"'
        if opacity is not None:
            extra += f' opacity="{opacity}"'
        self.add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{fill}" text-anchor="{anchor}"{extra}>{esc(s)}</text>')

    def pill(self, x, y, w, h, text, fill, stroke, size=15, text_fill=INK, dash=None):
        self.rect(x, y, w, h, fill, stroke, 1.6, rx=h / 2, dash=dash)
        self.text(x + w / 2, y + h / 2 + size * 0.36, text, size=size, weight="bold", fill=text_fill, anchor="middle")

    def save(self, path: Path) -> None:
        head = (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'role="img" aria-labelledby="title desc">\n'
            f'<title id="title">RHAN COMPLETE V1.3 architecture</title>\n'
            f'<desc id="desc">Perception as measured-evidence search: observe, represent, measure, record, integrate, resolve, decide, and seek more evidence.</desc>\n'
            f'<defs>\n'
            f'  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>\n'
            f'  <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{FEEDBACK}"/></marker>\n'
            f'  <marker id="arrow-dash" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{DASH}"/></marker>\n'
            f'  <marker id="arrow-purple" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{S_PURPLE}"/></marker>\n'
            f'  <pattern id="hatch" width="12" height="12" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
            f'<rect width="12" height="12" fill="{S_PURPLE_BG}"/><line x1="0" y1="0" x2="0" y2="12" stroke="#C3A9DD" stroke-width="4"/></pattern>\n'
            f'</defs>\n'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>\n'
        )
        path.write_text(head + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


def stage_box(svg: SVG, x, y, w, h, fill, title, subtitle, stage,
              minis, badge_group, badge_lines, badge_color,
              stage_tag_fill="#FFFFFF", minis_h=None):
    """One main-path column: title, subtitle, nested mini-modules, ambition badge."""
    svg.rect(x, y, w, h, fill)
    # stage tag
    tw = 66 if len(stage) <= 3 else 86
    svg.rect(x + w - tw - 10, y + 9, tw, 24, stage_tag_fill, INK, 1.2, rx=6)
    svg.text(x + w - tw / 2 - 10, y + 26, stage, size=13, weight="bold", anchor="middle")
    svg.text(x + 14, y + 42, title, size=27, weight="bold")
    svg.text(x + 14, y + 66, subtitle, size=15.0, fill="#333333")
    # nested modules
    n = len(minis)
    mh = minis_h or (40 if n >= 4 else 52)
    gap = 6
    my = y + 82
    for i, (head, detail) in enumerate(minis):
        yy = my + i * (mh + gap)
        svg.rect(x + 12, yy, w - 24, mh, WHITE, "#BDBDBD", 1.1, rx=5)
        if mh >= 48:
            svg.text(x + 24, yy + 20, head, size=14.0, weight="bold")
            svg.text(x + 24, yy + 39, detail, size=12.8, fill="#333333")
        else:
            svg.text(x + 24, yy + 16, head, size=13.8, weight="bold")
            svg.text(x + 24, yy + 32, detail, size=12.4, fill="#333333")
    # ambition / status badge
    by = y + h - 112
    svg.rect(x + 10, by, w - 20, 102, WHITE, "#CFCFCF", 1.2, rx=7)
    svg.rect(x + 10, by, 8, 102, badge_color, badge_color, 0, rx=3)
    svg.text(x + 28, by + 24, badge_group, size=15.0, weight="bold")
    for i, line in enumerate(badge_lines):
        svg.text(x + 28, by + 47 + i * 20, line, size=13.8, fill=badge_color if i == len(badge_lines) - 1 else "#222222",
                 weight="bold" if i == len(badge_lines) - 1 else "normal")


def build() -> SVG:
    s = SVG()

    # ---------------------------------------------------------------- header
    s.text(60, 74, "RHAN COMPLETE V1.3", size=52, weight="bold")
    s.text(60, 118, "Perception as Measured-Evidence Search — how observations become recorded evidence, beliefs, decisions, and new observations",
           size=23, fill="#333333")
    s.text(3740, 62, "Scientific architecture figure", size=19, weight="bold", anchor="end")
    s.text(3740, 88, "scope: development · sealed TEST partition never opened", size=15, anchor="end", fill="#555555")
    s.text(3740, 112, "V1.3 · gate thresholds v2 frozen · G8 margin 0.05", size=15, anchor="end", fill="#555555")
    s.line(60, 146, 3740, 146, INK, 2.2)

    # ---------------------------------------------------------------- panel A
    s.rect(40, 172, 3720, 490, "#FFFFFF", "#9A9A9A", 2.0)
    s.text(60, 204, "A. MAIN PERCEPTION AND EVIDENCE PIPELINE — solid arrows carry OBSERVED data", size=22, weight="bold")
    s.text(3740, 204, "CORE CAPABILITIES 1–5 · SUPPORTING CAPABILITIES 6–7", size=15, anchor="end", fill="#555555")

    xs = [60, 522, 984, 1446, 1908, 2370, 2832, 3294]
    bw, by, bh = 420, 235, 390

    stage_box(s, xs[0], by, bw, bh, BLUE, "1  OBSERVE", "multi-view visual input", "S0",
              [("Input", "images of one object; multi-view"),
               ("Metadata", "camera pose (optional); sequence id"),
               ("Contract", "no labels; no future views"),
               ("Cost", "acquisition cost and budget")],
              "INPUT CONTRACT",
              ["OBSERVED only at capture", "No labels or future views"], S_GREY)

    stage_box(s, xs[1], by, bw, bh, GREEN, "2  REPRESENT", "frozen encoder + object-centric scene", "S0–S2",
              [("W0 frozen encoder", "DINOv2 ViT-B/14, pinned; hash-verified cache"),
               ("W1 object scene", "predicted mask head; CLS/mask/ROI pooling"),
               ("W1 structure", "Slot Attention; Hungarian tracker; ObjectState"),
               ("Per-view heads", "semantic logits (S1) / object head (S2)")],
              "SUPPORTING 6 · Object-Grounded Scenes",
              ["Positive experimental evidence: +3.1 points", "Gate G2"], S_GREEN)

    stage_box(s, xs[2], by, bw, bh, YELLOW, "3  MEASURE", "per-observation reliability (W2)", "S3",
              [("Calibration", "temperature / vector scaling on CALIB"),
               ("Uncertainty", "deep ensemble; Dirichlet evidential head"),
               ("Error & shift", "p(correct) predictor; Mahalanobis shift"),
               ("Selective risk", "threshold at target coverage")],
              "CORE 1 · Calibrated Perception",
              ["Partial evidence", "Gates G1, G3"], S_AMBER)

    stage_box(s, xs[3], by, bw, bh, LAVENDER, "4  RECORD", "evidence record + provenance ledger", "W2–W3",
              [("RecordFactory", "OBSERVED records only; typed contract"),
               ("Binding", "image SHA-256; model / encoder / calibration ids"),
               ("Ledger", "append-only hash chain; optional HMAC + anchor"),
               ("Audit", "belief is a pure function of the ledger")],
              "CORE 2 · Evidence Ledger",
              ["Built; no gate currently tests it", "Provenance is persistent"], S_SLATE)

    stage_box(s, xs[4], by, bw, bh, ORANGE, "5  INTEGRATE", "set-mode evidence integration (W3)", "S4",
              [("De-duplicate", "exact duplicates merged by dedup_key"),
               ("Dependence", "redundant / dependent views discounted only"),
               ("Pool", "E = Σ a_k s_k; a ≥ 0; n_eff = Σ a_k"),
               ("Compare", "new evidence vs naive sum, mean logit, max-conf")],
              "CORE 3 · Evidence Integration",
              ["Not demonstrated vs best conventional pooling", "Gate G4"], S_RED)

    stage_box(s, xs[5], by, bw, bh, PINK, "6  RESOLVE", "contradiction + belief revision (W3)", "S4",
              [("Categorise", "ABSENCE, UNCERTAINTY, CONTRADICTION"),
               ("Weigh", "support vs oppose evidence weight"),
               ("Revise", "history reconstructed from the ledger"),
               ("Open", "revision decision rule unresolved")],
              "CORE 4 · Conflict and Revision",
              ["Detection strong: AUROC 0.962", "Revision rule unresolved · G5"], S_RED)

    stage_box(s, xs[6], by, bw, bh, TEAL, "7  DECIDE", "belief state + decision protocol", "W3",
              [("Belief", "softmax(log prior + βE)"),
               ("State", "n_eff, log-margin, contradiction"),
               ("Decisions", "ACCEPT, RETAIN, REVISE"),
               ("More", "REQUEST_EVIDENCE, ABSTAIN")],
              "W3 DECISION PROTOCOL",
              ["Belief is a pure function of the ledger", "Reliability UNVALIDATED without certificate"], S_SLATE)

    stage_box(s, xs[7], by, bw, bh, INDIGO, "8  SEARCH", "evidence-seeking control (W5–W6)", "S7–S8",
              [("Assess", "enough evidence? stop or request"),
               ("Plan", "greedy info gain per cost; random / sweep"),
               ("Guard", "validator; deterministic fallback; breaker"),
               ("Return", "selected view re-enters OBSERVE")],
              "CORE 5 · Evidence-Seeking",
              ["Partial; planner cheaper at similar accuracy", "S7 and S9 disagree · G7, G8, G9"], S_AMBER)

    # arrows along the main row
    for i in range(7):
        s.line(xs[i] + bw + 3, by + bh / 2, xs[i + 1] - 4, by + bh / 2, INK, 2.4, marker="arrow")

    # ---------------------------------------------------------------- panel B
    s.rect(40, 690, 3720, 470, "#FFFFFF", "#9A9A9A", 2.0)
    s.text(60, 724, "B. EVIDENCE-SEEKING FEEDBACK LOOP — the control path is INFERRED and can never become evidence",
           size=22, weight="bold")
    s.text(3740, 724, "the loop is part of the architecture, not an add-on", size=15, anchor="end", fill="#555555")

    fb = [
        (2700, "Assess need", ["ACCEPT / RETAIN → stop", "REQUEST_EVIDENCE or low n_eff → continue"]),
        (2100, "Plan next view", ["greedy information gain per cost", "random · sweep · max-uncertainty · world-model"]),
        (1500, "Guarded controller", ["model proposes typed JSON; validator checks", "deterministic fallback; circuit breaker"]),
        (900, "Acquire view", ["exact cost accounting; budget not exceeded", "new observation enters the pipeline"]),
        (300, "Return to OBSERVE", ["feedback: one new observed view", "never a prediction or proposal"]),
    ]
    for x, title, lines in fb:
        s.rect(x, 795, 540, 155, BLUE if x != 1500 else TEAL)
        s.text(x + 20, 826, title, size=22, weight="bold")
        s.text(x + 20, 854, lines[0], size=15.0, fill="#222222")
        s.text(x + 20, 878, lines[1], size=15.0, fill="#222222")

    # leftward control flow
    for x0, x1 in ((2700, 2644), (2100, 2044), (1500, 1444), (900, 844)):
        s.line(x0, 872, x1, 872, FEEDBACK, 5.0, marker="arrow-blue")

    # decision -> assess need
    s.path("M3052,625 L3052,700 L2960,700 L2960,792", FEEDBACK, 4.0, marker="arrow-blue")
    s.text(3062, 690, "belief / decision state", size=14, fill=FEEDBACK, weight="bold")

    # feedback to the observation stage
    s.path("M570,795 L570,676 L280,676 L280,629", FEEDBACK, 6.0, marker="arrow-blue")
    s.text(600, 667, "feedback: new observed view", size=15, fill=FEEDBACK, weight="bold")

    # stop branch
    s.rect(2700, 1000, 540, 110, GREEN)
    s.text(2720, 1030, "STOP / output decision", size=21, weight="bold")
    s.text(2720, 1056, "ACCEPT, RETAIN, or ABSTAIN", size=14.5, fill="#222222")
    s.text(2720, 1080, "no further acquisition", size=14.5, fill="#222222")
    s.line(2960, 950, 2960, 996, FEEDBACK, 4.0, marker="arrow-blue")

    # equal-conditions harness
    s.rect(900, 1000, 1700, 110, GREY, "#777777", 1.6, rx=8, dash="8 5")
    s.text(920, 1030, "Equal-conditions harness (S7)", size=19, weight="bold")
    s.text(920, 1058, "same episodes · free first view · same candidate set · exact cost", size=14.5, fill="#222222")
    s.text(920, 1082, "budget never exceeded · condition hash checked before any number", size=14.5, fill="#222222")

    s.text(60, 1136, "Status: partial — the planner is cheaper at similar accuracy; S7 and S9 disagree.  V1.3 G8 harness: spend criterion, positive/negative controls, power check; margin 0.05.",
           size=15.0, fill=S_AMBER, weight="bold")

    # ---------------------------------------------------------------- panel C
    s.rect(40, 1200, 1810, 580, "#FFFFFF", "#9A9A9A", 2.0)
    s.text(60, 1234, "C. CHANGE AND PREDICTION SUBSYSTEM (W4) — supporting capability", size=21, weight="bold")

    # C1 observed history
    s.rect(80, 1300, 360, 160, BLUE)
    s.text(98, 1330, "Observed history", size=19, weight="bold")
    s.text(98, 1358, "last ≤ H views", size=14, fill="#222")
    s.text(98, 1381, "object trajectory + poses", size=14, fill="#222")
    s.text(98, 1404, "OBSERVED", size=13, weight="bold", fill=S_SLATE)

    # C2 passive world model
    s.rect(480, 1300, 520, 160, ORANGE)
    s.text(500, 1330, "W4-Passive world model (S5)", size=19, weight="bold")
    s.text(500, 1358, "decoder-free predictor", size=14, fill="#222")
    s.text(500, 1381, "Gaussian feature residual + visibility", size=14, fill="#222")
    s.text(500, 1404, "trained on TRAIN windows", size=14, fill="#222")

    # C3 predicted future
    s.rect(1040, 1300, 420, 160, S_PURPLE_BG, S_PURPLE, 2.2, dash="9 6")
    s.text(1060, 1330, "Predicted future", size=19, weight="bold", fill=S_PURPLE)
    s.text(1060, 1358, "PREDICTED — never evidence", size=14, weight="bold", fill=S_PURPLE)
    s.text(1060, 1381, "mean + std + visibility", size=14, fill="#222")
    s.text(1060, 1404, "no pixels generated", size=14, fill="#222")

    # C4 action-conditioned
    s.rect(480, 1500, 520, 140, "url(#hatch)", S_PURPLE, 2.2)
    s.text(500, 1530, "W4-Action world model (S6)", size=19, weight="bold", fill=S_PURPLE)
    s.text(500, 1558, "action-conditioned prediction", size=14, fill="#222")
    s.text(500, 1581, "SIMULATOR ONLY (B-006)", size=14, weight="bold", fill=S_PURPLE)

    # C5 baselines
    s.rect(1040, 1500, 420, 140, WHITE, "#777777", 1.8)
    s.text(1060, 1530, "Mandatory baselines", size=19, weight="bold")
    s.text(1060, 1558, "persistence · temporal average", size=14, fill="#222")
    s.text(1060, 1581, "ridge pose · identical windows", size=14, fill="#222")

    # C0 simulated episodes: S6 is trained on the simulator, NOT on observed CO3D history
    s.rect(80, 1500, 360, 140, "url(#hatch)", S_PURPLE, 2.2, dash="9 6")
    s.text(98, 1530, "Simulated episodes", size=18, weight="bold", fill=S_PURPLE)
    s.text(98, 1556, "ControlledViewWorld", size=14, fill="#222")
    s.text(98, 1579, "separate from real data", size=14, fill="#222")
    s.text(98, 1602, "SIMULATED", size=13, weight="bold", fill=S_PURPLE)

    # arrows
    s.line(443, 1380, 476, 1380, INK, 2.4, marker="arrow")
    s.line(1003, 1380, 1036, 1380, S_PURPLE, 2.4, dash="8 5", marker="arrow-purple")
    s.line(443, 1570, 476, 1570, S_PURPLE, 2.2, dash="8 5", marker="arrow-purple")
    s.line(1003, 1520, 1060, 1462, S_PURPLE, 2.2, dash="8 5", marker="arrow-purple")

    # ambition 7 badge
    s.rect(480, 1662, 520, 92, WHITE, "#CFCFCF", 1.2, rx=7)
    s.rect(480, 1662, 8, 92, S_PURPLE, S_PURPLE, 0, rx=3)
    s.text(498, 1688, "SUPPORTING 7 · Change and Prediction", size=14.5, weight="bold")
    s.text(498, 1711, "Strong in simulator only", size=13.2, fill="#222")
    s.text(498, 1733, "Gates G5, G6", size=13.2, weight="bold", fill=S_PURPLE)

    s.text(1040, 1688, "Decoder-free: no pixels.  PREDICTED outputs", size=14, fill="#333")
    s.text(1040, 1710, "are refused by the ledger and the production", size=14, fill="#333")
    s.text(1040, 1732, "integrator.  Strong in simulator only · G5, G6.", size=14, fill="#333")

    # advisory signal to the planner (from the predicted future, dashed)
    s.path("M1250,1296 L1250,1180 L2670,1180 L2670,760 L2400,760 L2400,792",
           S_PURPLE, 2.4, dash="8 6", marker="arrow-purple")
    s.text(1280, 1172, "advisory only: predicted visibility, trust-gated (PREDICTED)", size=14, fill=S_PURPLE, weight="bold")

    # ---------------------------------------------------------------- panel D
    s.rect(1900, 1200, 1860, 580, "#FCFCFC", "#777777", 2.2, dash="12 8")
    s.text(1920, 1232, "D. LONG-TERM ARCHITECTURAL HORIZON —", size=21, weight="bold", fill="#444444")
    s.text(1920, 1256, "NOT YET DEMONSTRATED AS GENERAL CAPABILITIES", size=17, weight="bold", fill="#555555")
    s.text(1920, 1277, "HORIZON CAPABILITIES 8–10 · conceptual extension only", size=14, fill="#666666")

    horizon = [
        (1930, "8  Causal What-If", ["W7 closed finite SCMs", "exact Bayesian inference; EIG experiment selection",
                                     "SIMULATION ONLY (B-011) · Gate G9"], True),
        (2540, "9  Cross-Modal Evidence", ["future extension point for other modalities",
                                           "NOT IMPLEMENTED — vision only today",
                                           "no language, audio, depth, or other modality"], False),
        (3150, "10  Lifelong Refinement", ["future continual knowledge update",
                                           "NOT IMPLEMENTED",
                                           "current model does not learn from deployment"], False),
    ]
    for x, title, lines, sim in horizon:
        s.rect(x, 1300, 560, 200, "url(#hatch)" if sim else WHITE, S_PURPLE if sim else "#999999", 2.0,
               dash="10 7")
        s.text(x + 20, 1334, title, size=20, weight="bold", fill=S_PURPLE if sim else "#333333")
        for i, line in enumerate(lines):
            s.text(x + 20, 1364 + i * 24, line, size=14.0,
                   weight="bold" if i == len(lines) - 1 else "normal",
                   fill=(S_PURPLE if sim else "#555555") if i == len(lines) - 1 else "#222222")
        # status pill
        label = "SIMULATOR-ONLY" if sim else "NOT IMPLEMENTED"
        s.pill(x + 20, 1458, 190 if sim else 200, 30, label,
               S_PURPLE_BG if sim else S_GREY_BG,
               S_PURPLE if sim else S_GREY,
               size=12.5, text_fill=S_PURPLE if sim else "#555555",
               dash=None if sim else "5 4")

    s.text(1930, 1540, "Horizon capabilities are shown for architectural completeness.  They are not in the operational inference path and carry no general-capability claim.",
           size=14, fill="#555555")
    s.text(1930, 1564, "Causal What-If is exercised only on simulated closed hypothesis spaces (B-011); Cross-Modal Evidence and Lifelong Refinement have no implementation in this build.",
           size=14, fill="#555555")

    # conceptual link from the horizon to the implemented system, routed along the right margin
    s.path("M3760,1300 L3790,1300 L3790,670 L3514,670 L3514,629",
           "#777777", 2.0, dash="9 7", marker="arrow-dash")
    s.add('<text x="3772" y="990" font-family="' + FONT + '" font-size="13" font-weight="bold" fill="#666666" '
          'text-anchor="middle" transform="rotate(-90 3772 990)">conceptual extension only</text>')

    # ---------------------------------------------------------------- legend
    s.rect(40, 1820, 1810, 560, "#FFFFFF", "#9A9A9A", 2.0)
    s.text(60, 1860, "READING THE FIGURE", size=24, weight="bold")
    rows = [
        ("solid", "Solid border + solid arrow: implemented; OBSERVED data flow."),
        ("dashed", "Dashed border: conceptual, horizon, or not implemented."),
        ("dasharrow", "Dashed arrow: PREDICTED, proposal, or simulation — never evidence."),
        ("feedback", "Thick blue arrow: evidence-seeking feedback / control (INFERRED)."),
        ("hatch", "Hatched fill: simulator-only component."),
        ("gate", "Gate badge: scientific gate identifier (G0–G10)."),
    ]
    y = 1905
    for kind, label in rows:
        if kind == "solid":
            s.rect(70, y - 25, 90, 42, BLUE, INK, 2.0, rx=6)
            s.line(170, y - 4, 215, y - 4, INK, 2.4, marker="arrow")
        elif kind == "dashed":
            s.rect(70, y - 25, 90, 42, "#FAFAFA", "#777777", 2.0, rx=6, dash="8 5")
        elif kind == "dasharrow":
            s.line(70, y - 4, 150, y - 4, S_PURPLE, 2.4, dash="8 5", marker="arrow-purple")
        elif kind == "feedback":
            s.line(70, y - 4, 150, y - 4, FEEDBACK, 5.0, marker="arrow-blue")
        elif kind == "hatch":
            s.rect(70, y - 25, 90, 42, "url(#hatch)", S_PURPLE, 2.0, rx=6)
        else:
            s.rect(70, y - 22, 64, 30, WHITE, INK, 1.5, rx=6)
            s.text(102, y - 2, "G4", size=14, weight="bold", anchor="middle")
        s.text(240, y + 2, label, size=16.0, fill="#222222")
        y += 52

    y += 6
    s.text(70, y + 18, "PROVENANCE BOUNDARY", size=17, weight="bold")
    s.text(70, y + 44, "Only OBSERVED records enter the evidence ledger.", size=14.5, fill="#222222")
    s.text(70, y + 68, "PREDICTED (world model), INFERRED (controller), and SIMULATED (causal engine) are refused.", size=14.5, fill="#222222")
    s.text(70, y + 92, "Ground-truth masks are an oracle ablation only; production paths refuse them.", size=14.5, fill="#222222")
    s.text(70, y + 116, "Actual order: per-view reliability is measured before the OBSERVED record is written.", size=14.5, fill="#222222")

    s.rect(1900, 1820, 1860, 560, "#FFFFFF", "#9A9A9A", 2.0)
    s.text(1920, 1860, "STATUS AND EVIDENCE MATURITY", size=24, weight="bold")
    status_rows = [
        ("Positive experimental evidence", S_GREEN_BG, S_GREEN, "a measured gain on the specified comparison."),
        ("Partial evidence", S_AMBER_BG, S_AMBER, "some evidence, not enough to claim the ambition."),
        ("Built; no gate tests it", S_SLATE_BG, S_SLATE, "the module exists; no gate currently judges it."),
        ("Unresolved evaluation", S_RED_BG, S_RED, "a decision rule or comparison remains unresolved."),
        ("Simulator-only evidence", S_PURPLE_BG, S_PURPLE, "evidence exists only in a simulated testbed."),
        ("Not implemented", S_GREY_BG, S_GREY, "no implementation in the current system."),
    ]
    y = 1906
    for label, bg, fg, expl in status_rows:
        s.pill(1920, y, 330, 36, label, bg, fg, size=14, text_fill=fg,
               dash="5 4" if fg == S_GREY else None)
        s.text(2270, y + 24, expl, size=15.0, fill="#222222")
        y += 60

    s.text(1920, 2308, "Status describes evidence maturity, not whether a software module exists.", size=15.0, weight="bold", fill="#333333")
    s.text(1920, 2332, "All beliefs and thresholds are UNVALIDATED until a final-test gate report on the sealed partition.", size=15.0, fill="#333333")
    s.text(1920, 2356, "Grouping: CORE CAPABILITIES 1–5 · SUPPORTING CAPABILITIES 6–7 · HORIZON CAPABILITIES 8–10", size=14.0, fill="#555555")

    # ---------------------------------------------------------------- conceptual strip + footer
    s.rect(40, 2430, 3720, 100, "#F3F7FC", "#9AB2C8", 2.0, rx=12)
    s.text(1900, 2466, "CENTRAL PRINCIPLE — PERCEPTION AS MEASURED-EVIDENCE SEARCH", size=25, weight="bold", anchor="middle")
    s.text(1900, 2504, "Observe → Represent → Measure → Record → Integrate → Resolve → Decide → Search for more evidence",
           size=20, anchor="middle", fill="#333333")
    s.text(60, 2580, "RHAN COMPLETE V1.3 · architecture figure · scope: development · sealed TEST partition never opened · gate thresholds v2 frozen; G8 margin 0.05",
           size=15, fill="#555555")
    s.text(3740, 2580, "W0–W7 subsystems · S0–S9 stages · evidence provenance OBSERVED / INFERRED / PREDICTED / SIMULATED",
           size=15, fill="#555555", anchor="end")

    return s


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "RHAN_COMPLETE_V2.1.3_architecture.svg"
    build().save(svg_path)
    print(f"wrote {svg_path}")


if __name__ == "__main__":
    main()

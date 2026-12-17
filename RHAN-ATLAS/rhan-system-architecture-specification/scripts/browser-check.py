#!/usr/bin/env python3
"""Browser acceptance for the RHAN documentation portal (Playwright, no extra deps)."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SPECIAL_ROUTES = ["/", "/fl-rbpf-spec", "/architecture-atlas", "/glossary", "/diagrams", "/manifest", "/demonstrations"]
KEY_FILES = [
    "MASTER_SPECIFICATION.md",
    "05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md",
    "05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md",
    "05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md",
    "07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md",
    "09_MEMORY/EPISODIC_MEMORY.md",
    "10_TRAINING/TRAINING_ARCHITECTURE.md",
    "10_TRAINING/DATA_AND_SUPERVISION.md",
    "10_TRAINING/OBJECTIVES_AND_LOSSES.md",
    "14_VALIDATION/ACCEPTANCE_MATRIX.md",
]


def doc_routes():
    script = "const g=require('./scripts/build-docs-index.cjs'); const b=g.generateBundle(); console.log(JSON.stringify(b.docs.map(d=>({route: '#/doc/'+d.num,file:d.file}))))"
    output = subprocess.check_output(["node", "-e", script], cwd=ROOT, text=True)
    return json.loads(output)


def routes_for(mode):
    docs = doc_routes()
    special = [{"route": f"#{route}", "file": route} for route in SPECIAL_ROUTES]
    if mode == "all":
        return special + docs
    key = [doc for doc in docs if doc["file"] in KEY_FILES]
    return special + key


def inspect_page(page):
    return page.evaluate("""() => {
      const ids = [...document.querySelectorAll('[id]')].map(el => el.id).filter(Boolean);
      const counts = ids.reduce((map, id) => (map[id] = (map[id] || 0) + 1, map), {});
      const mermaid = [...document.querySelectorAll('[data-mermaid-code]')].map(el => ({
        id: el.dataset.diagramId || el.dataset.mermaidCode.slice(0, 60),
        hasSvg: !!el.querySelector('svg'),
        error: el.querySelector('[role=alert]')?.innerText || '',
      }));
      const svgText = [...document.querySelectorAll('svg text')].map(el => Number.parseFloat(getComputedStyle(el).fontSize)).filter(Number.isFinite);
      // Effective on-screen size of SVG text. A `viewBox` scales the whole
      // drawing, so the declared font-size is not what the reader sees:
      // effective = declared * renderedWidth / viewBoxWidth. A figure that is
      // squeezed below 1:1 shrinks its labels even though the CSS font-size
      // still reads 11 or 12 px. Only downscaled figures are at risk.
      const effectiveSvgText = [];
      for (const svg of document.querySelectorAll('svg')) {
        const vb = svg.viewBox && svg.viewBox.baseVal;
        const rect = svg.getBoundingClientRect();
        if (!vb || !vb.width || !rect.width) continue;
        const scale = rect.width / vb.width;
        if (!(scale > 0 && scale < 1)) continue;
        for (const el of svg.querySelectorAll('text')) {
          const size = Number.parseFloat(getComputedStyle(el).fontSize);
          if (!Number.isFinite(size)) continue;
          effectiveSvgText.push({
            effective: Math.round(size * scale * 10) / 10,
            declared: size,
            scale: Math.round(scale * 1000) / 1000,
            text: (el.textContent || '').trim().slice(0, 60),
          });
        }
      }
      const isClipped = (el) => {
        for (let p = el.parentElement; p; p = p.parentElement) {
          const ox = getComputedStyle(p).overflowX;
          if (ox === 'auto' || ox === 'scroll' || ox === 'hidden' || ox === 'clip') return true;
        }
        return false;
      };
      const overflowCulprits = [...document.querySelectorAll('body *')]
        .map(el => {
          const r = el.getBoundingClientRect();
          return {
            tag: el.tagName,
            cls: typeof el.className === 'string' ? el.className.slice(0, 90) : '',
            right: Math.round(r.right),
            width: Math.round(r.width),
            clipped: isClipped(el),
            text: (el.innerText || '').slice(0, 70).replace(/\\s+/g, ' '),
          };
        })
        .filter(x => x.width > 0 && x.right > window.innerWidth + 1 && !x.clipped)
        .sort((a, b) => b.right - a.right)
        .slice(0, 10);
      return {
        title: document.title,
        textLength: document.body.innerText.length,
        duplicateIds: Object.entries(counts).filter(([, count]) => count > 1).map(([id]) => id),
        mermaid,
        katexCount: document.querySelectorAll('.katex').length,
        katexErrors: [...document.querySelectorAll('.katex-error')].map(el => el.textContent.slice(0, 80)),
        mathFallbacks: [...document.querySelectorAll('[data-math-fallback="true"]')].map(el => el.textContent.slice(0, 80)),
        horizontalOverflow: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        overflowCulprits,
        minimumSvgTextPx: svgText.length ? Math.min(...svgText) : null,
        smallSvgTextCount: svgText.filter(size => size < 10).length,
        minimumEffectiveSvgTextPx: effectiveSvgText.length ? Math.min(...effectiveSvgText.map(item => item.effective)) : null,
        smallEffectiveSvgText: effectiveSvgText.filter(item => item.effective < 10),
        figures: document.querySelectorAll('figure').length,
        documentMaps: document.querySelectorAll('figure').length && [...document.querySelectorAll('figure h3')].filter(el => el.textContent === 'Document map').length,
        missingSourceLinks: [...document.querySelectorAll('figcaption')].filter(el => el.innerText.includes('(not in bundle)')).map(el => el.innerText),
      };
    }""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["changed", "all"], default="changed")
    parser.add_argument("--viewport", choices=["both", "desktop", "mobile"], default="both")
    parser.add_argument("--base-url", default="http://127.0.0.1:4173/")
    parser.add_argument("--out", default="audit/browser")
    parser.add_argument("--screenshots", action="store_true")
    parser.add_argument("--timeout-ms", type=int, default=60000)
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    viewports = {"desktop": (1440, 1000), "mobile": (390, 844)}
    selected = viewports if args.viewport == "both" else {args.viewport: viewports[args.viewport]}
    results = []
    started = time.time()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        for viewport_name, (width, height) in selected.items():
            context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1)
            for item in routes_for(args.mode):
                route = item["route"]
                name = route.lstrip("#/").replace("/", "-") or "home"
                page = context.new_page()
                errors = []
                console_errors = []
                page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
                page.on("console", lambda message, console_errors=console_errors: console_errors.append(message.text) if message.type == "error" else None)
                record = {**item, "viewport": viewport_name}
                try:
                    page.goto(args.base_url + route, wait_until="domcontentloaded", timeout=args.timeout_ms)
                    page.wait_for_selector("main", timeout=args.timeout_ms)
                    page.wait_for_function("() => (document.querySelector('main')?.innerText?.trim()?.length || 0) > 100", timeout=args.timeout_ms)
                    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                    try:
                        page.wait_for_function("!document.body.innerText.includes('Rendering diagram…')", timeout=args.timeout_ms)
                    except Exception:
                        record["diagramWaitTimedOut"] = True
                    record.update(inspect_page(page))
                    record["syntaxErrorBomb"] = "Syntax error in text" in page.inner_text("body")
                    record["pageErrors"] = errors
                    record["consoleErrors"] = console_errors
                    record["failedMermaid"] = [diagram for diagram in record["mermaid"] if diagram["error"] or not diagram["hasSvg"]]
                    if args.screenshots:
                        page.screenshot(path=str(out / f"{name}-{viewport_name}-top.png"), full_page=False)
                        page.evaluate("document.documentElement.style.scrollBehavior = 'auto'; window.scrollTo(0, document.documentElement.scrollHeight)")
                        page.wait_for_timeout(100)
                        page.screenshot(path=str(out / f"{name}-{viewport_name}-end.png"), full_page=False)
                except Exception as error:
                    record["navigationError"] = str(error)
                    record["pageErrors"] = errors
                    record["consoleErrors"] = console_errors
                results.append(record)
                print(json.dumps({"route": route, "viewport": viewport_name, "katex": record.get("katexCount"), "mathFallbacks": len(record.get("mathFallbacks", [])), "mermaidFailures": len(record.get("failedMermaid", [])), "duplicateIds": len(record.get("duplicateIds", [])), "overflow": record.get("horizontalOverflow"), "pageErrors": len(record.get("pageErrors", []))}), flush=True)
                page.close()
            context.close()
        browser.close()

    output = {"elapsedSeconds": round(time.time() - started, 2), "routes": results}
    (out / "results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    failures = [record for record in results if record.get("navigationError") or record.get("pageErrors") or record.get("failedMermaid") or record.get("duplicateIds") or record.get("katexErrors") or record.get("mathFallbacks") or record.get("horizontalOverflow", 0) > 1 or record.get("smallEffectiveSvgText") or record.get("textLength", 0) < 200 or record.get("syntaxErrorBomb")]
    print(json.dumps({"routes": len(results), "failures": len(failures), "output": str(out / "results.json")}, indent=2))
    if failures:
        for record in failures[:10]:
            print(json.dumps({
                "route": record.get("route"),
                "viewport": record.get("viewport"),
                "smallEffectiveSvgText": record.get("smallEffectiveSvgText", [])[:5],
                "overflow": record.get("horizontalOverflow"),
            }, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()

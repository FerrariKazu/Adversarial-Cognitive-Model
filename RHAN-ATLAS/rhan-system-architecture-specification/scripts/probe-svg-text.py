"""Report the effective on-screen font size of SVG text nodes.

An SVG `fontSize` attribute is expressed in viewBox user units. The size a
reader actually sees is `fontSize * renderedWidth / viewBoxWidth`.
"""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1] if len(sys.argv) > 1 else "#/fl-rbpf-spec"
width = int(sys.argv[2]) if len(sys.argv) > 2 else 1440
threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 1000})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(800)
    rows = page.evaluate("""(threshold) => {
      const out = [];
      for (const el of document.querySelectorAll('svg')) {
        const vb = el.viewBox && el.viewBox.baseVal;
        const rect = el.getBoundingClientRect();
        if (!rect.width) continue;
        const scale = vb && vb.width ? rect.width / vb.width : 1;
        const title = (el.closest('figure')?.querySelector('figcaption')?.textContent || '').trim().slice(0, 60);
        for (const text of el.querySelectorAll('text')) {
          const size = Number.parseFloat(getComputedStyle(text).fontSize);
          if (!Number.isFinite(size)) continue;
          const effective = size * scale;
          if (effective >= threshold) continue;
          out.push({ effective: Math.round(effective * 10) / 10, size, scale: Math.round(scale * 100) / 100, text: (text.textContent || '').trim().slice(0, 50), figure: title });
        }
      }
      return out;
    }""", threshold)
    counts = {}
    for r in rows:
        key = (r["figure"] or "(no figure)", r["effective"], r["size"], r["scale"])
        counts.setdefault(key, []).append(r["text"])
    print(f"route={route} viewport={width} belowThreshold={len(rows)}")
    for (figure, effective, size, scale), texts in sorted(counts.items(), key=lambda kv: kv[0][1]):
        print(f"  effective {effective}px (attr {size} * scale {scale})  {figure}  x{len(texts)}")
        print("      e.g.", " | ".join(t[:30] for t in texts[:6]))
    browser.close()

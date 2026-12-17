"""Report the viewBox, rendered width and scale factor of every SVG on a route."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1] if len(sys.argv) > 1 else "#/fl-rbpf-spec"
width = int(sys.argv[2]) if len(sys.argv) > 2 else 1440

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 1000})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(900)
    rows = page.evaluate("""() => {
      const out = [];
      for (const svg of document.querySelectorAll('svg')) {
        const vb = svg.viewBox && svg.viewBox.baseVal;
        const rect = svg.getBoundingClientRect();
        if (!rect.width) continue;
        const fig = svg.closest('figure');
        const caption = (fig?.querySelector('figcaption')?.textContent || '').trim().slice(0, 52);
        const sizes = [...svg.querySelectorAll('text')].map(t => Number.parseFloat(getComputedStyle(t).fontSize)).filter(Number.isFinite);
        out.push({
          viewBox: vb && vb.width ? `${vb.width}x${vb.height}` : 'none',
          rendered: Math.round(rect.width),
          scale: vb && vb.width ? Math.round((rect.width / vb.width) * 1000) / 1000 : null,
          minFont: sizes.length ? Math.min(...sizes) : null,
          maxFont: sizes.length ? Math.max(...sizes) : null,
          texts: sizes.length,
          mermaid: !!svg.closest('[data-mermaid-code]'),
          caption,
        });
      }
      return out;
    }""")
    print(f"route={route} viewport={width}")
    for r in rows:
        eff_min = None if r["scale"] is None or r["minFont"] is None else round(r["minFont"] * r["scale"], 1)
        eff_max = None if r["scale"] is None or r["maxFont"] is None else round(r["maxFont"] * r["scale"], 1)
        print(f"  vb={r['viewBox']:>12} rendered={r['rendered']:>5} scale={r['scale']} font={r['minFont']}-{r['maxFont']} eff={eff_min}-{eff_max} mermaid={r['mermaid']} :: {r['caption']}")
    browser.close()

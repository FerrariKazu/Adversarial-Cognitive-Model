"""Locate SVGs on a route and report their origin (class chain, closest figure)."""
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
        const chain = [];
        let node = svg.parentElement;
        for (let i = 0; node && i < 6; i++, node = node.parentElement) {
          chain.push(node.tagName.toLowerCase() + (node.className && typeof node.className === 'string' ? '.' + node.className.split(/\s+/).filter(Boolean).slice(0, 3).join('.') : ''));
        }
        out.push({
          viewBox: vb && vb.width ? `${vb.width}x${vb.height}` : 'none',
          rendered: Math.round(rect.width) + 'x' + Math.round(rect.height),
          textNodes: svg.querySelectorAll('text').length,
          childTags: [...new Set([...svg.children].map(c => c.tagName.toLowerCase()))].join(','),
          chain: chain.join(' < '),
          sample: (svg.outerHTML || '').slice(0, 240),
        });
      }
      return out;
    }""")
    print(f"route={route} viewport={width}")
    for r in rows:
        print(f"  vb={r['viewBox']:>20} rendered={r['rendered']:>12} texts={r['textNodes']} children={r['childTags']}")
        print(f"      chain: {r['chain']}")
        print(f"      sample: {r['sample']}")
    browser.close()

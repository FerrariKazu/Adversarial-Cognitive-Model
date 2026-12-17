"""Locate KaTeX error nodes and their exact source text on a route."""
import sys
from playwright.sync_api import sync_playwright

JS = """
() => [...document.querySelectorAll('.katex-error')].map(el => {
  const chain = [];
  let node = el;
  for (let i = 0; node && i < 6; i++, node = node.parentElement) {
    chain.push(node.tagName + (node.className ? '.' + String(node.className).split(' ').slice(0, 4).join('.') : ''));
  }
  return {
    text: (el.textContent || '').slice(0, 400),
    chain,
    parentTag: el.parentElement?.tagName,
    parentText: (el.parentElement?.innerText || '').slice(0, 200),
  };
})
"""

route = sys.argv[1] if len(sys.argv) > 1 else "#/doc/96"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main", timeout=60000)
    page.wait_for_timeout(1500)
    errors = page.evaluate(JS)
    print(f"route={route} katex-errors={len(errors)}")
    for e in errors:
        print("-" * 80)
        print("TEXT:", e["text"])
        print("CHAIN:", " < ".join(e["chain"]))
        print("PARENT TEXT:", e["parentText"])
    browser.close()

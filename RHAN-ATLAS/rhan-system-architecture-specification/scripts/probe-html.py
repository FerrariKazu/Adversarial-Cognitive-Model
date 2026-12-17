"""Dump the rendered HTML of the element that contains a given string."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1]
needle = sys.argv[2]
width = int(sys.argv[3]) if len(sys.argv) > 3 else 1440

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 1000})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(1200)
    html = page.evaluate("""(needle) => {
      for (const el of document.querySelectorAll('p')) {
        if (el.textContent && el.textContent.includes(needle)) return el.outerHTML;
      }
      return '(not found)';
    }""", needle)
    print(html[:6000])
    browser.close()

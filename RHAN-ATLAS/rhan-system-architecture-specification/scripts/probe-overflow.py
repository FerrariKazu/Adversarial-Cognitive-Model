"""Locate the element that makes the document wider than the viewport."""
import sys
from playwright.sync_api import sync_playwright

JS_HIDE = """
(selector) => {
  const el = document.querySelector(selector);
  if (!el) return null;
  const prev = el.style.display;
  el.style.display = 'none';
  const width = document.documentElement.scrollWidth;
  el.style.display = prev;
  return width;
}
"""

JS_INFO = """
() => {
  const wide = [...document.querySelectorAll('body *')]
    .map(el => ({
      sel: el.tagName + (el.className ? '.' + String(el.className).split(' ').filter(Boolean).slice(0, 3).join('.') : ''),
      client: el.clientWidth,
      scroll: el.scrollWidth,
      overflowX: getComputedStyle(el).overflowX,
      rect: Math.round(el.getBoundingClientRect().right),
    }))
    .filter(x => x.scroll > x.client + 1 && x.overflowX === 'visible')
    .sort((a, b) => b.scroll - a.scroll)
    .slice(0, 8);
  return {
    innerWidth: window.innerWidth,
    docScroll: document.documentElement.scrollWidth,
    bodyScroll: document.body.scrollWidth,
    bodyClient: document.body.clientWidth,
    htmlOverflowX: getComputedStyle(document.documentElement).overflowX,
    bodyOverflowX: getComputedStyle(document.body).overflowX,
    wide,
  };
}
"""

route = sys.argv[1] if len(sys.argv) > 1 else "#/"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main", timeout=60000)
    page.wait_for_timeout(1200)
    print(page.evaluate(JS_INFO))

    # Hide candidates one at a time; whichever shrinks the document is the owner.
    candidates = page.evaluate(
        """() => [...document.querySelectorAll('body > *, main > *, main section, main article > *')]
             .map((el, i) => ({ i, tag: el.tagName, cls: String(el.className).slice(0, 60),
                                text: (el.innerText || '').slice(0, 50).replace(/\\s+/g, ' ') }))
             .filter(x => x.text)"""
    )
    for c in candidates:
        sel = f"body > *:nth-of-type({c['i'] + 1})" if False else None
    # Simpler: iterate by element handle using nth-child on body children.
    n = page.evaluate("() => document.body.children.length")
    for i in range(n):
        width = page.evaluate(JS_HIDE, f"body > *:nth-child({i + 1})")
        if width is not None and width < 390 + 5:
            label = page.evaluate(
                "(i) => { const el = document.body.children[i]; return el.tagName + ' ' + String(el.className).slice(0,70) + ' :: ' + (el.innerText||'').slice(0,60).replace(/\\s+/g,' '); }",
                i,
            )
            print(f"body child {i + 1}: scrollWidth -> {width}   {label}")
    browser.close()

"""Dump geometry + HTML for a JS element expression, to locate an overflow source."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1]
width = int(sys.argv[2])
expression = sys.argv[3]

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 844})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(500)

    result = page.evaluate("""(expression) => {
      const el = eval(expression);
      if (!el) return { error: 'not found' };
      const vw = window.innerWidth;
      const kids = [...el.querySelectorAll('*')].map(k => {
        const r = k.getBoundingClientRect();
        const cs = getComputedStyle(k);
        return {
          tag: k.tagName,
          cls: String(k.className).slice(0, 60),
          right: Math.round(r.right),
          width: Math.round(r.width),
          display: cs.display,
          overflowX: cs.overflowX,
          position: cs.position,
          whiteSpace: cs.whiteSpace,
          wordBreak: cs.wordBreak,
          overflowWrap: cs.overflowWrap,
          scrollWidth: k.scrollWidth,
          clientWidth: k.clientWidth,
          text: (k.innerText || '').slice(0, 80).replace(/\\s+/g, ' '),
        };
      });
      const elr = el.getBoundingClientRect();
      const cs = getComputedStyle(el);
      return {
        el: { right: Math.round(elr.right), width: Math.round(elr.width), display: cs.display, overflowX: cs.overflowX, position: cs.position, whiteSpace: cs.whiteSpace, wordBreak: cs.wordBreak, overflowWrap: cs.overflowWrap, scrollWidth: el.scrollWidth, clientWidth: el.clientWidth, maxWidth: cs.maxWidth },
        over: kids.filter(k => k.right > vw + 1),
        html: el.outerHTML.slice(0, 3000),
      };
    }""", expression)
    if "error" in result:
        print(result["error"])
    else:
        print("element:", result["el"])
        print("--- descendants with right > viewport ---")
        for k in result["over"][:25]:
            print(" ", k)
        print("--- html ---")
        print(result["html"])
    browser.close()

"""Locate the exact inline text node that overflows an element."""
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
      const out = [];
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const text = node.nodeValue;
        if (!text || !text.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        const rects = [...range.getClientRects()];
        const maxRight = rects.length ? Math.max(...rects.map(r => r.right)) : 0;
        const parent = node.parentElement;
        const cs = parent ? getComputedStyle(parent) : null;
        out.push({
          right: Math.round(maxRight),
          width: rects.length ? Math.round(Math.max(...rects.map(r => r.width))) : 0,
          text: text.slice(0, 70).replace(/\\s+/g, ' '),
          parent: parent ? parent.tagName + '.' + String(parent.className).slice(0, 60) : null,
          overflowWrap: cs ? cs.overflowWrap : null,
          wordBreak: cs ? cs.wordBreak : null,
          whiteSpace: cs ? cs.whiteSpace : null,
        });
      }
      return { elScrollWidth: el.scrollWidth, elClientWidth: el.clientWidth, vw, out: out.filter(o => o.right > vw + 1).concat(out.filter(o => o.right <= vw + 1).slice(0, 5)) };
    }""", expression)
    if "error" in result:
        print(result["error"])
    else:
        print("scrollWidth", result["elScrollWidth"], "clientWidth", result["elClientWidth"], "vw", result["vw"])
        print("--- text nodes past viewport ---")
        for o in result["out"][:20]:
            print(" ", o)
    browser.close()

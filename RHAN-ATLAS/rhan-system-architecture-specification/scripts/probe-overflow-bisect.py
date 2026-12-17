"""Find which element makes the document wider than the viewport by hiding subtrees."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1] if len(sys.argv) > 1 else "#/doc/97"
width = int(sys.argv[2]) if len(sys.argv) > 2 else 390

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 844})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(500)

    result = page.evaluate("""() => {
      const base = document.documentElement.scrollWidth;
      const vw = window.innerWidth;
      const describe = (el) => el.tagName + '.' + String(el.className).slice(0, 70);
      const pathOf = (el) => {
        const parts = [];
        let node = el;
        while (node && node.nodeType === 1 && parts.length < 6) {
          const parent = node.parentElement;
          const index = parent ? [...parent.children].indexOf(node) : 0;
          parts.unshift(node.tagName.toLowerCase() + ':' + index);
          node = parent;
        }
        return parts.join('>');
      };
      // Depth-first: find the deepest element whose removal restores the width.
      const candidates = [...document.querySelectorAll('main *')];
      const hits = [];
      for (const el of candidates) {
        const prev = el.style.display;
        el.style.display = 'none';
        const now = document.documentElement.scrollWidth;
        el.style.display = prev;
        if (now < base) {
          hits.push({ el: describe(el), path: pathOf(el), from: base, to: now, right: Math.round(el.getBoundingClientRect().right), width: Math.round(el.getBoundingClientRect().width), text: (el.innerText||'').slice(0,100).replace(/\\s+/g,' '), html: el.outerHTML.slice(0, 600) });
          if (hits.length > 40) break;
        }
      }
      return { base, vw, hits };
    }""")
    print("base scrollWidth", result["base"], "viewport", result["vw"])
    for h in result["hits"]:
        print(" ", h["el"], h["path"], "from", h["from"], "to", h["to"])
        print("    text:", h["text"])
        print("    html:", h["html"][:500])
    browser.close()

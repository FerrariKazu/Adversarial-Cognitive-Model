"""Report the outermost elements whose right edge exceeds the viewport."""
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
      const vw = window.innerWidth;
      const overflowing = [...document.querySelectorAll('body *')].filter(el => {
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.right > vw + 1;
      });
      // Outermost = an overflowing element whose parent is NOT overflowing.
      const set = new Set(overflowing);
      const outermost = overflowing.filter(el => !set.has(el.parentElement));
      const describe = (el) => {
        const cs = getComputedStyle(el);
        return {
          tag: el.tagName,
          cls: String(el.className).slice(0, 90),
          right: Math.round(el.getBoundingClientRect().right),
          width: Math.round(el.getBoundingClientRect().width),
          position: cs.position,
          overflowX: cs.overflowX,
          display: cs.display,
          whiteSpace: cs.whiteSpace,
          clientWidth: el.clientWidth,
          scrollWidth: el.scrollWidth,
          parent: el.parentElement ? el.parentElement.tagName + '.' + String(el.parentElement.className).slice(0,50) : null,
          text: (el.innerText || '').slice(0, 70).replace(/\\s+/g, ' '),
        };
      };
      return {
        vw,
        scrollW: document.documentElement.scrollWidth,
        bodyScrollW: document.body.scrollWidth,
        outermost: outermost.map(describe),
        katexDisplay: [...document.querySelectorAll('.katex-display')].map(el => ({
          right: Math.round(el.getBoundingClientRect().right),
          width: Math.round(el.getBoundingClientRect().width),
          clientWidth: el.clientWidth,
          scrollWidth: el.scrollWidth,
          position: getComputedStyle(el).position,
        })).filter(x => x.scrollWidth > x.clientWidth + 1),
        mathDisplay: [...document.querySelectorAll('.math-display')].map(el => ({
          right: Math.round(el.getBoundingClientRect().right),
          width: Math.round(el.getBoundingClientRect().width),
          clientWidth: el.clientWidth,
          scrollWidth: el.scrollWidth,
          position: getComputedStyle(el).position,
        })),
      };
    }""")
    print("viewport", result["vw"], "documentElement.scrollWidth", result["scrollW"], "body.scrollWidth", result["bodyScrollW"])
    print("--- outermost overflowing elements ---")
    for r in result["outermost"]:
        print(json.dumps(r, indent=2) if False else r)
    print("--- .katex-display with internal overflow ---")
    for r in result["katexDisplay"][:8]:
        print(" ", r)
    print("--- .math-display ---")
    for r in result["mathDisplay"][:8]:
        print(" ", r)
    browser.close()

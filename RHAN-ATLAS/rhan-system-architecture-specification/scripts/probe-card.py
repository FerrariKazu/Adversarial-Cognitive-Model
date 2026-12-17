"""Diagnose a specific card and the floating search affordance on a route."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1] if len(sys.argv) > 1 else "#/architecture-atlas"
needle = sys.argv[2] if len(sys.argv) > 2 else "Re-identification is a hypothesis"
width = int(sys.argv[3]) if len(sys.argv) > 3 else 1440
out = sys.argv[4] if len(sys.argv) > 4 else "/tmp/opencode/card.png"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 1000})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(1200)

    # 1. The floating search affordance: is it fixed, and does it overlap text?
    overlays = page.evaluate("""() => {
      const out = [];
      for (const el of document.querySelectorAll('button, a, [role=button]')) {
        const txt = (el.innerText || '').trim().replace(/\\s+/g, ' ');
        if (!txt || txt.length > 60) continue;
        const cs = getComputedStyle(el);
        if (cs.position !== 'fixed' && cs.position !== 'sticky') continue;
        const r = el.getBoundingClientRect();
        out.push({
          text: txt.slice(0, 50),
          position: cs.position,
          z: cs.zIndex,
          top: Math.round(r.top), left: Math.round(r.left),
          w: Math.round(r.width), h: Math.round(r.height),
        });
      }
      return out;
    }""")
    print("fixed/sticky controls:")
    for o in overlays:
        print("  ", o)

    # 2. The card that holds the needle text.
    handle = page.evaluate_handle("""(needle) => {
      for (const el of document.querySelectorAll('h4, h3, strong, p, div, span')) {
        if (el.textContent && el.textContent.trim().startsWith(needle)) {
          let node = el;
          for (let i = 0; node && i < 6; i++, node = node.parentElement) {
            const cls = typeof node.className === 'string' ? node.className : '';
            if (/rounded|border/.test(cls) && node.getBoundingClientRect().height > 40) return node;
          }
          return el;
        }
      }
      return null;
    }""", needle)
    element = handle.as_element()
    if element is None:
        print(f"card containing {needle!r} not found")
    else:
        element.scroll_into_view_if_needed()
        page.wait_for_timeout(300)
        element.screenshot(path=out)
        print(f"saved card -> {out}")
        info = element.evaluate("""el => {
          const cs = getComputedStyle(el);
          const codes = [...el.querySelectorAll('code')].map(c => {
            const r = c.getBoundingClientRect();
            const cr = cs.fontSize;
            return { text: c.textContent.slice(0, 30), fontSize: getComputedStyle(c).fontSize,
                     lineHeight: getComputedStyle(c).lineHeight,
                     h: Math.round(r.height), top: Math.round(r.top), left: Math.round(r.left),
                     w: Math.round(r.width), overflow: getComputedStyle(c).overflow };
          });
          return { cls: el.className, fontSize: cs.fontSize, lineHeight: cs.lineHeight, codes };
        }""")
        print("card info:", info.get("cls"))
        for c in info.get("codes", []):
            print("   code:", c)

    browser.close()

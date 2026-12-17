"""Bisect which KaTeX layer causes the page to overflow."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1] if len(sys.argv) > 1 else "#/doc/97"
width = int(sys.argv[2]) if len(sys.argv) > 2 else 390

PATCHES = {
    "baseline": "",
    "hide-katex-mathml": ".katex-mathml { display: none !important; }",
    "hide-katex-html": ".katex-html { display: none !important; }",
    "katex-display-static-off": ".katex-display { position: relative !important; }",
    "hide-katex-mathml-and-position": ".katex-mathml { display: none !important; } .katex-display, .math-display, .math-inline { position: relative !important; }",
    "mathml-zero-size": ".katex-mathml { width: 0 !important; height: 0 !important; }",
    "mathml-contain": ".katex-mathml { contain: size layout paint !important; width: 1px !important; height: 1px !important; }",
}

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for label, css in PATCHES.items():
        page = browser.new_page(viewport={"width": width, "height": 844})
        page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
        page.wait_for_selector("main")
        page.wait_for_timeout(400)
        if css:
            page.add_style_tag(content=css)
            page.wait_for_timeout(300)
        sw = page.evaluate("() => document.documentElement.scrollWidth")
        print(f"{label:32s} scrollWidth={sw}")
        page.close()
    browser.close()

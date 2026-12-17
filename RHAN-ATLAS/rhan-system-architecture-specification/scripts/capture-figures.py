"""Capture a screenshot of every figure on a route."""
import sys
from playwright.sync_api import sync_playwright

route = sys.argv[1] if len(sys.argv) > 1 else "#/fl-rbpf-spec"
width = int(sys.argv[2]) if len(sys.argv) > 2 else 1440
out_dir = sys.argv[3] if len(sys.argv) > 3 else "audit/figures"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": width, "height": 1000})
    page.goto("http://127.0.0.1:4173/" + route, wait_until="domcontentloaded")
    page.wait_for_selector("main")
    page.wait_for_timeout(1500)
    figures = page.query_selector_all("figure")
    print(f"route={route} viewport={width} figures={len(figures)}")
    for index, figure in enumerate(figures):
        caption = figure.query_selector("figcaption")
        title = (caption.inner_text() or "").strip().replace("\n", " ")[:70] if caption else f"figure-{index}"
        path = f"{out_dir}/{route.lstrip('#/').replace('/', '-') or 'home'}-{index:02d}.png"
        figure.screenshot(path=path)
        print(f"  {path} :: {title}")
    browser.close()

"""Determine which characters break a Mermaid sequence-diagram message label."""
from playwright.sync_api import sync_playwright

JS = """
async (c) => {
  try {
    mermaid.initialize({ startOnLoad: false, securityLevel: 'strict' });
    const out = await mermaid.render('probe-' + Math.random().toString(36).slice(2), c);
    return { ok: true, length: out.svg.length };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}
"""

TEMPLATE = """sequenceDiagram
  actor A
  participant B
  A ->> B: prefix {ch} suffix
"""

CHARS = list(";#<>&\"|\\%@~^+=:!?@*`~[]{}()<>/,\"'._&%$#@")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()
    page.add_script_tag(path="node_modules/mermaid/dist/mermaid.min.js")
    broken = []
    for ch in CHARS:
        code = TEMPLATE.replace("{ch}", ch)
        result = page.evaluate(JS, code)
        if not result["ok"]:
            broken.append(ch)
            print(f"  BREAKS {ch!r}: {result['error'].splitlines()[0][:150]}")
    print("\nbreaking characters:", "".join(dict.fromkeys(broken)) or "(none)")
    browser.close()

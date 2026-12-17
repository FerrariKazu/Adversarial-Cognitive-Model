"""Narrow the Atlas sequence failure to a single construct."""
import json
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

BASE = """sequenceDiagram
  autonumber
  actor Trigger as "Revision trigger"
  participant Ledger as "Factor ledger"
  participant SS7 as "Belief engine"
  Trigger ->> Ledger: arrive
  Ledger -->> SS7: factors
  SS7 -->> Trigger: revised posterior (confidence may drop)
"""

VARIANTS = {
    "baseline (Trigger as target)": BASE,
    "renamed target": BASE.replace("SS7 -->> Trigger:", "SS7 -->> RevTrigger:").replace(
        'actor Trigger as', "actor RevTrigger as"
    ),
    "target without parens": BASE.replace(
        "revised posterior (confidence may drop)", "revised posterior"
    ),
    "Trigger as source only": BASE.replace(
        "  SS7 -->> Trigger: revised posterior (confidence may drop)\n", ""
    ),
    "participant not actor": BASE.replace("actor Trigger as", "participant Trigger as"),
    "self-message on Trigger": BASE.replace(
        "  SS7 -->> Trigger: revised posterior (confidence may drop)\n",
        "  Trigger -->> Trigger: revised posterior (confidence may drop)\n",
    ),
}


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.add_script_tag(path="node_modules/mermaid/dist/mermaid.min.js")
        for name, candidate in VARIANTS.items():
            result = page.evaluate(JS, candidate)
            print(f"{name:32s} {'OK' if result['ok'] else 'FAIL'}")
            if not result["ok"]:
                print("      ", result["error"].splitlines()[0][:220])
        browser.close()


if __name__ == "__main__":
    main()

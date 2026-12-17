"""Bisect a Mermaid sequence diagram under the site's strict render config."""
import json
import sys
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


def main(path):
    err = json.load(open(path))["routes"]
    entry = next(x for x in err if x["route"] == "#/architecture-atlas" and x["failedMermaid"])
    raw = entry["failedMermaid"][0]["error"]
    code = "sequenceDiagram\n" + raw.split("sequenceDiagram\n", 1)[1]

    variants = {"original": code}
    lines = code.splitlines()
    for i, line in enumerate(lines):
        variants[f"drop-line-{i + 1}"] = "\n".join(lines[:i] + lines[i + 1 :])
    variants["no-parens"] = code.replace("(", "").replace(")", "")
    variants["no-emdash"] = code.replace("—", "-")
    variants["no-unicode"] = code.replace("τ", "tau").replace("≤", "<=").replace("—", "-")
    variants["no-plus"] = code.replace(" + ", " and ")
    variants["no-slash"] = code.replace("/", " or ")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.add_script_tag(path="node_modules/mermaid/dist/mermaid.min.js")
        for name, candidate in variants.items():
            result = page.evaluate(JS, candidate)
            status = "OK" if result["ok"] else "FAIL"
            print(f"{name:24s} {status}")
            if not result["ok"]:
                first = result["error"].splitlines()
                print("   ", " | ".join(first[:3])[:300])
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "audit/browser/results.json")

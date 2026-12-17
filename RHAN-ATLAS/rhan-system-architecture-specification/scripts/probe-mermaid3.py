"""Prefix-bisect the real Atlas sequence diagram to the minimal failing construct."""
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


def extract(path):
    routes = json.load(open(path))["routes"]
    entry = next(x for x in routes if x["route"] == "#/architecture-atlas" and x["failedMermaid"])
    raw = entry["failedMermaid"][0]["error"]
    return "sequenceDiagram\n" + raw.split("sequenceDiagram\n", 1)[1]


def main(path):
    code = extract(path)
    lines = code.splitlines()
    print("=== full code ===")
    for i, line in enumerate(lines):
        print(f"{i + 1:3d} {line}")
    print("=== end ===\n")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.add_script_tag(path="node_modules/mermaid/dist/mermaid.min.js")

        def ok(candidate):
            return page.evaluate(JS, candidate)["ok"]

        # Prefix bisect: smallest prefix that fails.
        first_fail = None
        for k in range(2, len(lines) + 1):
            candidate = "\n".join(lines[:k])
            if not ok(candidate):
                first_fail = k
                break
        print("smallest failing prefix ends at line:", first_fail)

        prefix = lines[:first_fail]
        # Now remove one line at a time from the prefix and retest.
        for i in range(len(prefix) - 1):
            candidate = "\n".join(prefix[:i] + prefix[i + 1 :])
            verdict = "OK" if ok(candidate) else "FAIL"
            print(f"without line {i + 1:3d}: {verdict}   {prefix[i].strip()[:90]}")

        browser.close()


if __name__ == "__main__":
    main("audit/browser/results.json")

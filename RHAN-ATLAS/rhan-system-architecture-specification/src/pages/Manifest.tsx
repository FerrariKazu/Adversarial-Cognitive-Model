import { useState } from "react";
import { DOCS, MANIFEST, MANIFEST_TEXT } from "../lib/docs";

async function sha256(text: string): Promise<string> {
  const buf = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

type Status = "idle" | "ok" | "fail" | "nondoc";

const isMd = (file: string) => file.endsWith(".md");

export default function Manifest({ go }: { go: (p: string) => void }) {
  const [results, setResults] = useState<Record<string, Status>>({});
  const [busy, setBusy] = useState(false);
  const [unavailable, setUnavailable] = useState(false);

  const verify = async () => {
    if (typeof crypto === "undefined" || !crypto.subtle) {
      setUnavailable(true);
      return;
    }
    setBusy(true);
    const out: Record<string, Status> = {};
    for (const e of MANIFEST) {
      const doc = DOCS.find((d) => d.file === e.file);
      if (!doc) {
        // Non-md artifacts (JSON reports, fixtures, harness scripts, caches)
        // have no doc page in this viewer; they cannot be verified here and
        // are not failures. Verify them on disk with sha256sum -c.
        out[e.file] = isMd(e.file) ? "fail" : "nondoc";
        continue;
      }
      out[e.file] = (await sha256(doc.content)) === e.hash ? "ok" : "fail";
    }
    setResults(out);
    setBusy(false);
  };

  const okCount = Object.values(results).filter((s) => s === "ok").length;
  const mdCount = MANIFEST.filter((e) => isMd(e.file)).length;
  const artifactCount = MANIFEST.length - mdCount;
  const checked = Object.keys(results).length > 0;

  return (
    <div className="mx-auto max-w-5xl px-5 pb-24 pt-10 sm:px-8">
      <h1 className="text-3xl font-semibold text-white sm:text-4xl">MANIFEST.sha256</h1>
      <p className="mt-3 max-w-3xl leading-7 text-slate-400">
        SHA-256 digests of every document in <code className="rounded bg-slate-800 px-1.5 text-cyan-200">RHAN-ATLAS/</code>.
        The viewer can recompute each digest in your browser from the exact document text it is displaying and compare it with the
        manifest, so the blueprint you are reading is verifiably the blueprint that was signed off. Only the {mdCount}{" "}
        blueprint documents carry a doc page here; the remaining {artifactCount} manifest entries are artifacts (JSON reports,
        fixtures, harness scripts) with no page to render — verify those on disk with{" "}
        <code className="rounded bg-slate-800 px-1.5 text-cyan-200">sha256sum -c MANIFEST.sha256</code>.
      </p>

      <div className="mt-6 flex flex-wrap items-center gap-4">
        <button
          onClick={verify}
          disabled={busy}
          className="rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
        >
          {busy ? "Verifying…" : `Verify ${mdCount} doc pages in browser`}
        </button>
        {checked && (
          <span
            className={`rounded-full px-3 py-1 text-sm font-medium ${
              okCount === mdCount ? "bg-emerald-500/15 text-emerald-300" : "bg-rose-500/15 text-rose-300"
            }`}
          >
            {okCount} / {mdCount} doc pages verified
          </span>
        )}
        {unavailable && (
          <span className="text-sm text-amber-300">
            In-browser hashing needs a secure context (https or localhost). Verify with <code>sha256sum -c MANIFEST.sha256</code>.
          </span>
        )}
      </div>

      <div className="mt-8 overflow-hidden rounded-xl border border-slate-800">
        {MANIFEST.map((e, i) => {
          const doc = DOCS.find((d) => d.file === e.file);
          const st = results[e.file];
          return (
            <button
              key={e.file}
              onClick={() => doc && go(`/doc/${doc.num}`)}
              className={`grid w-full gap-1 px-4 py-2.5 text-left text-sm transition hover:bg-slate-900 sm:grid-cols-[minmax(0,1fr)_auto] sm:gap-4 ${
                i % 2 ? "bg-slate-900/40" : "bg-slate-950"
              }`}
            >
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className="truncate font-mono text-[13px] text-slate-200">{e.file}</span>
                <span className="truncate font-mono text-[11px] text-slate-500">{e.hash}</span>
              </span>
              <span className="self-center text-xs">
                {st === "ok" && <span className="text-emerald-400">✔ match</span>}
                {st === "fail" && <span className="text-rose-400">✘ mismatch</span>}
                {st === "nondoc" && <span className="text-slate-500">artifact — verify on disk</span>}
                {!st && <span className="text-slate-600">not checked</span>}
              </span>
            </button>
          );
        })}
      </div>

      <h2 className="mb-3 mt-10 text-lg font-semibold text-white">Raw manifest</h2>
      <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-4 text-[11px] leading-relaxed text-slate-400">
        {MANIFEST_TEXT}
      </pre>
    </div>
  );
}
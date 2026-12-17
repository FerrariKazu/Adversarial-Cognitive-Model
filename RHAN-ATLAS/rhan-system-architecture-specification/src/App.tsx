import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Home from "./pages/Home";
import Reader from "./pages/Reader";
import Manifest from "./pages/Manifest";
import Diagrams from "./pages/Diagrams";
import Demonstrations from "./pages/Demonstrations";
import FlRBPFSpec from "./pages/FlRBPFSpec";
import ArchitectureAtlas from "./pages/ArchitectureAtlas";
import Glossary from "./pages/Glossary";
import { DOCS, getDoc, search } from "./lib/docs";
import { getGateCounts, getStatusSnapshot } from "./lib/status";

const CONCEPT_AREAS: { id: string; title: string; categories: string[] }[] = [
  { id: "charter", title: "1. Overview & Charter", categories: ["ROOT", "00_PROJECT_CHARTER", "01_REPOSITORY_AUDIT"] },
  { id: "arch", title: "2. System Architecture", categories: ["02_SYSTEM_ARCHITECTURE"] },
  { id: "perception", title: "3. Perception & Evidence", categories: ["03_PERCEPTION", "04_OBSERVATION_AND_EVIDENCE"] },
  { id: "inference", title: "4. Probabilistic Inference", categories: ["05_PROBABILISTIC_INFERENCE"] },
  { id: "belief", title: "5. Belief & World Model", categories: ["06_BELIEF_AND_WORLD_MODEL"] },
  { id: "adaptive", title: "6. Adaptive & Causal", categories: ["07_ADAPTIVE_INTELLIGENCE", "08_CAUSAL_REASONING"] },
  { id: "memory", title: "7. Memory & Training", categories: ["09_MEMORY", "10_TRAINING"] },
  { id: "engineering", title: "8. Engineering & Schemas", categories: ["11_SOFTWARE_ENGINEERING", "12_SCHEMAS"] },
  { id: "validation", title: "9. Audit, Validation & Roadmap", categories: ["13_AUDIT_AND_REPRODUCIBILITY", "14_VALIDATION", "15_IMPLEMENTATION_ROADMAP"] },
  { id: "decisions", title: "10. ADRs, Research & Examples", categories: ["16_ARCHITECTURE_DECISIONS", "17_RESEARCH_TRACEABILITY", "18_REFERENCE_EXAMPLES", "19_LIMITATIONS_AND_DEFERRED_CAPABILITIES"] },
];

function usePath() {
  const read = () => window.location.hash.replace(/^#/, "") || "/";
  const [path, setPath] = useState(read);
  useEffect(() => {
    const onChange = () => setPath(read());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const go = useCallback((p: string) => {
    window.location.hash = p;
  }, []);
  return { path, go };
}

export default function App() {
  const { path, go } = usePath();
  const statusSnapshot = getStatusSnapshot();
  const gateCounts = getGateCounts();
  const [menuOpen, setMenuOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [focus, setFocus] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return localStorage.getItem("rhan-theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("theme-light", theme === "light");
    try {
      localStorage.setItem("rhan-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const hits = useMemo(() => search(query), [query]);

  useEffect(() => {
    setMenuOpen(false);
  }, [path]);

  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setFocus(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        (boxRef.current?.querySelector("input") as HTMLInputElement | null)?.focus();
      }
    };
    document.addEventListener("mousedown", onClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onClick);
      document.removeEventListener("keydown", onKey);
    };
  }, []);

  const docMatch = /^\/doc\/(\d+)$/.exec(path);
  const doc = docMatch ? getDoc(docMatch[1]) : undefined;

  const activeAreaId = useMemo(() => {
    if (!doc) return "charter";
    return CONCEPT_AREAS.find((a) => a.categories.includes(doc.category))?.id ?? "charter";
  }, [doc]);

  const [expandedAreas, setExpandedAreas] = useState<Record<string, boolean>>({ charter: true });

  useEffect(() => {
    if (doc) {
      setExpandedAreas((prev) => ({ ...prev, [activeAreaId]: true }));
    }
  }, [doc, activeAreaId]);

  const toggleArea = (id: string) => {
    setExpandedAreas((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  let page;
  if (doc) page = <Reader doc={doc} go={go} />;
  else if (path === "/fl-rbpf-spec") page = <FlRBPFSpec go={go} />;
  else if (path === "/architecture-atlas") page = <ArchitectureAtlas go={go} />;
  else if (path === "/glossary") page = <Glossary go={go} />;
  else if (path === "/manifest") page = <Manifest go={go} />;
  else if (path === "/diagrams") page = <Diagrams go={go} />;
  else if (path === "/demonstrations") page = <Demonstrations />;
  else page = <Home go={go} />;

  useEffect(() => {
    if (!doc) window.scrollTo(0, 0);
  }, [path, doc]);

  const navItem = (active: boolean) =>
    `block w-full rounded-md px-2.5 py-1.5 text-left text-[13px] leading-5 transition ${
      active ? "bg-cyan-500/10 text-cyan-300 font-medium" : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
    }`;

  const sidebar = (
    <nav className="space-y-4 pb-10">
      <div className="space-y-0.5">
        <button onClick={() => go("/")} className={navItem(path === "/")}>
          ◆ Overview
        </button>
        <button onClick={() => go("/architecture-atlas")} className={navItem(path === "/architecture-atlas")}>
          ◆ Architecture Atlas
        </button>
        <button onClick={() => go("/glossary")} className={navItem(path === "/glossary")}>
          ◆ Glossary & Codes
        </button>
        <button onClick={() => go("/fl-rbpf-spec")} className={navItem(path === "/fl-rbpf-spec")}>
          ◆ FL-RBPF Spec
        </button>
        <button onClick={() => go("/diagrams")} className={navItem(path === "/diagrams")}>
          ◇ Diagram Gallery
        </button>
        <button onClick={() => go("/demonstrations")} className={navItem(path === "/demonstrations")}>
          ▸ Demonstrations
        </button>
        <button onClick={() => go("/manifest")} className={navItem(path === "/manifest")}>
          ✓ MANIFEST.sha256
        </button>
      </div>

      <div className="border-t border-slate-800/80 pt-3">
        <div className="mb-2 px-2.5 text-[11px] font-semibold uppercase tracking-widest text-slate-500">
          10 Concept Areas
        </div>
        <div className="space-y-1">
          {CONCEPT_AREAS.map((area) => {
            const areaDocs = DOCS.filter((d) => area.categories.includes(d.category));
            const isOpen = !!expandedAreas[area.id];
            const hasActive = !!doc && area.categories.includes(doc.category);
            return (
              <div key={area.id}>
                <button
                  type="button"
                  onClick={() => toggleArea(area.id)}
                  className={`flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-left text-xs font-semibold transition ${
                    hasActive ? "text-cyan-300" : "text-slate-300 hover:bg-slate-900"
                  }`}
                >
                  <span className="truncate">{area.title}</span>
                  <span className="ml-2 shrink-0 font-mono text-[11px] text-slate-500">
                    {isOpen ? "−" : "+"} {areaDocs.length}
                  </span>
                </button>
                {isOpen && (
                  <div className="mt-0.5 space-y-0.5 pl-2">
                    {areaDocs.map((d) => (
                      <button key={d.num} onClick={() => go(`/doc/${d.num}`)} className={navItem(doc?.num === d.num)}>
                        <span className="block truncate">{d.title}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </nav>
  );

  return (
    <div className="min-h-screen bg-slate-950 text-slate-300">
      <header className="sticky top-0 z-40 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="flex h-14 items-center gap-3 px-4">
          <button
            className="rounded-md p-2 text-slate-400 hover:bg-slate-900 lg:hidden"
            onClick={() => setMenuOpen((v) => !v)}
            aria-label="Toggle navigation"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M4 6h16M4 12h16M4 18h16" />
            </svg>
          </button>
          <button onClick={() => go("/")} className="flex shrink-0 items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-cyan-400 text-xs font-bold text-slate-950">
              R
            </span>
            <span className="text-sm font-semibold tracking-wide text-white">RHAN</span>
            <span className="hidden text-sm text-slate-500 sm:inline">Visual Perception Architecture</span>
          </button>

          <div ref={boxRef} className="relative ml-auto w-full max-w-xs sm:max-w-sm">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onFocus={() => setFocus(true)}
              placeholder="Search docs…  ⌘K"
              aria-label="Search the dossier"
              className="w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-sm text-slate-200 placeholder-slate-600 outline-none focus:border-cyan-500/60"
            />
            {focus && query.trim().length > 1 && (
              <div className="absolute right-0 top-11 max-h-[70vh] w-[min(34rem,92vw)] overflow-y-auto rounded-xl border border-slate-800 bg-slate-950 p-1.5 shadow-2xl">
                {hits.length === 0 && <div className="p-3 text-sm text-slate-500">No matches</div>}
                {hits.map((h) => (
                  <button
                    key={h.doc.num}
                    onClick={() => {
                      go(`/doc/${h.doc.num}`);
                      setQuery("");
                      setFocus(false);
                    }}
                    className="block w-full rounded-lg p-2.5 text-left hover:bg-slate-900"
                  >
                    <div className="flex items-baseline gap-2">
                      <span className="text-sm font-medium text-white">{h.doc.title}</span>
                      <span className="ml-auto text-[11px] text-slate-600">{h.score} hits</span>
                    </div>
                    <div className="mt-1 line-clamp-2 text-xs leading-5 text-slate-500">{h.snippet}</div>
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            className="shrink-0 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-cyan-500 hover:text-cyan-300"
            aria-label="Toggle light or dark theme"
          >
            {theme === "dark" ? "☀ Light" : "☾ Dark"}
          </button>
        </div>
      </header>

      <div className="flex">
        <aside className="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-72 shrink-0 overflow-y-auto border-r border-slate-900 px-3 py-5 lg:block">
          {sidebar}
        </aside>

        {menuOpen && (
          <div className="fixed inset-x-0 bottom-0 top-14 z-30 overflow-y-auto bg-slate-950 px-4 py-5 lg:hidden">{sidebar}</div>
        )}

        <main className="min-w-0 flex-1">{page}</main>
      </div>

      <footer className="border-t border-slate-900 px-6 py-6 text-center text-xs leading-6 text-slate-500">
        RHAN-ATLAS viewer · Acceptance Matrix v{statusSnapshot.acceptanceVersion} ({statusSnapshot.acceptanceDate}) · {gateCounts.pass} gates passed · {gateCounts.fail} failed · {gateCounts.notrun} not run
      </footer>
    </div>
  );
}

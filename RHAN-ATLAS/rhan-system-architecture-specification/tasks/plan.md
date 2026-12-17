# RHAN portal overhaul plan

## Goal

Make the portal a deterministic, readable view of RHAN-ATLAS: current source documents and gate status, KaTeX for mathematical notation, valid diagrams, honest illustrations on every document page, and a focused FL-RBPF page. Normative Markdown, ADRs, implementation code, and gate outcomes are out of scope.

## Architecture decisions

- Generate `src/lib/generated-docs.ts` from the blueprint on every build; support a read-only freshness check.
- Keep one gate/capability selector in `src/lib/status.ts`; pages never own gate verdicts.
- Use shared `MathText`, `TechnicalBlock`, `IllustrationFigure`, and Mermaid renderer components.
- Use semantic HTML for new process figures so labels wrap and KaTeX works. Reserve SVG for artwork that needs vector geometry.
- Give every reader route a document-derived section map. It is navigational, not a fabricated subsystem data flow.
- Keep one restrained visual palette and direct labels. No decorative gradients, clipped fixed-height SVGs, or unregistered source citations.

## Ordered slices

1. Reproduce current failures with generator, status, math, and Mermaid tests.
2. Implement deterministic docs generation and centralize gate status.
3. Add shared math/technical-block rendering and fix both Mermaid generators.
4. Add consistent illustration chrome and repair all existing figure source links/SVG IDs.
5. Rewrite GateDependency, MemoryHierarchy, and TrainingDataFlow from canonical ATLAS sources.
6. Overhaul FL-RBPF composition and add document maps to all reader pages.
7. Regenerate, typecheck, unit-test, build, validate every Mermaid diagram, and run browser/visual QA.

## Acceptance

- The generated bundle exactly matches the blueprint and is reproducible; freshness check passes.
- All pages report the same Acceptance Matrix version and G0–G3 PASS / G4 FAIL / G5–G9 NOT RUN.
- Math specification blocks and inline mathematical identifiers render through KaTeX or explicit readable notation.
- No Mermaid parse errors, invalid source links, duplicate SVG IDs, or HTML controls inside SVG.
- Batch 6 depicts gates, memory, and training from canonical ATLAS documents.
- Every document route has a content-derived figure; FL-RBPF figures render on desktop and mobile.
- Tests, typecheck, production build, and browser console checks pass; remaining visual-QA limits are reported explicitly.

## Risks

- Plain-text mathematical notation is not LaTeX. Conversion must be conservative, with source text available and tests for common RHAN forms.
- Arbitrary ASCII schematics cannot be safely converted into semantic system diagrams. Preserve their notation in a readable source pane instead of inventing topology.
- Browser coverage is much broader than the previous portal tests. Full-route evidence is required before claiming acceptance.

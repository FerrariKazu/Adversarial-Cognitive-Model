# RHAN portal figure contract

## Audience and destination

Technical readers browsing the RHAN-ATLAS web portal at 390 px and desktop widths. These are web illustrations, not print publication figures. The dark portal background is intentional; it is not a print-style exception claim.

## Claim and reading order

Each figure makes one claim, has one primary reading order, and names its source. Document maps show section structure only. Process figures use input → transformation → evidence/state. Gate figures distinguish execution permission from cumulative acceptance.

## Evidence and provenance

- Normative content comes from the current ATLAS Markdown bundle.
- Gate state comes only from `src/lib/status.ts` and the current Acceptance Matrix.
- The unregistered `RHAN_FULL_VISION_ARCHITECTURE` dossier is not cited as authority.
- Uncertain or open contracts are labelled open; figures never settle them visually.
- Captions are concise and explanatory. Every figure has a text alternative.

## Visual grammar

- Three to five major stages per figure; related stages share a labelled group.
- Direct labels, no detached decorative legends.
- Solid arrows for primary flow; dashed arrows for conditional/control paths.
- Cyan marks input/infrastructure, violet models, amber execution/caution, green verified states, rose failures. Every color also has a text label.
- No decorative gradients, glow, random geometry, tiny SVG paragraphs, or fixed-height empty canvas.
- New process figures use semantic HTML so labels wrap and mathematical labels can use KaTeX.

## Editing and verification

Figures are editable TypeScript/TSX. Shared chrome comes from `IllustrationFigure`; palette values are frozen in `paper-palette.yaml`. Verify at 390 and 1440 px, with browser console checks and an accessible text equivalent.

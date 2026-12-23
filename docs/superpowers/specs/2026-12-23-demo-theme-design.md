# Demo theme: dark purple "neon glass" look for the Streamlit demo

Date: 2026-12-23. Requested by Nourhane; approach chosen by Nourhane.

## Intent

Make the demo (`app/streamlit_app.py`, proposal 12.1, M5) look like the reference mockup
Nourhane supplied: near-black background with purple glows, a wide futuristic display font,
glass cards with a purple neon border, glowing pill buttons, a top navigation bar and a
numbered "how it works" list. The jury sees the demo first; it should look finished.

## Goals

- Same look as the mockup, as far as Streamlit allows.
- Every behaviour of the demo unchanged: same data, same numbers (all from `forgetme.demo`),
  same live run, same provenance.
- Works with the network off (rehearsal criterion 12.1): fonts and images are local.

## Non-goals

- No new features, no change to `forgetme.demo` or any number shown.
- No pixel-perfect copy of Streamlit's own widgets (menus, tables keep Streamlit's shape).

## Anti-goals

- Copying the mockup's 3D robot head or its brand name: replaced by an original SVG
  (a purple neural network whose right half dissolves into particles: "forgetting").
- Anything loaded from the internet at run time.
- A broken demo before the rehearsals.

## Approaches

1. **Restyle the Streamlit app (chosen by Nourhane).** CSS injected from a theme module,
   `.streamlit/config.toml` dark theme, HTML blocks for nav, hero, cards and steps,
   matplotlib restyled. Low risk, behaviour unchanged; widgets keep Streamlit's shape.
2. Separate HTML/JS front end. Pixel-perfect, but a rebuild and a new test surface before
   the rehearsals.

## Design

- `app/theme.py` (Owner: Nourhane): palette, bundled fonts (Orbitron for titles, Nunito Sans
  for text, OFL, from @fontsource, embedded as base64 `@font-face`), the CSS string, HTML
  helpers (nav, hero, stat cards, steps, section title), the hero SVG, a matplotlib style.
- `app/fonts/`: the woff2 files and their OFL licence.
- `.streamlit/config.toml`: dark base, purple primary, backgrounds matching the palette.
- `app/streamlit_app.py`: sidebar removed; config selector in the nav bar (searchable pill),
  seed beside the hero; hero with title, sentence, "Unlearn live" pill linking to its
  section, three stat cards from the loaded case (forget set size, models in cache,
  condition); the six demo steps as numbered rows; each existing section in a bordered
  container styled as a glass card; charts recoloured.
- UI text stays in English, as today.
- Tests (`tests/test_app_theme.py`): the CSS and HTML contain no http(s) URL (offline), each
  font file exists and is embedded, helpers escape their text.

## Left to the builder

Exact sizes, glow strengths, breakpoints; wording of small labels.

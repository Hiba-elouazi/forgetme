# Demo Theme Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the Streamlit demo the dark purple neon-glass look of Nourhane's mockup without changing any behaviour or number.

**Architecture:** A new `app/theme.py` holds the palette, embedded fonts, CSS, HTML helpers, the hero SVG and a matplotlib style; `app/streamlit_app.py` calls it; `.streamlit/config.toml` sets Streamlit's dark theme.

**Tech Stack:** Python 3.10+, Streamlit >= 1.35, matplotlib, woff2 fonts from npm `@fontsource/orbitron` and `@fontsource/nunito-sans` (OFL).

**Spec:** `docs/superpowers/specs/2026-12-23-demo-theme-design.md`

## Global Constraints

- Competing version: Hiba's PR #62 (`hiba/demo-frontend`, `app/fm_ui.py`). Both are built, the team picks one; this branch never touches her files and starts from main, so either can merge alone.

- No http(s) URL in any CSS or HTML the app emits: the demo runs with the network off.
- No change to `src/forgetme/` and no change to any number shown; `CODE_VERSION` stays.
- Code, comments, UI text in English; `from __future__ import annotations`; type hints; line length 100.
- Every text read or write passes `encoding="utf-8"` (Linux and Windows).
- New module docstring names its owner: `Owner: Nourhane`.
- No reuse of the mockup's robot image or brand name.
- `ruff check src tests` and `pytest` pass before each commit.

## Review Focus

- Case with no cached model (`case.models` empty): hero and nav still render, then the existing warning and `st.stop()`.
- Config names with `<`, `&` or quotes in labels: helpers must escape text (`html.escape`).
- Narrow window (laptop at 1280 px, projector at 1024 px): hero stacks, nothing clipped.
- Font files missing from a clone: `theme.css()` raises a clear `FileNotFoundError`, tested.
- Light-theme browser setting: the config forces the dark base, so text stays readable.

---

### Task 1: Theme module, fonts and config

**Files:**
- Create: `app/theme.py`, `app/fonts/` (woff2 files + `OFL.txt`), `.streamlit/config.toml`
- Test: `tests/test_app_theme.py`

**Interfaces:**
- Produces, in `app/theme.py`:
  - `PALETTE: dict[str, str]` with keys `bg`, `panel`, `border`, `accent`, `accent_soft`, `text`, `muted`
  - `css() -> str` (full `<style>` block, fonts as base64 `@font-face`)
  - `nav(links: list[tuple[str, str]]) -> str` (label, anchor id)
  - `hero(title: str, sentence: str, cta_label: str, cta_anchor: str) -> str` (includes `hero_svg()`)
  - `hero_svg() -> str`
  - `stat_cards(cards: list[tuple[str, str]]) -> str` (value, label)
  - `steps(items: list[tuple[str, str]]) -> str` (name, description), numbered from 1
  - `section_title(kicker: str, title: str, anchor: str) -> str`
  - `style_axes(fig, ax) -> None` (matplotlib dark style)
  - `SERIES: tuple[str, str]` colours for (never seen, forget set)

- [ ] **Step 1: Write the failing tests**

```python
def test_css_is_offline():          assert "http" not in theme.css()
def test_fonts_embedded():          css = theme.css(); assert css.count("@font-face") >= 3 and "base64," in css
def test_helpers_are_offline():     for out in (theme.nav([("A", "a")]), theme.hero("t", "s", "c", "a"), theme.stat_cards([("1", "x")]), theme.steps([("n", "d")]), theme.section_title("k", "t", "a")): assert "http" not in out.replace("http://www.w3.org/2000/svg", "")
def test_helpers_escape():          assert "&lt;b&gt;" in theme.stat_cards([("<b>", "x")])
def test_steps_numbered():          out = theme.steps([("a", "x"), ("b", "y")]); assert ">1<" in out and ">2<" in out
def test_missing_font_raises(tmp_path, monkeypatch): monkeypatch.setattr(theme, "FONTS", tmp_path); with pytest.raises(FileNotFoundError): theme.css()
def test_config_forces_dark():      assert 'base = "dark"' in (ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
```
Load `app/theme.py` with `importlib.util.spec_from_file_location`; call `theme.css.cache_clear()` if `css` is cached.

- [ ] **Step 2: Run** `pytest tests/test_app_theme.py -q`; expected: errors (module missing).
- [ ] **Step 3: Fetch fonts** with `npm pack @fontsource/orbitron @fontsource/nunito-sans`; copy `orbitron-latin-600-normal.woff2`, `orbitron-latin-800-normal.woff2`, `nunito-sans-latin-400-normal.woff2`, `nunito-sans-latin-700-normal.woff2` and the OFL licence into `app/fonts/`.
- [ ] **Step 4: Implement `app/theme.py`** with palette bg `#07050c`, panel `#140b1f`, border `#3b1f57`, accent `#b14cff`, accent_soft `#7c3aed`, text `#f4effa`, muted `#a59cb3`; Orbitron for h1-h3 and nav logo, Nunito Sans for text; glow = `box-shadow: 0 0 24px rgba(177,76,255,.35)`; bordered containers (`[data-testid="stVerticalBlockBorderWrapper"]`) styled as glass cards; Streamlit header and toolbar hidden; hero is a two-column grid that stacks below 1000 px.
- [ ] **Step 5: Write `.streamlit/config.toml`**: `[theme]` base dark, primaryColor accent, backgroundColor bg, secondaryBackgroundColor panel, textColor text.
- [ ] **Step 6: Run** `pytest tests/test_app_theme.py -q` and `ruff check src tests app`; expected: pass.
- [ ] **Step 7: Commit** `app/theme.py app/fonts .streamlit/config.toml tests/test_app_theme.py`.

### Task 2: Restyle the demo page

**Files:**
- Modify: `app/streamlit_app.py`

**Interfaces:**
- Consumes: everything Task 1 produces; `forgetme.demo` unchanged.

- [ ] **Step 1: Layout.** `st.markdown(theme.css(), unsafe_allow_html=True)` first; nav row = `st.columns([3, 4, 3])` with the config selectbox (label collapsed, placeholder "search config") left, logo centre, links right (Side by side, Losses, Unlearn live, Provenance); seed number input beside the hero; sidebar removed.
- [ ] **Step 2: Hero and cards.** Title "Teach Models To Forget, Audited By Retraining"; stat cards from the case only: `len(case.forget_ids)` examples to forget, `len(case.models)` models in cache, `f"{case.cfg.forget.type} {pct}"` condition; then `theme.steps` with the six steps of `docs/demo.md`.
- [ ] **Step 3: Sections.** Each existing section inside `st.container(border=True)` under `theme.section_title`; anchors `side-by-side`, `losses`, `unlearn`, `provenance`; all existing captions, warnings, errors and logic kept verbatim.
- [ ] **Step 4: Charts.** Histograms and the MRS g plot call `theme.style_axes`; colours from `theme.SERIES` and `PALETTE`.
- [ ] **Step 5: Check by eye.** Train `configs/smoke.yaml` (synthetic, < 1 min), run `streamlit run app/streamlit_app.py` against it, screenshot with Playwright at 1440 and 1024 px; compare with the mockup.
- [ ] **Step 6: Run** `ruff check src tests app` and `pytest -q`; expected: all pass.
- [ ] **Step 7: Commit, push, open the PR** (template; evidence = the two screenshots).

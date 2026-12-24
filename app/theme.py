"""Look of the demo page: dark purple "neon glass" theme. Owner: Nourhane.

Everything here is presentation: palette, fonts embedded as base64 (the demo must run with the
network off, proposal 12.1), the CSS, small HTML helpers, an original hero drawing and a
matplotlib style. No number shown by the demo comes from this module.
"""

from __future__ import annotations

import base64
import functools
import html
from pathlib import Path

FONTS = Path(__file__).resolve().parent / "fonts"
# Robot from the reference mockup, used with its author's permission (Nourhane, 23 Dec 2026).
ROBOT = Path(__file__).resolve().parent / "images" / "robot.png"

PALETTE: dict[str, str] = {
    "bg": "#07050c",
    "panel": "#140b1f",
    "border": "#3b1f57",
    "accent": "#b14cff",
    "accent_soft": "#7c3aed",
    "text": "#f4effa",
    "muted": "#a59cb3",
}
SERIES: tuple[str, str] = ("#8b7fa3", "#d16bff")  # never seen (H_eval), forget set

_FACES = [  # (family, weight, file)
    ("Orbitron", 600, "orbitron-latin-600-normal.woff2"),
    ("Orbitron", 800, "orbitron-latin-800-normal.woff2"),
    ("Nunito Sans", 400, "nunito-sans-latin-400-normal.woff2"),
    ("Nunito Sans", 700, "nunito-sans-latin-700-normal.woff2"),
]


def config_choices(paths) -> list[str]:
    """Config paths as the picker shows them: forward slashes on every OS, so the defaults
    ("configs/e1_mvp.yaml", "configs/e5_random.yaml") are found on Windows too."""
    return sorted(p.as_posix() for p in paths)


def _e(text: object) -> str:
    return html.escape(str(text), quote=True)


def _font_faces() -> str:
    faces = []
    for family, weight, name in _FACES:
        path = FONTS / name
        if not path.is_file():
            raise FileNotFoundError(f"demo font missing: {path}")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        faces.append(f"@font-face{{font-family:'{family}';font-weight:{weight};"
                     f"font-style:normal;font-display:block;"
                     f"src:url(data:font/woff2;base64,{data}) format('woff2');}}")
    return "\n".join(faces)


_CSS = """
:root{--bg:%(bg)s;--panel:%(panel)s;--border:%(border)s;--accent:%(accent)s;
--accent-soft:%(accent_soft)s;--text:%(text)s;--muted:%(muted)s;
--glow:0 0 24px rgba(177,76,255,.35);--display:'Orbitron',sans-serif;
--body:'Nunito Sans',system-ui,sans-serif;}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--bg)!important;}
.stApp{background:
 radial-gradient(900px 520px at 78%% 8%%,rgba(124,58,237,.30),transparent 70%%),
 radial-gradient(700px 600px at 8%% 60%%,rgba(177,76,255,.14),transparent 70%%),
 radial-gradient(800px 500px at 90%% 95%%,rgba(124,58,237,.16),transparent 70%%),
 var(--bg)!important;color:var(--text);}
.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp button,.stApp textarea,
.stMarkdown,[data-testid="stCaptionContainer"]{font-family:var(--body)!important;}
header[data-testid="stHeader"]{background:transparent!important;height:2.6rem;}
[data-testid="stStatusWidget"]{display:flex!important;color:var(--accent)!important;}
[data-testid="stToolbarActions"],[data-testid="stMainMenu"],[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stSidebarCollapsedControl"],#MainMenu,footer{display:none!important;}
.block-container{padding-top:1.4rem!important;max-width:1240px!important;}
h1,h2,h3,.fm-display{font-family:var(--display)!important;letter-spacing:.01em;}
[data-testid="stCaptionContainer"],.stCaption{color:var(--muted)!important;}
a{color:var(--accent);}
/* nav */
.fm-logo{font-family:var(--display);font-weight:800;font-size:1.25rem;text-align:center;
 color:var(--text);padding-top:.35rem;letter-spacing:.04em;}
.fm-logo span{color:var(--accent);text-shadow:0 0 14px rgba(177,76,255,.8);}
.fm-nav{display:flex;gap:1.4rem;justify-content:flex-end;padding-top:.55rem;flex-wrap:wrap;}
.fm-nav a{color:var(--text);text-decoration:none;font-size:.9rem;opacity:.85;}
@media (max-width:1200px){.fm-nav{gap:.9rem;flex-wrap:nowrap;}.fm-nav a{font-size:.8rem;white-space:nowrap;}}
.fm-nav a:hover{color:var(--accent);opacity:1;}
/* inputs as pills */
[data-baseweb="select"]>div,[data-testid="stNumberInputContainer"],
[data-baseweb="input"],[data-testid="stSelectbox"] [role="group"]{background:rgba(20,11,31,.85)!important;border:1px solid var(--border)!important;
 border-radius:999px!important;box-shadow:inset 0 0 12px rgba(177,76,255,.08);}
[data-baseweb="select"]>div:focus-within,[data-baseweb="input"]:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within{
 border-color:var(--accent)!important;box-shadow:var(--glow)!important;}
.st-key-fm-search [role="group"]::before,
.st-key-fm-search [data-baseweb="select"]>div::before{content:"";flex:0 0 16px;align-self:center;width:16px;height:16px;margin-left:.6rem;
 background:no-repeat center/16px url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%%23f4effa' stroke-width='2.2'><circle cx='11' cy='11' r='7'/><path d='M20 20l-3.5-3.5'/></svg>");}
.st-key-fm-seed [data-testid="stNumberInputContainer"]::before{content:"seed";
 color:var(--muted);font-size:.8rem;padding-left:.9rem;align-self:center;}
/* hero */
.fm-hero{display:grid;grid-template-columns:1.15fr .85fr;gap:2rem;align-items:center;
 margin:1.8rem 0 1rem;}
.fm-hero h1{font-size:clamp(2rem,3.6vw,3.25rem);line-height:1.18;font-weight:800;margin:0 0 1rem;
 color:var(--text);padding:0;}
.fm-hero p{color:#d9d0e6;max-width:30rem;font-size:1rem;line-height:1.6;margin:0 0 1.4rem;}
.fm-robot{width:100%%;max-width:460px;display:block;margin:-1.5rem 0 -2rem auto;
 -webkit-mask-image:radial-gradient(ellipse 50%% 66%% at 52%% 42%%,#000 60%%,transparent 100%%);
 mask-image:radial-gradient(ellipse 50%% 66%% at 52%% 42%%,#000 60%%,transparent 100%%);}
/* robot in 3D: slow turn in perspective, float, glow pulse */
.fm-stage{perspective:900px;position:relative;}
.fm-turn{transform-style:preserve-3d;animation:fm-turn 9s ease-in-out infinite,
 fm-float 6s ease-in-out infinite;}
.fm-turn .fm-robot{animation:fm-glow 3s ease-in-out infinite;}
.fm-floor{position:absolute;left:22%%;right:18%%;bottom:-.6rem;height:26px;border-radius:50%%;
 background:radial-gradient(closest-side,rgba(177,76,255,.45),transparent);filter:blur(6px);
 animation:fm-shadow 6s ease-in-out infinite;}
@keyframes fm-turn{0%%,100%%{transform:rotateY(-18deg) rotateX(2deg);}
 50%%{transform:rotateY(18deg) rotateX(-2deg);}}
@keyframes fm-float{0%%,100%%{translate:0 0;}50%%{translate:0 -12px;}}
@keyframes fm-glow{0%%,100%%{filter:brightness(1) saturate(1);}
 50%%{filter:brightness(1.18) saturate(1.35) drop-shadow(0 0 18px rgba(209,107,255,.35));}}
@keyframes fm-shadow{0%%,100%%{opacity:.9;transform:scaleX(1);}50%%{opacity:.5;transform:scaleX(.85);}}
@media (prefers-reduced-motion:reduce){.fm-turn,.fm-turn .fm-robot,.fm-floor{animation:none;}}
.fm-hero svg{width:100%%;height:auto;filter:drop-shadow(0 0 40px rgba(177,76,255,.35));}
@media (max-width:1000px){.fm-hero{grid-template-columns:1fr;}.fm-robot{width:100%%;max-width:460px;display:block;margin:-1.5rem 0 -2rem auto;
 -webkit-mask-image:radial-gradient(ellipse 50%% 66%% at 52%% 42%%,#000 60%%,transparent 100%%);
 mask-image:radial-gradient(ellipse 50%% 66%% at 52%% 42%%,#000 60%%,transparent 100%%);}
.fm-hero svg,.fm-robot{max-width:420px;}}
.fm-pill{display:inline-block;padding:.65rem 1.4rem;border-radius:999px;color:#fff!important;
 text-decoration:none!important;font-weight:700;font-size:.92rem;
 background:linear-gradient(135deg,var(--accent-soft),var(--accent));
 box-shadow:0 0 18px rgba(177,76,255,.55),inset 0 0 10px rgba(255,255,255,.15);
 border:1px solid rgba(255,255,255,.18);transition:box-shadow .2s,transform .2s;}
.fm-pill:hover{box-shadow:0 0 30px rgba(177,76,255,.85);transform:translateY(-1px);}
/* stat cards */
.fm-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1.1rem;
 margin:1.4rem 0 2.2rem;}
.fm-card{position:relative;padding:1.3rem 1.2rem 1.1rem;border-radius:18px;
 background:linear-gradient(160deg,rgba(124,58,237,.30),rgba(20,11,31,.85) 60%%);
 border:1px solid rgba(177,76,255,.45);box-shadow:var(--glow),inset 0 0 22px rgba(177,76,255,.12);}
.fm-card .v{font-family:var(--display);font-size:1.7rem;font-weight:800;color:var(--text);}
.fm-card .l{color:#d9d0e6;font-size:.88rem;margin-top:.35rem;line-height:1.35;}
.fm-check{position:absolute;right:1rem;bottom:1rem;width:26px;height:26px;border-radius:8px;
 background:var(--accent);box-shadow:0 0 14px rgba(177,76,255,.9);display:flex;
 align-items:center;justify-content:center;}
/* section titles */
.fm-kicker{color:var(--muted);font-size:.82rem;margin:2.2rem 0 .3rem;letter-spacing:.03em;}
.stApp h2,.fm-title{font-family:var(--display);font-weight:800;font-size:clamp(1.5rem,2.4vw,2.1rem);
 color:var(--text);margin:0 0 1rem;scroll-margin-top:1rem;}
/* steps */
.fm-steps{display:flex;flex-direction:column;gap:.7rem;margin:.4rem 0 1.4rem;}
.fm-step{display:grid;grid-template-columns:3.2rem 13rem 1fr;align-items:center;gap:1rem;
 padding:.85rem 1.2rem;border-radius:14px;border:1px solid var(--border);
 background:rgba(20,11,31,.55);}
.fm-step:hover{border-color:var(--accent);box-shadow:var(--glow);}
.fm-step .n{font-family:var(--display);font-weight:800;font-size:1.35rem;color:var(--accent);
 text-shadow:0 0 12px rgba(177,76,255,.7);}
.fm-step .t{font-weight:700;color:var(--text);}
.fm-step .d{color:var(--muted);font-size:.9rem;}
@media (max-width:800px){.fm-step{grid-template-columns:2.4rem 1fr;}.fm-step .d{grid-column:2;}}
/* glass containers: st.container(border=True, key="fm-card-...") */
[class*="st-key-fm-card"]{
 background:linear-gradient(165deg,rgba(124,58,237,.16),rgba(20,11,31,.75) 55%%)!important;
 border:1px solid rgba(177,76,255,.40)!important;border-radius:20px!important;
 box-shadow:var(--glow),inset 0 0 30px rgba(177,76,255,.06);padding:1.1rem 1.2rem!important;}
/* buttons, radios, alerts, tables */
.stButton>button,[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-primary"]{
 border-radius:999px!important;border:1px solid rgba(255,255,255,.18)!important;color:#fff!important;
 background:linear-gradient(135deg,var(--accent-soft),var(--accent))!important;font-weight:700!important;
 padding:.5rem 1.6rem!important;box-shadow:0 0 18px rgba(177,76,255,.55)!important;}
.stButton>button:hover{box-shadow:0 0 30px rgba(177,76,255,.85)!important;}
[data-testid="stRadio"] label{color:var(--text)!important;}
[data-testid="stAlert"]{border-radius:14px!important;border:1px solid var(--border)!important;
 background:rgba(20,11,31,.8)!important;}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--border);}
code{color:#e7c6ff!important;background:rgba(124,58,237,.18)!important;border-radius:6px;}
"""

_CHECK = ("<svg viewBox='0 0 24 24' width='15' height='15' fill='none' stroke='#fff' "
          "stroke-width='3' stroke-linecap='round' stroke-linejoin='round'>"
          "<path d='M5 12.5l4.2 4.2L19 7'/></svg>")


@functools.lru_cache(maxsize=1)
def css() -> str:
    """The whole <style> block: fonts first, then the theme."""
    return f"<style>\n{_font_faces()}\n{_CSS % PALETTE}\n</style>"


def nav(links: list[tuple[str, str]]) -> str:
    """Right-hand nav links; each (label, anchor id) jumps to a section of the page."""
    items = "".join(f"<a href='#{_e(a)}'>{_e(label)}</a>" for label, a in links)
    return f"<nav class='fm-nav'>{items}</nav>"


def logo() -> str:
    return "<div class='fm-logo'>Forget<span>Me</span></div>"


def hero(title: str, sentence: str, cta_label: str, cta_anchor: str) -> str:
    return ("<section class='fm-hero'><div>"
            f"<h1 class='fm-display'>{_e(title)}</h1><p>{_e(sentence)}</p>"
            f"<a class='fm-pill' href='#{_e(cta_anchor)}'>{_e(cta_label)}</a>"
            f"</div><div>{hero_visual()}</div></section>")


def hero_visual() -> str:
    """The robot, embedded so it works offline; the original drawing if the file is absent."""
    if not ROBOT.is_file():
        return hero_svg()
    data = base64.b64encode(ROBOT.read_bytes()).decode("ascii")
    return ("<div class='fm-stage'><div class='fm-turn'>"
            f"<img class='fm-robot' alt='Robot with a glowing visor' "
            f"src='data:image/png;base64,{data}'/></div><div class='fm-floor'></div></div>")


def stat_cards(cards: list[tuple[str, str]]) -> str:
    """Glass cards with a big value; every value is passed in by the caller."""
    inner = "".join(f"<div class='fm-card'><div class='v'>{_e(v)}</div>"
                    f"<div class='l'>{_e(label)}</div><div class='fm-check'>{_CHECK}</div></div>"
                    for v, label in cards)
    return f"<div class='fm-cards'>{inner}</div>"


def case_stats(n_forget: int, model_names: list[str], forget_type: str, fraction: float,
               seed: int) -> list[tuple[str, str]]:
    """The three hero cards for one case. Live runs ("... live)") are not cached models, and
    only random and atypical forget sets are a fraction of D_train."""
    cached = sum(not name.endswith("live)") for name in model_names)
    condition = (f"{forget_type} {fraction:.0%}" if forget_type in ("random", "atypical")
                 else forget_type)
    return [(str(n_forget), "examples to forget"), (str(cached), "models in the cache"),
            (condition, f"condition, seed {seed}")]


def steps(items: list[tuple[str, str]]) -> str:
    rows = "".join(f"<div class='fm-step'><div class='n'>{i}</div><div class='t'>{_e(t)}</div>"
                   f"<div class='d'>{_e(d)}</div></div>"
                   for i, (t, d) in enumerate(items, start=1))
    return f"<div class='fm-steps'>{rows}</div>"


def kicker(text: str) -> str:
    """The small label above a section title."""
    return f"<div class='fm-kicker'>{_e(text)}</div>"


def section_title(kicker: str, title: str, anchor: str) -> str:
    return (f"<div class='fm-kicker'>{_e(kicker)}</div>"
            f"<div class='fm-title' id='{_e(anchor)}'>{_e(title)}</div>")


def hero_svg() -> str:
    """Original drawing: a neural network whose right half dissolves into particles."""
    left = [(120, 110), (95, 200), (120, 290), (190, 70), (175, 160), (175, 245), (190, 330)]
    mid = [(265, 105), (255, 200), (265, 295)]
    right = [(335, 85), (350, 170), (345, 250), (335, 320)]
    edges = []
    for x1, y1 in left[:3]:
        for x2, y2 in left[3:]:
            edges.append((x1, y1, x2, y2, 0.55))
    for x1, y1 in left[3:]:
        for x2, y2 in mid:
            edges.append((x1, y1, x2, y2, 0.45))
    for x1, y1 in mid:
        for x2, y2 in right:
            edges.append((x1, y1, x2, y2, 0.16))
    lines = "".join(f"<line x1='{a}' y1='{b}' x2='{c}' y2='{d}' stroke='url(#fm-edge)' "
                    f"stroke-opacity='{o}' stroke-width='1.4'/>" for a, b, c, d, o in edges)
    nodes = "".join(f"<circle cx='{x}' cy='{y}' r='9' fill='url(#fm-node)'/>"
                    f"<circle cx='{x}' cy='{y}' r='3.2' fill='#fff'/>" for x, y in left + mid)
    fading = "".join(f"<circle cx='{x}' cy='{y}' r='{7 - i}' fill='#d16bff' fill-opacity='"
                     f"{0.45 - 0.08 * i:.2f}'/>" for i, (x, y) in enumerate(right))
    dust = []
    for k in range(46):  # deterministic scatter drifting right: the forgotten part
        x = 365 + (k * 37) % 120
        y = 60 + (k * 53) % 280
        r = 1 + (k % 4) * 0.7
        dust.append(f"<circle cx='{x}' cy='{y}' r='{r:.1f}' fill='#e7b8ff' "
                    f"fill-opacity='{0.55 - (x - 365) / 260:.2f}'/>")
    return ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 500 400' role='img' "
            "aria-label='A neural network whose right half dissolves into particles'>"
            "<defs><radialGradient id='fm-node'><stop offset='0' stop-color='#f2d9ff'/>"
            "<stop offset='.45' stop-color='#b14cff'/><stop offset='1' stop-color='#b14cff' "
            "stop-opacity='0'/></radialGradient>"
            "<linearGradient id='fm-edge' x1='0' x2='1'><stop offset='0' stop-color='#d16bff'/>"
            "<stop offset='1' stop-color='#7c3aed'/></linearGradient>"
            "<radialGradient id='fm-halo'><stop offset='0' stop-color='#7c3aed' "
            "stop-opacity='.55'/><stop offset='1' stop-color='#7c3aed' stop-opacity='0'/>"
            "</radialGradient></defs>"
            "<circle cx='230' cy='200' r='190' fill='url(#fm-halo)'/>"
            "<circle cx='230' cy='200' r='168' fill='none' stroke='#b14cff' stroke-opacity='.35' "
            "stroke-dasharray='2 7'/>"
            f"{lines}{nodes}{fading}{''.join(dust)}</svg>")


def style_axes(fig, ax) -> None:
    """Dark, transparent matplotlib axes that sit on the glass cards."""
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    ax.title.set_color(PALETTE["text"])
    ax.grid(color=PALETTE["border"], alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    legend = ax.get_legend()
    if legend is not None:
        legend.get_frame().set_alpha(0)
        for text in legend.get_texts():
            text.set_color(PALETTE["text"])


def loss_hist(ax, forget, never_seen) -> None:
    """Forget-set losses against never-seen ones, on log(1 + loss).

    Most losses sit near 0, so the count axis is logarithmic: the membership signal is
    in the tail. Never-seen examples are filled bars and the forget set an outline on
    top, so neither hides the other."""
    import numpy as np

    never_seen_c, forget_c = SERIES
    hi = float(np.log1p(max(np.max(forget), np.max(never_seen))))
    bins = np.linspace(0, hi if hi > 0 else 1.0, 30)
    ax.hist(np.log1p(never_seen), bins, density=True, color=never_seen_c, alpha=0.55,
            label="never seen (H_eval)")
    ax.hist(np.log1p(forget), bins, density=True, histtype="step", color=forget_c,
            linewidth=1.8, label="forget set")
    ax.set_yscale("log")
    ax.set(xlabel="log(1 + loss)", ylabel="density (log)")

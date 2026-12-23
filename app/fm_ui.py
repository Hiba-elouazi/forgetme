"""Look and motion of the demo page (proposal 12.1). Owner: both (first draft: Hiba).

Pure functions that turn what `forgetme.demo` returns into HTML, SVG and CSS for
`streamlit_app.py`; no number is computed here, only formatted. Everything ships with the
repository (fonts in app/assets/fonts, inlined as data URIs), so the page runs offline,
as 12.1 requires. Motion is CSS and one canvas in the hero; all of it stops for viewers
who ask for reduced motion.
"""

from __future__ import annotations

import base64
import html
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

FONTS = Path(__file__).resolve().parent / "assets" / "fonts"

INK, INK2, BLUE, BLUE_D, ORANGE, TEAL, RED = (
    "#0e1633", "#4b587a", "#2f6ff0", "#1d4fc4", "#f2793a", "#14b8a6", "#e5484d")


@lru_cache(maxsize=1)
def font_faces() -> str:
    """@font-face rules for the bundled fonts, as data URIs (no network needed)."""
    def face(family: str, file: str, style: str, weight: str) -> str:
        data = base64.b64encode((FONTS / file).read_bytes()).decode()
        return (f"@font-face{{font-family:'{family}';font-style:{style};font-weight:{weight};"
                f"font-display:block;src:url(data:font/woff2;base64,{data}) format('woff2');}}")
    return "".join([face("Figtree", "Figtree-normal.woff2", "normal", "300 900"),
                    face("Figtree", "Figtree-italic.woff2", "italic", "300 900"),
                    face("JetBrains Mono", "JetBrainsMono-normal.woff2", "normal", "400 700")])


def esc(x: Any) -> str:
    return html.escape(str(x))


SVG_STYLE = """
text{font-family:'JetBrains Mono',ui-monospace,monospace}
.b{transform-box:fill-box;transform-origin:bottom;animation:col .9s cubic-bezier(.2,.8,.2,1) both}
@keyframes col{from{transform:scaleY(0)}to{transform:scaleY(1)}}
.line{stroke-dasharray:1;stroke-dashoffset:1;animation:draw 2.2s cubic-bezier(.4,0,.2,1) forwards}
.live .line{stroke-dasharray:none;stroke-dashoffset:0;animation:none}
@keyframes draw{to{stroke-dashoffset:0}}
.pt{transform-box:fill-box;transform-origin:center;animation:pop .5s cubic-bezier(.3,1.6,.5,1) both}
@keyframes pop{from{transform:scale(0);opacity:0}to{transform:scale(1);opacity:1}}
.band{animation:band 3s ease-in-out infinite}
.live .band,.live .stopline{animation:none}
@keyframes band{0%,100%{opacity:.55}50%{opacity:.95}}
.stopline{stroke-dasharray:6 6;animation:dash 1s linear infinite}
@keyframes dash{to{stroke-dashoffset:-12}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}.line{stroke-dashoffset:0}}
"""


@lru_cache(maxsize=1)
def _mono_face() -> str:
    data = base64.b64encode((FONTS / "JetBrainsMono-normal.woff2").read_bytes()).decode()
    return ("@font-face{font-family:'JetBrains Mono';font-weight:400 700;"
            f"src:url(data:font/woff2;base64,{data}) format('woff2');}}")


def svg_doc(w: int, h: int, body: str, cls: str = "") -> str:
    """A standalone SVG (its own fonts and motion), for `as_img`."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'class="{cls}"><style>{_mono_face()}{SVG_STYLE}</style>{body}</svg>')


def as_img(svg: str, alt: str) -> str:
    """The page's HTML is sanitized and drops inline SVG; an SVG image keeps its animation."""
    data = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{esc(alt)}" style="width:100%;height:auto;display:block">'


# ---------------------------------------------------------------- page-wide style
def page_css() -> str:
    """The whole page: blue gradient ground, glass sections, pill buttons, motion."""
    return "<style>" + font_faces() + """
:root{--ink:#0e1633;--ink2:#4b587a;--ink3:#7d89a8;--blue:#2f6ff0;--blue-d:#1d4fc4;
 --glass:rgba(255,255,255,.72);--glass-b:rgba(255,255,255,.85);--line:rgba(14,22,51,.08);
 --orange:#f2793a;--teal:#14b8a6;--red:#e5484d;--sans:'Figtree',system-ui,'Segoe UI',sans-serif;
 --mono:'JetBrains Mono',ui-monospace,Consolas,monospace}
html,body,.stApp,[data-testid="stAppViewContainer"]{font-family:var(--sans)!important;color:var(--ink)}
.stApp{background:linear-gradient(165deg,#dfe8ff 0%,#9fbcf7 32%,#4f86ec 68%,#2a5fd6 100%) fixed!important}
.stApp::before{content:"";position:fixed;inset:-20%;pointer-events:none;z-index:0;
 background:radial-gradient(40% 35% at 20% 25%,rgba(255,255,255,.55),transparent 70%),
 radial-gradient(35% 30% at 80% 70%,rgba(120,170,255,.45),transparent 70%),
 radial-gradient(30% 25% at 60% 15%,rgba(190,215,255,.5),transparent 70%);
 will-change:transform;animation:fm-aurora 28s ease-in-out infinite alternate}
/* while a live run computes, decorative motion pauses so the CPU goes to the run */
body:has(.fm-running) *,body:has(.fm-running) *::before,body:has(.fm-running) *::after{animation-play-state:paused!important}
body:has(.fm-running) .stApp::before{animation:none!important}
@keyframes fm-aurora{0%{transform:translate3d(-3%,-2%,0) rotate(0deg)}100%{transform:translate3d(4%,3%,0) rotate(8deg)}}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stAppDeployButton"],.stDeployButton,[data-testid="stDecoration"]{display:none!important}
[data-testid="stMainBlockContainer"],.block-container{max-width:1320px!important;padding:1.2rem 2rem 4rem!important;position:relative;z-index:1}
h1,h2,h3,h4,p,span,label,div{font-family:var(--sans)}
[data-testid="stSidebar"]{background:rgba(244,247,255,.9)!important;border-right:1px solid rgba(255,255,255,.7)}
[data-testid="stSidebar"] *{color:var(--ink)}
iframe{border:0!important;border-radius:34px}
/* glass sections: st.container(key="glass_...") */
[class*="st-key-glass_"]{background:linear-gradient(180deg,rgba(255,255,255,.93),rgba(236,242,255,.86));
 border:1px solid rgba(255,255,255,.9);border-radius:32px;padding:34px 38px 30px;margin:26px 0;
 box-shadow:0 30px 80px -30px rgba(20,50,140,.45),inset 0 1px 0 rgba(255,255,255,.9);
 animation:fm-rise .9s cubic-bezier(.2,.8,.2,1) both}
@keyframes fm-rise{from{opacity:0;transform:translateY(40px) scale(.985)}to{opacity:1;transform:none}}
.fm-anchor{position:relative;top:-90px;height:0}
.fm-kicker{font:600 13px/1 var(--mono);letter-spacing:.16em;text-transform:uppercase;color:var(--blue);display:flex;align-items:center;gap:10px}
.fm-kicker i{width:28px;height:2px;background:var(--blue);display:inline-block;border-radius:2px;animation:fm-grow 1.2s ease both}
@keyframes fm-grow{from{width:0}to{width:28px}}
.fm-h{font:italic 800 44px/1.05 var(--sans);letter-spacing:-.02em;margin:12px 0 8px;color:var(--ink)}
.fm-sub{font:400 18px/1.55 var(--sans);color:var(--ink2);max-width:860px;margin:0 0 22px}
/* buttons and inputs */
.stButton>button{border-radius:999px!important;padding:.7rem 1.7rem!important;
 font:600 16px var(--sans)!important;border:0!important;color:#fff!important;
 background:linear-gradient(135deg,#4b86ff,#1f5fe6)!important;box-shadow:0 14px 30px -12px rgba(31,95,230,.8)!important;
 transition:transform .25s ease,box-shadow .25s ease!important;position:relative;overflow:hidden}
.stButton>button:hover{transform:translateY(-2px) scale(1.02);box-shadow:0 20px 40px -14px rgba(31,95,230,.9)!important}
.stButton>button::after{content:"";position:absolute;inset:0;background:linear-gradient(110deg,transparent 30%,rgba(255,255,255,.45) 50%,transparent 70%);
 transform:translateX(-120%);animation:fm-shine 3.2s ease-in-out infinite}
@keyframes fm-shine{0%,60%{transform:translateX(-120%)}100%{transform:translateX(120%)}}
[data-baseweb="select"]>div{border-radius:16px!important;background:rgba(255,255,255,.8)!important;border:1px solid rgba(47,111,240,.25)!important}
[data-testid="stRadio"] label{font-weight:500}
[data-testid="stWidgetLabel"] p{font:600 13px var(--mono)!important;letter-spacing:.08em;text-transform:uppercase;color:var(--ink3)!important}
[data-testid="stAlert"]{border-radius:18px!important}
/* model cards */
.fm-cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:18px}
.fm-card{position:relative;background:rgba(255,255,255,.9);border:1px solid rgba(47,111,240,.14);border-radius:24px;
 padding:20px 20px 16px;box-shadow:0 18px 40px -26px rgba(20,50,140,.55);opacity:0;
 animation:fm-rise .8s cubic-bezier(.2,.8,.2,1) forwards;transition:transform .3s ease,box-shadow .3s ease}
.fm-card:hover{transform:translateY(-6px);box-shadow:0 28px 50px -24px rgba(20,50,140,.6)}
.fm-card.live{border-color:rgba(242,121,58,.6);animation:fm-rise .8s cubic-bezier(.2,.8,.2,1) forwards,fm-glow 2.4s ease-in-out .8s infinite}
@keyframes fm-glow{0%,100%{box-shadow:0 18px 40px -26px rgba(242,121,58,.6),0 0 0 0 rgba(242,121,58,.35)}50%{box-shadow:0 18px 40px -20px rgba(242,121,58,.8),0 0 0 8px rgba(242,121,58,0)}}
.fm-card h4{font:700 19px var(--sans);margin:0 0 4px;color:var(--ink)}
.fm-tag{display:inline-block;font:600 11px var(--mono);letter-spacing:.08em;text-transform:uppercase;padding:4px 10px;border-radius:999px;background:#eaf0ff;color:var(--blue-d);margin-bottom:12px}
.fm-tag.ref{background:#e6faf6;color:#0f766e}.fm-tag.live{background:#fff1e8;color:#c2531c}.fm-tag.orig{background:#eef0f5;color:#4b587a}
.fm-m{display:grid;grid-template-columns:1fr auto;gap:2px 10px;align-items:baseline;margin:10px 0 0}
.fm-m span{font:500 13px var(--sans);color:var(--ink2)}
.fm-m b{font:600 15px var(--mono);color:var(--ink)}
.fm-bar{grid-column:1/-1;height:7px;border-radius:7px;background:#e8edf8;overflow:hidden}
.fm-bar i{display:block;height:100%;border-radius:7px;width:var(--w);background:linear-gradient(90deg,#7aa6ff,#2f6ff0);
 transform-origin:left;animation:fm-bar 1.3s cubic-bezier(.2,.8,.2,1) both;animation-delay:var(--d)}
.fm-card.live .fm-bar i{background:linear-gradient(90deg,#ffb183,#f2793a)}
@keyframes fm-bar{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.fm-note{font:400 14px/1.5 var(--sans);color:var(--ink3);margin-top:16px}
/* histograms */
.fm-hists{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:18px}
.fm-hist{background:rgba(255,255,255,.9);border-radius:22px;padding:14px 16px 8px;border:1px solid rgba(47,111,240,.12);opacity:0;animation:fm-rise .8s ease forwards}
.fm-hist h5{font:700 16px var(--sans);margin:2px 0 6px;color:var(--ink)}
.fm-hist rect.b{transform-box:fill-box;transform-origin:bottom;animation:fm-col .9s cubic-bezier(.2,.8,.2,1) both}
@keyframes fm-col{from{transform:scaleY(0)}to{transform:scaleY(1)}}
.fm-legend{display:flex;gap:18px;font:500 13px var(--sans);color:var(--ink2);margin:0 0 14px}
.fm-legend i{display:inline-block;width:12px;height:12px;border-radius:4px;margin-right:6px;vertical-align:-1px}
/* live run */
.fm-status{display:inline-flex;align-items:center;gap:12px;padding:10px 18px;border-radius:999px;background:#0e1633;color:#fff;
 font:500 15px var(--mono);box-shadow:0 14px 30px -14px rgba(14,22,51,.7)}
.fm-status i{width:10px;height:10px;border-radius:50%;background:#4ade80;box-shadow:0 0 0 4px rgba(74,222,128,.25)}
.fm-status.wait i{background:#facc15;box-shadow:0 0 0 4px rgba(250,204,21,.25)}
@keyframes fm-ping{0%{box-shadow:0 0 0 0 rgba(74,222,128,.7)}100%{box-shadow:0 0 0 14px rgba(74,222,128,0)}}
.fm-chart{background:rgba(255,255,255,.92);border-radius:24px;padding:14px 18px 6px;border:1px solid rgba(47,111,240,.12);margin-top:16px}
.fm-chart .line{stroke-dasharray:1;stroke-dashoffset:1;animation:fm-draw 2.2s cubic-bezier(.4,0,.2,1) forwards}
.fm-chart.live .line{stroke-dasharray:none;stroke-dashoffset:0;animation:none}
@keyframes fm-draw{to{stroke-dashoffset:0}}
.fm-chart .pt{transform-box:fill-box;transform-origin:center;animation:fm-pop .5s cubic-bezier(.3,1.6,.5,1) both}
@keyframes fm-pop{from{transform:scale(0);opacity:0}to{transform:scale(1);opacity:1}}
.fm-chart .band{animation:fm-band 3s ease-in-out infinite}
@keyframes fm-band{0%,100%{opacity:.55}50%{opacity:.9}}
.fm-chart .stopline{stroke-dasharray:6 6;animation:fm-dash 1s linear infinite}
@keyframes fm-dash{to{stroke-dashoffset:-12}}
.fm-result{display:grid;grid-template-columns:auto 1fr;gap:24px;align-items:center;margin-top:8px}
.fm-stamp{font:italic 800 40px/1 var(--sans);color:#fff;background:linear-gradient(135deg,#ff9a5c,#f2793a);padding:20px 26px;border-radius:24px;
 transform:rotate(-3deg);box-shadow:0 20px 40px -18px rgba(242,121,58,.9);animation:fm-stamp .7s cubic-bezier(.3,1.7,.5,1) both}
.fm-stamp small{display:block;font:600 13px var(--mono);font-style:normal;letter-spacing:.12em;opacity:.9;margin-bottom:6px}
@keyframes fm-stamp{from{transform:rotate(-14deg) scale(2.2);opacity:0}to{transform:rotate(-3deg) scale(1);opacity:1}}
.fm-facts{display:flex;flex-wrap:wrap;gap:12px}
.fm-fact{background:#fff;border-radius:18px;padding:12px 16px;border:1px solid rgba(47,111,240,.14);opacity:0;animation:fm-rise .7s ease forwards}
.fm-fact span{display:block;font:600 11px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--ink3)}
.fm-fact b{font:700 22px var(--sans);color:var(--ink)}
.fm-fact.ok b{color:#0f766e}
/* provenance */
table.fm-prov{width:100%;border-collapse:separate;border-spacing:0 6px;font:500 14px var(--mono)}
table.fm-prov th{text-align:left;font:600 11px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--ink3);padding:0 12px}
table.fm-prov td{background:#fff;padding:10px 12px}
table.fm-prov td:first-child{border-radius:12px 0 0 12px}table.fm-prov td:last-child{border-radius:0 12px 12px 0}
.fm-code{font:500 15px var(--mono);background:#0e1633;color:#cfe0ff;padding:12px 16px;border-radius:14px;display:inline-block}
.fm-footer{color:rgba(255,255,255,.85);font:400 14px var(--sans);text-align:center;margin-top:30px}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}
 .fm-card,.fm-hist,.fm-fact{opacity:1}.fm-chart .line{stroke-dashoffset:0}}
</style>"""


def section_head(anchor: str, kicker: str, title: str, sub: str = "") -> str:
    return (f'<div id="{esc(anchor)}" class="fm-anchor"></div><div class="fm-kicker"><i></i>{esc(kicker)}</div>'
            f'<div class="fm-h">{esc(title)}</div>' + (f'<p class="fm-sub">{sub}</p>' if sub else ""))


# ---------------------------------------------------------------- hero (one iframe, canvas)
NAV = [("side", "Side by side"), ("losses", "Losses"), ("live", "Live run"), ("prov", "Provenance")]


def hero_html(experiment: str, seed: int, n_forget: int, stats: list[tuple[str, str]]) -> str:
    """The hero: glass nav pill, italic headline, a rotating wireframe double helix whose
    rungs (the forget set) drift away, and a breathing halftone wave. Links scroll the page."""
    nav = "".join(f'<a data-go="{a}">{esc(t)}</a>' for a, t in NAV)
    chips = "".join(f'<div class="chip" style="animation-delay:{1.0 + .12 * i:.2f}s"><b>{esc(v)}</b><span>{esc(k)}</span></div>'
                    for i, (k, v) in enumerate(stats))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{font_faces()}
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{height:100%;background:transparent;font-family:'Figtree',system-ui,sans-serif;color:{INK};overflow:hidden}}
.card{{position:absolute;inset:0;border-radius:34px;overflow:hidden;border:1px solid rgba(255,255,255,.8);
 background:linear-gradient(180deg,#f4f7ff 0%,#dce6fd 34%,#8fb2f6 70%,#4c84ec 100%)}}
canvas{{position:absolute;inset:0;width:100%;height:100%}}
nav{{position:absolute;left:44px;right:44px;top:28px;height:66px;display:flex;align-items:center;justify-content:space-between;
 padding:0 12px;border-radius:999px;background:rgba(255,255,255,.45);border:1px solid rgba(255,255,255,.85);
 backdrop-filter:blur(14px);box-shadow:0 10px 30px -18px rgba(20,50,140,.5);animation:down .9s cubic-bezier(.2,.8,.2,1) both;z-index:3}}
@keyframes down{{from{{opacity:0;transform:translateY(-30px)}}to{{opacity:1;transform:none}}}}
.logo{{width:44px;height:44px;border-radius:50%;background:{INK};color:#fff;display:grid;place-items:center;font:700 22px/1 system-ui;animation:breathe 3.2s ease-in-out infinite}}
@keyframes breathe{{0%,100%{{box-shadow:0 0 0 0 rgba(47,111,240,.45)}}50%{{box-shadow:0 0 0 9px rgba(47,111,240,0)}}}}
.links{{display:flex;gap:34px}}
.links a{{font:500 15px 'Figtree';color:{INK};cursor:pointer;position:relative}}
.links a::after{{content:"";position:absolute;left:0;right:0;bottom:-6px;height:2px;background:{BLUE};transform:scaleX(0);transition:transform .3s}}
.links a:hover::after{{transform:scaleX(1)}}
.cta{{border:0;border-radius:999px;padding:12px 22px;font:600 15px 'Figtree';color:#fff;cursor:pointer;
 background:linear-gradient(135deg,#4b86ff,#1f5fe6);box-shadow:0 12px 24px -10px rgba(31,95,230,.9);transition:transform .25s}}
.cta:hover{{transform:translateY(-2px) scale(1.03)}}
.copy{{position:absolute;left:84px;top:150px;width:min(640px,54%);z-index:2}}
.kick{{font:600 13px 'JetBrains Mono';letter-spacing:.16em;text-transform:uppercase;color:{BLUE_D};animation:up .8s .15s both}}
h1{{font:italic 800 84px/.98 'Figtree';letter-spacing:-.03em;margin:16px 0 20px;animation:up .9s .25s both}}
h1 em{{font-style:italic;background:linear-gradient(90deg,{BLUE_D},#6aa0ff,{BLUE_D});background-size:200% 100%;
 -webkit-background-clip:text;background-clip:text;color:transparent;animation:shimmer 5s linear infinite}}
@keyframes shimmer{{to{{background-position:-200% 0}}}}
p{{font:400 18px/1.6 'Figtree';color:#2b3656;animation:up .9s .4s both;max-width:600px}}
@keyframes up{{from{{opacity:0;transform:translateY(26px)}}to{{opacity:1;transform:none}}}}
.btns{{display:flex;gap:14px;margin-top:28px;animation:up .9s .55s both}}
.btn{{border-radius:999px;padding:14px 26px;font:600 16px 'Figtree';cursor:pointer;border:1px solid transparent;display:inline-flex;gap:10px;align-items:center;transition:transform .25s,background .25s}}
.btn.p{{color:#fff;background:linear-gradient(135deg,#4b86ff,#1f5fe6);box-shadow:0 14px 28px -12px rgba(31,95,230,.9)}}
.btn.s{{color:{INK};background:rgba(255,255,255,.62);border-color:rgba(255,255,255,.95);backdrop-filter:blur(8px)}}
.btn:hover{{transform:translateY(-2px)}}
.btn span{{display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;border:1.5px solid currentColor;font-size:12px}}
.chips{{position:absolute;left:84px;bottom:42px;display:flex;gap:14px;z-index:2;flex-wrap:wrap;right:84px}}
.chip{{background:rgba(255,255,255,.22);border:1px solid rgba(255,255,255,.7);backdrop-filter:blur(10px);color:#fff;border-radius:18px;padding:10px 16px;animation:up .8s both}}
.chip b{{display:block;font:700 22px 'Figtree'}}.chip span{{font:500 12px 'JetBrains Mono';letter-spacing:.06em;opacity:.9}}
body.idle *{{animation-play-state:paused!important}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style></head><body><div class="card"><canvas id="c"></canvas>
<nav><div class="logo">∞</div><div class="links">{nav}</div><button class="cta" data-go="live">Run MRS live</button></nav>
<div class="copy"><div class="kick">ForgetMe · {esc(experiment)} · seed {seed}</div>
<h1>Forgetting,<br><em>audited.</em></h1>
<p>Ask a trained model to forget {n_forget:,} images, stop when they look like images it has never seen, and check the result against a model retrained without them.</p>
<div class="btns"><button class="btn p" data-go="side"><span>◀</span>Side by side</button>
<button class="btn s" data-go="live">Watch MRS live<span>▶</span></button></div></div>
<div class="chips">{chips}</div></div>
<script>
document.querySelectorAll('[data-go]').forEach(b=>b.addEventListener('click',()=>{{
  try{{const el=window.parent.document.getElementById(b.dataset.go); if(el) el.scrollIntoView({{behavior:'smooth',block:'start'}});}}catch(e){{}}}}));
const cv=document.getElementById('c'),x=cv.getContext('2d');let W,H,D=window.devicePixelRatio||1;
function size(){{W=cv.clientWidth;H=cv.clientHeight;cv.width=W*D;cv.height=H*D;x.setTransform(D,0,0,D,0,0)}}
size();addEventListener('resize',size);
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
// rungs of the helix; some of them (the forget set) detach and drift away, then return
const N=34,rungs=[...Array(N)].map((_,i)=>({{i,away:0,dir:Math.random()*Math.PI*2,spd:.4+Math.random()*.8,fade:0,forget:Math.random()<.3,phase:Math.random()*10}}));
function helix(t){{
  const cx=W*.74,cy=H*.44,h=Math.min(H*.78,560),r=Math.min(W*.085,120),rot=t*.55;
  const pts=[];
  for(let k=0;k<N;k++){{const y=cy-h/2+k*h/(N-1),a=k*.42+rot,
    p1={{x:cx+Math.cos(a)*r,y,z:Math.sin(a)}},p2={{x:cx-Math.cos(a)*r,y,z:-Math.sin(a)}};pts.push([p1,p2,rungs[k]])}}
  // two strands
  [0,1].forEach(s=>{{x.beginPath();pts.forEach((p,k)=>{{const q=p[s];k?x.lineTo(q.x,q.y):x.moveTo(q.x,q.y)}});
    x.strokeStyle='rgba(255,255,255,.85)';x.lineWidth=2.2;x.stroke();
    for(let o=-3;o<=3;o+=2){{x.beginPath();pts.forEach((p,k)=>{{const q=p[s];const ox=q.x+o*(.8+q.z*.5);k?x.lineTo(ox,q.y):x.moveTo(ox,q.y)}});
      x.strokeStyle='rgba(255,255,255,.28)';x.lineWidth=1;x.stroke()}}}});
  pts.forEach(([p1,p2,rg],k)=>{{
    const cyc=(t*rg.spd*.25+rg.phase)%6; // forget rungs: leave (0-3), gone (3-4.5), return (4.5-6)
    let off=0,al=1; if(rg.forget){{ if(cyc<3){{off=Math.pow(cyc/3,1.6)*Math.min(W*.18,260);al=1-cyc/3}}
      else if(cyc<4.5){{off=0;al=0}} else {{off=0;al=(cyc-4.5)/1.5}} }}
    const dx=Math.cos(rg.dir)*off,dy=Math.sin(rg.dir)*off*.6;
    const depth=(p1.z+1)/2;
    // rung: a wire ladder of small dots
    for(let j=0;j<=8;j++){{const u=j/8,xx=p1.x+(p2.x-p1.x)*u+dx,yy=p1.y+dy;
      x.beginPath();x.arc(xx,yy,1.4+depth*1.2,0,7);x.fillStyle=`rgba(255,255,255,${{(.35+.6*depth)*al}})`;x.fill()}}
    if(rg.forget&&off>4){{x.beginPath();x.arc(p1.x+dx,p1.y+dy,3,0,7);x.fillStyle=`rgba(255,200,160,${{al}})`;x.fill()}}
  }});
}}
function wave(t){{
  const cols=Math.floor(W/11),rows=16,base=H-8,step=10;
  for(let c=0;c<cols;c++){{const u=c/cols;
    const e=.55+.45*Math.sin(u*Math.PI*2.1+t*.9)*Math.sin(u*Math.PI*1.3-t*.6)+.25*Math.sin(u*23+t*2.2);
    const edge=Math.pow(Math.abs(u-.5)*2,1.4)*.9+.25;
    const hgt=Math.max(2,Math.floor(rows*Math.min(1,e*edge)));
    for(let r=0;r<hgt;r++){{const yy=base-r*step,xx=c*11+6,rad=Math.max(.6,2.6-r*.12);
      x.beginPath();x.arc(xx,yy,rad,0,7);x.fillStyle=`rgba(255,255,255,${{.85-r/rows*.7}})`;x.fill()}}}}
}}
function idle(){{ // off screen, or a live run is computing: let the CPU go to the run
  try{{const pd=window.parent.document,fe=window.frameElement;
    if(pd.querySelector('.fm-running'))return true;
    if(fe){{const r=fe.getBoundingClientRect();return r.bottom<0||r.top>window.parent.innerHeight}}}}catch(e){{}}
  return document.hidden}}
let last=0;
function frame(ms){{const off=idle();document.body.classList.toggle('idle',off);
  if(off){{setTimeout(()=>requestAnimationFrame(frame),400);return}}
  const t=ms/1000;x.clearRect(0,0,W,H);wave(t);helix(t);if(!still)requestAnimationFrame(frame)}}
requestAnimationFrame(frame);
</script></body></html>"""


# ---------------------------------------------------------------- side by side
def _tag(label: str) -> tuple[str, str]:
    if label.startswith("Retrain"):
        return "ref", "the reference"
    if label == "Original":
        return "orig", "nothing forgotten"
    if "live" in label:
        return "live", "run just now"
    return "", "unlearned"


def model_cards(rows: list[dict[str, Any]]) -> str:
    """One glass card per model, metrics as bars that grow in; the live model glows."""
    out = []
    for i, r in enumerate(rows):
        cls, tag = _tag(r["model"])
        cost = r["cost_vs_retrain"]
        metrics = [("Forget accuracy", f"{r['forget_acc']:.3f}", r["forget_acc"]),
                   ("Test accuracy", f"{r['test_acc']:.4f}", r["test_acc"]),
                   ("Membership AUC", f"{r['membership_auc']:.4f}", r["membership_auc"]),
                   ("Cost vs retrain", "–" if cost is None else f"{cost:.1%}",
                    0 if cost is None else min(cost, 1.0))]
        body = "".join(f'<div class="fm-m"><span>{esc(n)}</span><b>{esc(v)}</b>'
                       f'<div class="fm-bar"><i style="--w:{max(w, 0) * 100:.1f}%;--d:{.35 + .08 * i + .1 * k:.2f}s"></i></div></div>'
                       for k, (n, v, w) in enumerate(metrics))
        sec = "–" if r["seconds"] is None else f"{r['seconds']:.1f} s"
        out.append(f'<div class="fm-card {"live" if cls == "live" else ""}" style="animation-delay:{.08 * i:.2f}s">'
                   f'<h4>{esc(r["model"])}</h4><div class="fm-tag {cls}">{esc(tag)}</div>{body}'
                   f'<div class="fm-m"><span>Unlearning time</span><b>{esc(sec)}</b></div></div>')
    return '<div class="fm-cards">' + "".join(out) + "</div>"


# ---------------------------------------------------------------- losses
def hist_bins(forget: np.ndarray, never_seen: np.ndarray, n: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Densities of log(1 + loss) on shared bins, as the page always drew them."""
    edges = np.linspace(0, np.log1p(max(float(forget.max()), float(never_seen.max()))), n)
    d_f, _ = np.histogram(np.log1p(forget), edges, density=True)
    d_n, _ = np.histogram(np.log1p(never_seen), edges, density=True)
    return edges, d_f, d_n


def hist_svg(label: str, forget: np.ndarray, never_seen: np.ndarray, delay: float = 0.0) -> str:
    """The raw SVG of one model's histogram (bars grow in, left to right)."""
    edges, d_f, d_n = hist_bins(forget, never_seen)
    W, H, L, B, T = 360, 190, 34, 30, 8
    top = max(float(d_f.max()), float(d_n.max()), 1e-9)
    bw = (W - L - 6) / len(d_f)
    bars = []
    for k, (a, b) in enumerate(zip(d_n, d_f, strict=True)):
        x0 = L + k * bw
        for j, (v, col) in enumerate(((a, BLUE), (b, ORANGE))):
            hgt = (H - B - T) * v / top
            if hgt > 0:
                bars.append(f'<rect class="b" x="{x0 + j * bw / 2 + .5:.1f}" y="{H - B - hgt:.1f}" '
                            f'width="{bw / 2 - 1:.1f}" height="{hgt:.1f}" rx="1.5" fill="{col}" '
                            f'opacity=".85" style="animation-delay:{delay + k * .015:.3f}s"/>')
    ticks = "".join(f'<text x="{L + (W - L - 6) * u:.1f}" y="{H - 12}" font-size="11" fill="{INK2}" '
                    f'text-anchor="middle">{edges[0] + (edges[-1] - edges[0]) * u:.1f}</text>'
                    for u in (0, .5, 1))
    body = (f'<line x1="{L}" y1="{H - B}" x2="{W - 6}" y2="{H - B}" stroke="#c9d3ea"/>{"".join(bars)}{ticks}'
            f'<text x="{(L + W) / 2}" y="{H - 1}" font-size="10" fill="#7d89a8" text-anchor="middle">'
            f'log(1 + loss)</text>')
    return svg_doc(W, H, body)


def hist_card(label: str, forget: np.ndarray, never_seen: np.ndarray, delay: float = 0.0) -> str:
    return (f'<div class="fm-hist" style="animation-delay:{delay:.2f}s"><h5>{esc(label)}</h5>'
            f'{as_img(hist_svg(label, forget, never_seen, delay), f"Loss histogram, {label}")}</div>')


def hist_grid(hists: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    legend = (f'<div class="fm-legend"><span><i style="background:{BLUE}"></i>never seen (H_eval)</span>'
              f'<span><i style="background:{ORANGE}"></i>forget set</span><span>density, shared bins per model</span></div>')
    return legend + '<div class="fm-hists">' + "".join(
        hist_card(label, f, n, .1 * i) for i, (label, (f, n)) in enumerate(hists.items())) + "</div>"


# ---------------------------------------------------------------- live run
def gap_svg(checks: list[Any], epsilon: float, cap: int | None = None, stopped_at: int | None = None,
              live: bool = False) -> str:
    """The raw SVG of g at every check with the band ±epsilon. `live`: drawn while MRS runs
    (only the newest point animates); otherwise the line draws itself and the points pop in turn."""
    W, H, L, R, T, B = 980, 340, 64, 24, 20, 44
    steps = [c.step for c in checks]
    gs = [c.g for c in checks]
    xmax = max([cap or 0] + steps + [50])
    lo = min([-1.6 * epsilon] + gs)
    hi = max([1.6 * epsilon] + gs)
    pad = (hi - lo) * .12
    lo, hi = lo - pad, hi + pad

    def X(s: float) -> float:
        return L + (W - L - R) * s / xmax

    def Y(v: float) -> float:
        return T + (H - T - B) * (hi - v) / (hi - lo)
    grid = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        grid.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e4e9f5"/>'
                    f'<text x="{L - 10}" y="{Y(v) + 4:.1f}" font-size="12" text-anchor="end" fill="{INK2}" >{v:+.3f}</text>')
    nt = 6
    for k in range(nt + 1):
        s = round(xmax * k / nt / 50) * 50
        grid.append(f'<text x="{X(s):.1f}" y="{H - 18}" font-size="12" text-anchor="middle" fill="{INK2}" >{s}</text>')
    band = (f'<rect class="band" x="{L}" y="{Y(epsilon):.1f}" width="{W - L - R}" height="{Y(-epsilon) - Y(epsilon):.1f}" fill="#d9f5ef"/>'
            f'<line x1="{L}" x2="{W - R}" y1="{Y(epsilon):.1f}" y2="{Y(epsilon):.1f}" stroke="{TEAL}" stroke-dasharray="5 5"/>'
            f'<line x1="{L}" x2="{W - R}" y1="{Y(-epsilon):.1f}" y2="{Y(-epsilon):.1f}" stroke="{TEAL}" stroke-dasharray="5 5"/>'
            f'<text x="{W - R - 6}" y="{Y(epsilon) - 8:.1f}" font-size="13" text-anchor="end" fill="#0f766e" font-weight="600">band ±ε = ±{epsilon:.3f}</text>')
    path = ""
    if len(checks) > 1:
        d = " ".join(f'{"M" if k == 0 else "L"}{X(s):.1f},{Y(g):.1f}' for k, (s, g) in enumerate(zip(steps, gs, strict=True)))
        path = f'<path class="line" d="{d}" pathLength="1" fill="none" stroke="{BLUE}" stroke-width="3.5" stroke-linejoin="round"/>'
    pts = []
    for k, (s, g) in enumerate(zip(steps, gs, strict=True)):
        inside = abs(g) <= epsilon
        delay = 0 if live else .25 + 2.0 * k / max(len(checks), 1)
        anim = "" if (live and k < len(checks) - 1) else f' class="pt" style="animation-delay:{delay:.2f}s"'
        pts.append(f'<circle{anim} cx="{X(s):.1f}" cy="{Y(g):.1f}" r="{8 if inside else 7}" fill="{TEAL if inside else BLUE}" stroke="#fff" stroke-width="2.5"/>')
    stop = ""
    if stopped_at is not None:
        stop = (f'<line class="stopline" x1="{X(stopped_at):.1f}" x2="{X(stopped_at):.1f}" y1="{T}" y2="{H - B}" stroke="{ORANGE}" stroke-width="2.5"/>'
                f'<text x="{X(stopped_at) + 10:.1f}" y="{T + 18}" font-size="15" fill="#c2531c" font-weight="700">MRS stops · step {stopped_at}</text>')
    body = (f'{band}{"".join(grid)}{path}{"".join(pts)}{stop}'
            f'<text x="{(L + W) / 2}" y="{H - 2}" font-size="12" text-anchor="middle" fill="#7d89a8">'
            f'unlearning steps · g = stratified AUC gap, forget set vs never-seen</text>')
    return svg_doc(W, H, body, "live" if live else "")


def gap_chart(checks: list[Any], epsilon: float, cap: int | None = None, stopped_at: int | None = None,
              live: bool = False) -> str:
    return (f'<div class="fm-chart">'
            f'{as_img(gap_svg(checks, epsilon, cap, stopped_at, live), "g at every check, with the band")}</div>')


def live_status(check: Any, epsilon: float, n: int, decision: str) -> str:
    inside = abs(check.g) <= epsilon
    where = "inside the band" if inside else ("below the band" if check.g < -epsilon else "above the band")
    return (f'<div class="fm-status fm-running"><i></i>MRS is watching · check {n} · step {check.step} · '
            f'g = {check.g:+.4f} · {where} · {esc(decision.lower())}</div>')


def done_note(text: str) -> str:
    """A finished fixed-budget run (the model is now in the cards above)."""
    return (f'<div class="fm-status" style="background:#0f766e"><i style="background:#a7f3d0"></i>'
            f'{esc(text)} Added to the cards above.</div>')


def waiting_status(text: str) -> str:
    return f'<div class="fm-status wait fm-running"><i></i>{esc(text)}</div>'


def result_panel(live: Any) -> str:
    same = live.e5_stop == live.stopped_at
    facts = [("Stopped at", f"step {live.stopped_at}", ""), ("Reason", live.reason, ""),
             ("Run time", f"{live.seconds:.0f} s", ""),
             ("E5 offline replay", "same step ✓" if same else f"step {live.e5_stop}", "ok" if same else ""),
             ("Band ε", f"{live.epsilon:.4f}", ""), ("Drift guard δ_M", f"{live.delta_m:.4f}", "")]
    fx = "".join(f'<div class="fm-fact {c}" style="animation-delay:{.3 + .1 * i:.2f}s"><span>{esc(k)}</span><b>{esc(v)}</b></div>'
                 for i, (k, v, c) in enumerate(facts))
    return (f'<div class="fm-result"><div class="fm-stamp"><small>{esc(live.method)} · {esc(live.variant)}</small>STOP · {live.stopped_at}</div>'
            f'<div class="fm-facts">{fx}</div></div>')


def provenance(rows: list[dict[str, Any]], experiment: str, results_dir: str) -> str:
    if not rows:
        return (f'<p class="fm-sub">No recorded runs of <b>{esc(experiment)}</b> on this machine '
                f'(<code>{esc(results_dir)}/{esc(experiment)}.jsonl</code> is not here); the stored '
                f'results are in <code>results/results.parquet</code>.</p>')
    keys = list(rows[0])
    head = "".join(f"<th>{esc(k)}</th>" for k in keys)
    body = "".join("<tr>" + "".join(f"<td>{esc('' if r[k] is None else r[k])}</td>" for k in keys) + "</tr>" for r in rows)
    return f'<table class="fm-prov"><tr>{head}</tr>{body}</table>'


def fmt_seconds(s: float | None) -> str:
    if s is None or not math.isfinite(s):
        return "–"
    return f"{s / 60:.1f} min" if s >= 120 else f"{s:.0f} s"

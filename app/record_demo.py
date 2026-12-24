"""Film the full demo, with on-screen explanations, from the real app and the real cache.

Owner: Nourhane (demo recording). Starts the Streamlit app, drives every step of the demo in
a Chromium window (live MRS runs included) and records it as a video, with a French caption
explaining each step. Nothing here is computed: every number on screen comes from the app.

    pip install playwright
    python -m playwright install chromium
    python app/record_demo.py                 # writes demo_video/ForgetMe_demo.webm

Options: --headless (no visible window), --atypical-config (the hard-examples case, default configs/e2/atypical_01.yaml),
--port, --out. The live runs take as long as they take (about 1.5 min for NegGrad+ on a
laptop); close other heavy applications first.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
W, H = 1600, 900
RUN_TIMEOUT_MS = 45 * 60 * 1000
LOAD_TIMEOUT_MS = 20 * 60 * 1000
RESULT_JS = ("() => [...document.querySelectorAll('[data-testid=\"stAlert\"]')]"
             ".map(e => e.innerText).filter(t => t.includes('stopped at step')).join('|')")

OVERLAY_JS = """
([text, full]) => {
  let el = document.getElementById('fm-rec-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'fm-rec-caption';
    document.body.appendChild(el);
  }
  el.style.cssText = full
    ? 'position:fixed;inset:0;z-index:2147483647;display:flex;flex-direction:column;'
      + 'justify-content:center;padding:0 140px;background:radial-gradient(circle at 80% 10%,'
      + '#2d1557,#0b0714 60%);color:#eeeaf6;font:500 30px Inter,system-ui,sans-serif;'
      + 'line-height:1.45;transition:opacity .4s'
    : 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);width:min(1380px,92vw);'
      + 'z-index:2147483647;background:rgba(22,14,40,.94);border:1px solid #5b3d99;'
      + 'border-left:8px solid #b084ff;border-radius:18px;padding:18px 28px;color:#eeeaf6;'
      + 'font:500 23px Inter,system-ui,sans-serif;line-height:1.45;'
      + 'box-shadow:0 18px 50px rgba(0,0,0,.55);transition:opacity .4s';
  el.innerHTML = text;
  el.style.opacity = text ? '1' : '0';
}
"""


def say(page: Page, text: str, seconds: float = 0.0, full: bool = False) -> None:
    """Show a caption (an empty text hides it), then hold it on screen."""
    page.evaluate(OVERLAY_JS, [text, full])
    if seconds:
        page.wait_for_timeout(int(seconds * 1000))


def scroll_to(page: Page, anchor: str, settle: float = 1.5) -> None:
    page.evaluate(
        "id => document.getElementById(id)?.scrollIntoView({behavior: 'smooth', block: 'start'})",
        anchor,
    )
    page.wait_for_timeout(int(settle * 1000))


def scroll_by(page: Page, pixels: int, settle: float = 1.2) -> None:
    page.mouse.move(W / 2, H / 2)
    page.mouse.wheel(0, pixels)
    page.wait_for_timeout(int(settle * 1000))


def choose(page: Page, label: str, option: str) -> None:
    """Pick `option` in the Streamlit selectbox labelled `label`: type it, then Enter.

    Typing into the box's input works with both of Streamlit's select widgets (BaseWeb in
    older releases, React Aria in newer ones)."""
    box = page.locator("[data-testid='stSelectbox']").filter(
        has=page.locator("[data-testid='stWidgetLabel']", has_text=label)).first
    box.scroll_into_view_if_needed()
    field = box.locator("input").first
    field.focus()
    field.click(force=True)  # the app's fixed header can sit over the top select
    field.press("Control+a")
    field.type(option, delay=60)
    page.wait_for_timeout(600)
    field.press("Enter")
    page.wait_for_timeout(2000)


def wait_ready(page: Page) -> None:
    """Wait until the whole page is drawn: on real models the side-by-side table and the
    loss histograms take a while, and the Unlearn and Provenance sections come after them."""
    page.get_by_text("Six Steps, One Request").wait_for(timeout=LOAD_TIMEOUT_MS)
    page.locator("#provenance").wait_for(state="attached", timeout=LOAD_TIMEOUT_MS)
    page.get_by_role("button", name="Run").wait_for(timeout=LOAD_TIMEOUT_MS)
    page.wait_for_timeout(2500)


def run_live(page: Page, waiting: str) -> None:
    """Click Run and keep a caption on screen until the app reports where the run stopped."""
    before = page.evaluate(RESULT_JS)  # the previous run's message stays until this one ends
    page.get_by_role("button", name="Run").click(timeout=LOAD_TIMEOUT_MS)
    say(page, waiting)
    new_result = ("([prev]) => { const t = (" + RESULT_JS + ")(); "
                  "return t.includes('stopped at step') && t !== prev; }")
    page.wait_for_function(new_result, arg=[before], timeout=RUN_TIMEOUT_MS, polling=1000)
    wait_ready(page)  # the rerun scores the new model in the table first
    scroll_to(page, "unlearn")
    scroll_by(page, 260)


def film(page: Page, url: str, atypical_config: str) -> None:
    page.goto(url)
    say(page, "<div style='font:800 110px Inter,system-ui;letter-spacing:-2px'>ForgetMe</div>"
              "<div style='font:italic 48px Georgia,serif;color:#b084ff;margin:6px 0 30px'>"
              "Démonstration commentée</div>"
              "<div>Quand arrêter le désapprentissage : une règle d'arrêt sans réentraînement, "
              "auditée contre des oracles de réentraînement, sur Fashion-MNIST.</div>"
              "<div style='color:#a59bbe;margin-top:26px;font-size:26px'>Hiba El Ouazi · "
              "Nourhane Elhouari · encadré par M. Bahri · ENSAH, filière TDIA, module Advanced "
              "AI Technologies</div>", full=True)
    wait_ready(page)
    page.wait_for_timeout(5000)
    say(page, "", 0.6, full=True)

    say(page, "Une <b>demande de suppression</b> : un modèle entraîné sur Fashion-MNIST doit "
              "oublier un ensemble d'exemples, le <i>forget set</i> (1 % des données, tiré au "
              "hasard). La référence est le modèle <b>réentraîné sans ces exemples</b> : "
              "c'est lui qu'un modèle désappris doit imiter.", 10)
    scroll_to(page, "steps")
    say(page, "La démo suit six étapes : la référence, la demande, le désapprentissage en "
              "direct arrêté par notre règle <b>MRS</b>, la comparaison avec l'oracle, le cas "
              "des exemples atypiques, puis la provenance de chaque chiffre.", 10)

    # Step 3, NegGrad+ live under MRS
    scroll_to(page, "unlearn")
    say(page, "<b>Étape 3, désapprentissage en direct.</b> On lance NegGrad+, arrêté en ligne "
              "par MRS : la règle compare le modèle à des exemples <b>jamais vus mais "
              "comparables</b> (même classe, même difficulté), sans jamais réentraîner. La bande "
              "et le garde-fou de dérive ont été calibrés à l'avance par l'expérience E5.", 10)
    run_live(page, "NegGrad+ tourne en ce moment, sur le processeur du portable. Tous les 50 "
                   "pas, MRS mesure l'écart g entre le forget set et ses références ; il "
                   "s'arrête quand g reste dans la bande deux vérifications de suite.")
    say(page, "Résultat : la courbe montre l'écart g à chaque vérification et le pas d'arrêt. "
              "Le message compare ce pas à celui du <b>rejeu hors ligne</b> de la même règle "
              "dans E5 : les deux doivent coïncider.", 12)

    # Step 3, SCRUB live under MRS
    scroll_to(page, "unlearn")
    choose(page, "Method", "scrub")
    say(page, "Même règle avec <b>SCRUB</b>. Ici, c'est le <b>garde-fou d'utilité</b> qui "
              "doit agir : il arrête le run dès que la précision chute de plus d'un point.", 7)
    run_live(page, "SCRUB tourne avec MRS. Si la précision de la sonde baisse trop, la règle "
                   "revient au meilleur point et s'arrête, au lieu de laisser le modèle se "
                   "dégrader.")
    say(page, "SCRUB est arrêté par le garde-fou, et le rejeu hors ligne d'E5 s'arrête au même "
              "pas. Les deux runs en direct sont maintenant ajoutés au tableau de comparaison.",
        10)

    # Step 4, side by side
    scroll_to(page, "side-by-side")
    say(page, "<b>Étape 4, tout est comparé à l'oracle.</b> Pour chaque modèle : précision sur "
              "le forget set et sur le test, <b>AUC d'appartenance</b> (une attaque qui devine "
              "si un exemple a servi à l'entraînement) et coût relatif à un réentraînement.", 12)
    say(page, "La cible n'est pas 0,5 mais la valeur du <b>modèle réentraîné</b>. Les lignes "
              "« MRS live » sont les deux runs que nous venons de lancer : elles coûtent une "
              "petite fraction d'un réentraînement.", 12)
    scroll_to(page, "losses")
    say(page, "Pertes sur le forget set (contour) comparées à des exemples jamais vus "
              "(barres), en échelle logarithmique pour voir la queue. Sur un forget set "
              "aléatoire, les distributions se recouvrent déjà presque : une moyenne ne suffit "
              "pas pour juger l'oubli.", 13)
    scroll_by(page, 420)
    page.wait_for_timeout(4000)

    # Step 5, the atypical forget set
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    page.wait_for_timeout(1500)
    say(page, "<b>Étape 5, la même demande sur des exemples atypiques</b>, les plus difficiles "
              "de leur classe. On change simplement de condition.", 6)
    choose(page, "Config", atypical_config)
    wait_ready(page)
    scroll_to(page, "unlearn")
    choose(page, "Method", "neggrad_plus")
    say(page, "NegGrad+ en direct sur les exemples atypiques, toujours avec MRS et les "
              "réglages calibrés par E5 pour cette condition.", 5)
    run_live(page, "NegGrad+ tourne sur le forget set atypique. Sur ces exemples, le "
                   "<b>garde-fou de dérive</b> surveille que les références ne s'éloignent pas "
                   "du modèle de départ.")
    say(page, "Si le pas en direct diffère du rejeu hors ligne, c'est que le rejeu a été "
              "calculé sur une autre machine : les calculs en virgule flottante y diffèrent. "
              "Nous le montrons tel quel, et il est discuté dans le rapport.", 13)
    scroll_to(page, "losses")
    say(page, "Ici, même l'<b>oracle</b> donne aux exemples oubliés des pertes plus élevées "
              "qu'aux exemples jamais vus. Oublier ne veut donc pas dire « ressembler à une "
              "moyenne » : la bonne cible reste le modèle réentraîné.", 13)
    scroll_by(page, 420)
    page.wait_for_timeout(4000)

    # Step 6, provenance
    scroll_to(page, "provenance")
    say(page, "<b>Étape 6, provenance.</b> Chaque modèle affiché garde sa graine, l'empreinte "
              "de sa configuration, le commit et la version du code. Une seule commande, "
              "<code>python -m forgetme.reporting.build</code>, régénère tous les chiffres et "
              "toutes les figures du rapport.", 13)

    say(page, "<div style='font:800 72px Inter,system-ui;margin-bottom:28px'>Ce qu'il faut "
              "retenir</div>"
              "<div>MRS arrête le désapprentissage sans réentraîner.</div>"
              "<div>Chaque chiffre est comparé au modèle réentraîné et à son plancher de "
              "bruit.</div>"
              "<div>Chaque résultat est reproductible : configuration, commit, une commande."
              "</div><div style='color:#b084ff;margin-top:34px;font-family:monospace'>"
              "github.com/Hiba-elouazi/forgetme</div>", 9, full=True)


def wait_server(url: str, timeout: float = 120.0) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=3) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise RuntimeError("the Streamlit app did not start")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--atypical-config", default="configs/e2/atypical_01.yaml")
    ap.add_argument("--port", type=int, default=8502)
    ap.add_argument("--out", default="demo_video")
    ap.add_argument("--headless", action="store_true", help="no visible window")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    url = f"http://localhost:{args.port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
         "--server.headless", "true", "--server.port", str(args.port),
         "--browser.gatherUsageStats", "false"],
        cwd=ROOT,
    )
    try:
        wait_server(url)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=args.headless,
                                        executable_path=os.environ.get("FM_CHROMIUM") or None)
            ctx = browser.new_context(viewport={"width": W, "height": H},
                                      record_video_dir=str(out),
                                      record_video_size={"width": W, "height": H})
            page = ctx.new_page()
            try:
                film(page, url, args.atypical_config)
            finally:
                video = page.video
                ctx.close()
                browser.close()
                if video:
                    target = out / "ForgetMe_demo.webm"
                    shutil.move(video.path(), target)
                    print(f"video -> {target}")
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    main()

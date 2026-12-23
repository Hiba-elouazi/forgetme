"""ForgetMe demo (proposal 12.1, milestone M5). Owner: both (first draft: Hiba).

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py

A thin view over `forgetme.demo`; every number comes from there, and `fm_ui` only formats
and animates it. Models are read from the runner's cache (run the config first); nothing is
trained here except the optional live unlearning run (fixed budget, or stopped online by
MRS with E5's band and drift guard, drawn check by check while it runs). Fonts and motion
ship with the repository, so the page runs offline.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import fm_ui as ui
import streamlit as st

from forgetme.config import load_config
from forgetme.demo import (
    PRIMARY_VARIANT,
    REGENERATE,
    LiveMRS,
    e5_curves,
    history,
    load_case,
    loss_histograms,
    panel,
    run_live,
    run_live_mrs,
)
from forgetme.runner import ITERATIVE

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@st.cache_resource(show_spinner="Loading cached models")
def _case(config: str, seed: int):
    return load_case(config, seed)


def _per_model(case, key: str, fn):
    """`fn` (panel or loss_histograms) for the models not scored yet; the rest from memory.
    Same numbers as calling `fn(case)`: each model is scored once, not on every rerun."""
    memo = case.__dict__.setdefault(key, {})
    new = {n: m for n, m in case.models.items() if memo.get(n, (None,))[0] is not m}
    if new:
        out = fn(dataclasses.replace(case, models=new))
        items = out if isinstance(out, list) else list(out.values())
        for (name, model), item in zip(new.items(), items, strict=True):
            memo[name] = (model, item)
    return [memo[n][1] for n in case.models]


st.set_page_config(page_title="ForgetMe", page_icon="∞", layout="wide")
st.html(ui.page_css())

configs = sorted(str(p.relative_to(CONFIGS.parent)) for p in CONFIGS.rglob("*.yaml"))
st.sidebar.markdown("### ∞ ForgetMe\nDemo page · runs offline")
config = st.sidebar.selectbox("Config", configs, index=configs.index("configs/e1_mvp.yaml")
                              if "configs/e1_mvp.yaml" in configs else 0)
seed = st.sidebar.number_input("Seed", min_value=0, value=0, step=1)
case = _case(str(CONFIGS.parent / config), int(seed))

if case.missing:
    st.warning("Not in the model cache: " + ", ".join(case.missing)
               + f". Run `python -m forgetme.runner {config}` first.")
if not case.models:
    st.stop()

rows = _per_model(case, "_ui_panel", panel)
labels = [r["model"] for r in rows]
hists = dict(zip(labels, _per_model(case, "_ui_hists", loss_histograms), strict=True))

retrain = next((r for r in rows if r["model"].startswith("Retrain")), None)
costs = [r["cost_vs_retrain"] for r in rows
         if r["cost_vs_retrain"] is not None and not r["model"].startswith("Retrain")]
stats = [("images to forget", f"{len(case.forget_ids):,}"), ("models side by side", str(len(rows)))]
if retrain:
    stats.append(("one retrain", ui.fmt_seconds(retrain["seconds"])))
if costs:
    stats.append(("cheapest unlearning", f"{min(costs):.1%} of a retrain"))
st.iframe(ui.hero_html(case.cfg.experiment, case.seed, len(case.forget_ids), stats), height=730)

with st.container(key="glass_side"):
    st.html(ui.section_head(
        "side", "Side by side", "Every model against its retrain",
        "Forget and test accuracy, the loss-attack membership AUC (forget set vs never-seen "
        "H_eval examples: the retrained model's value is the target, not 0.5), and the cost "
        "in passes over the data, relative to retraining."))
    st.html(ui.model_cards(rows))

with st.container(key="glass_losses"):
    st.html(ui.section_head(
        "losses", "Losses", "Does the forget set still look familiar?",
        "Loss on the forgotten images against images the model never saw. After good "
        "unlearning the two look alike, as they do for the retrained model."))
    st.html(ui.hist_grid(hists))

with st.container(key="glass_live"):
    st.html(ui.section_head(
        "live", "Live run", "Unlearn now, and let MRS decide when to stop",
        "MRS compares the forget set's losses with never-seen examples of the same class and "
        "difficulty every 50 steps, with the band ε and drift guard δ_M calibrated in E5. "
        "Nothing is tuned here."))
    methods = [m.name for m in case.cfg.methods if m.name in ITERATIVE]
    if methods and "original" in case.models:
        c1, c2 = st.columns([1, 1])
        method = c1.selectbox("Method", methods,
                              # NegGrad+ first: our SCRUB takes no effective max-step at 1%
                              # (0013) and diverges at 5-10% (0015), so it shows MRS less well
                              index=next((methods.index(m) for m in ("neggrad_plus", "scrub")
                                          if m in methods), 0))
        mrs = c2.radio("Stopping", ["MRS, band and drift guard from E5",
                                    "Fixed transferred budget"],
                       horizontal=True).startswith("MRS")
        if mrs:
            e5_default = f"configs/e5_{case.cfg.forget.type}.yaml"
            e5_config = st.selectbox("E5 config of this condition", configs,
                                     index=configs.index(e5_default)
                                     if e5_default in configs else 0)
        if st.button("Run MRS live" if mrs else "Run at the fixed budget"):
            status, chart = st.empty(), st.empty()
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    if mrs:
                        e5 = load_config(str(CONFIGS.parent / e5_config))
                        row = next((r for r in e5_curves(e5)
                                    if r["seed"] == case.seed and r["method"] == method), None)
                        eps = row[PRIMARY_VARIANT]["epsilon"] if row else 0.0
                        cap = next((m.params.get("steps") for m in e5.methods
                                    if m.name == method), None)
                        seen = []
                        status.html(ui.waiting_status(f"Starting {method}: MRS checks every "
                                                      "50 steps"))

                        def on_check(check, decision):
                            seen.append(check)
                            status.html(ui.live_status(check, eps, len(seen),
                                                       decision.action.name))
                            chart.html(ui.gap_chart(seen, eps, cap, live=True))

                        st.session_state["live"] = run_live_mrs(
                            case, method, tmp, e5, on_check=on_check)
                        status.html(ui.waiting_status("Stopped. Scoring the live model "
                                                      "next to the others…"))
                    else:
                        status.html(ui.waiting_status(f"Running {method} at its transferred "
                                                      "budget…"))
                        _, seconds = run_live(case, method, tmp)
                        st.session_state["live"] = f"{method} done in {seconds:.1f} s."
                except ValueError as err:  # missing cache, curves or condition mismatch
                    st.session_state["live"] = err
            st.rerun()  # redraw the cards and histograms with the live model
        shown = st.session_state.get("live")
        if isinstance(shown, ValueError):
            st.error(str(shown))
        elif isinstance(shown, LiveMRS):
            st.html(ui.result_panel(shown))
            cap = next((m.params.get("steps") for m in
                        load_config(str(CONFIGS.parent / e5_config)).methods
                        if m.name == shown.method), None) if mrs else None
            st.html(ui.gap_chart(shown.checks, shown.epsilon, cap, shown.stopped_at))
            st.html(f'<p class="fm-note">{ui.esc(shown.method)} stopped at step '
                    f'{shown.stopped_at} ({ui.esc(shown.reason)}) in {shown.seconds:.0f} s, added '
                    f'to the cards above. E5\'s offline replay of the same rule on the same run '
                    f'stopped at step {shown.e5_stop}.</p>')
        elif shown:
            st.html(ui.done_note(shown))
    else:
        st.info("Needs the cached original model and an iterative method in the config.")

with st.container(key="glass_prov"):
    st.html(ui.section_head("prov", "Provenance", "Where every number comes from"))
    st.html(ui.provenance(history(case.cfg), case.cfg.experiment, case.cfg.results_dir))
    st.html(f'<p class="fm-sub" style="margin-top:18px">Every figure and summary, rebuilt '
            f'from the stored results in one command:</p><span class="fm-code">{ui.esc(REGENERATE)}</span>')

st.html('<div class="fm-footer">ForgetMe · Hiba El Ouazi · Nourhane Elhouari · ENSAH TDIA · '
        'no result here is a formal guarantee of forgetting for a neural network</div>')

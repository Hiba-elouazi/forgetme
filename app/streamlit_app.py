"""ForgetMe demo (proposal 12.1, milestone M5). Owner: both (first draft: Hiba).

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py

A thin view over `forgetme.demo`; every number comes from there. Models are read from the
runner's cache (run the config first); nothing is trained here except the optional live
unlearning run (fixed budget, or stopped online by MRS with E5's band and drift guard).
The look (dark purple theme, embedded fonts, works offline) lives in `app/theme.py`.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theme  # noqa: E402

from forgetme.demo import (  # noqa: E402
    REGENERATE,
    LiveMRS,
    history,
    load_case,
    loss_histograms,
    panel,
    run_live,
    run_live_mrs,
)
from forgetme.runner import ITERATIVE  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NEVER_SEEN, FORGET = theme.SERIES


@st.cache_resource(show_spinner="Loading cached models")
def _case(config: str, seed: int):
    return load_case(config, seed)


@st.cache_resource(show_spinner=False)
def _panel(config: str, seed: int, models: tuple[str, ...]):
    """Side-by-side rows, recomputed only when the set of models changes (a live run)."""
    return panel(_case(config, seed))


@st.cache_resource(show_spinner=False)
def _hists(config: str, seed: int, models: tuple[str, ...]):
    return loss_histograms(_case(config, seed))


def _section(kicker: str, title: str, anchor: str) -> None:
    """Section title with a real anchor: Streamlit drops id attributes from markdown HTML."""
    st.markdown(theme.kicker(kicker), unsafe_allow_html=True)
    st.header(title, anchor=anchor)


def _card(name: str):
    """A bordered container styled as a glass card by the theme (via its key)."""
    return st.container(border=True, key=f"fm-card-{name}")


st.set_page_config(page_title="ForgetMe", layout="wide", initial_sidebar_state="collapsed")
st.markdown(theme.css(), unsafe_allow_html=True)

configs = theme.config_choices(p.relative_to(CONFIGS.parent) for p in CONFIGS.rglob("*.yaml"))
nav_left, nav_seed, nav_mid, nav_right = st.columns([3, 1.3, 2.6, 4], vertical_alignment="center")
with nav_left.container(key="fm-search"):
    config = st.selectbox("Config", configs, label_visibility="collapsed",
                          index=configs.index("configs/e1_mvp.yaml")
                          if "configs/e1_mvp.yaml" in configs else 0)
with nav_seed.container(key="fm-seed"):
    seed = st.number_input("Seed (deletion request)", min_value=0, value=0, step=1,
                           label_visibility="collapsed")
nav_mid.markdown(theme.logo(), unsafe_allow_html=True)
nav_right.markdown(theme.nav([("Side by side", "side-by-side"), ("Losses", "losses"),
                              ("Unlearn live", "unlearn"), ("Provenance", "provenance")]),
                   unsafe_allow_html=True)

st.markdown(theme.hero(
    "Teach Models To Forget, Audited By Retraining",
    "Remove a forget set from a trained model, stop the unlearning with MRS, and check every "
    "number against a retrained oracle and its noise floor.",
    "Unlearn live", "unlearn"), unsafe_allow_html=True)
config_path = str(CONFIGS.parent / config)
case = _case(config_path, int(seed))

st.markdown(theme.stat_cards(theme.case_stats(
    len(case.forget_ids), list(case.models), case.cfg.forget.type, case.cfg.forget.fraction,
    case.seed)), unsafe_allow_html=True)
st.caption(f"{case.cfg.experiment}, seed {case.seed}: {len(case.forget_ids)} examples to "
           "forget. The retrained model is the reference an unlearned model should match.")

_section("How the demo runs", "Six Steps, One Request", anchor="steps")
st.markdown(theme.steps([
    ("Reference", "A cached original and its retrained reference."),
    ("Deletion request", "A predefined forget set: one per seed."),
    ("Unlearn live", "A method stopped online by MRS, the others from cache."),
    ("Side by side", "Accuracy, membership AUC and cost against retraining."),
    ("Atypical set", "The same request on hard examples."),
    ("Provenance", "Config hash, commit, and one command for every figure."),
]), unsafe_allow_html=True)

if case.missing:
    st.warning("Not in the model cache: " + ", ".join(case.missing)
               + f". Run `python -m forgetme.runner {config}` first.")
if not case.models:
    st.stop()

_section("Step 4", "Side By Side", anchor="side-by-side")
with _card("side"):
    with st.spinner("Scoring every cached model on the forget set, H_eval and test..."):
        rows = _panel(config_path, int(seed), tuple(case.models))
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption("Membership AUC: loss attack, forget set vs never-seen H_eval examples; the "
               "retrained model's value is the target, not 0.5. Cost: passes over data "
               "relative to retraining.")

_section("Membership signal", "Loss On The Forget Set Vs Never-Seen "
                                "Examples", anchor="losses")
with st.spinner("Computing the loss histograms..."):
    hists = _hists(config_path, int(seed), tuple(case.models))
with _card("losses"):
    cols = st.columns(min(len(hists), 3))
    for i, (label, (forget, never_seen)) in enumerate(hists.items()):
        fig, ax = plt.subplots(figsize=(4, 2.6))
        bins = np.linspace(0, np.log1p(max(forget.max(), never_seen.max())), 30)
        ax.hist(np.log1p(never_seen), bins, alpha=0.65, density=True, color=NEVER_SEEN,
                label="never seen (H_eval)")
        ax.hist(np.log1p(forget), bins, alpha=0.75, density=True, color=FORGET,
                label="forget set")
        ax.set(title=label, xlabel="log(1 + loss)")
        ax.legend(fontsize=7)
        theme.style_axes(fig, ax)
        cols[i % len(cols)].pyplot(fig)
        plt.close(fig)

_section("Step 3", "Unlearn Live", anchor="unlearn")
methods = [m.name for m in case.cfg.methods if m.name in ITERATIVE]
with _card("unlearn"):
    if methods and "original" in case.models:
        method = st.selectbox("Method", methods,
                              # NegGrad+ first: our SCRUB takes no effective max-step at 1%
                              # (0013) and diverges at 5-10% (0015), so it shows MRS less well
                              index=next((methods.index(m) for m in ("neggrad_plus", "scrub")
                                          if m in methods), 0))
        mrs = st.radio("Stopping", ["MRS, band and drift guard from E5",
                                    "Fixed transferred budget"],
                       horizontal=True).startswith("MRS")
        if mrs:
            e5_default = f"configs/e5_{case.cfg.forget.type}.yaml"
            e5_config = st.selectbox("E5 config of this condition", configs,
                                     index=configs.index(e5_default)
                                     if e5_default in configs else 0)
        if st.button("Run"):
            with st.spinner(f"Running {method}"), tempfile.TemporaryDirectory() as tmp:
                try:
                    if mrs:
                        st.session_state["live"] = run_live_mrs(
                            case, method, tmp, str(CONFIGS.parent / e5_config))
                    else:
                        _, seconds = run_live(case, method, tmp)
                        st.session_state["live"] = f"{method} done in {seconds:.1f} s."
                except ValueError as err:  # missing cache, curves or condition mismatch
                    st.session_state["live"] = err
            st.rerun()  # redraw the table and histograms with the live model
        shown = st.session_state.get("live")
        if isinstance(shown, ValueError):
            st.error(str(shown))
        elif isinstance(shown, LiveMRS):
            st.success(f"{shown.method} stopped at step {shown.stopped_at} ({shown.reason}) in "
                       f"{shown.seconds:.0f} s, added to the table above. E5's offline replay "
                       f"of the same rule on the same run stopped at step {shown.e5_stop}.")
            fig, ax = plt.subplots(figsize=(6, 2.6))
            steps = [c.step for c in shown.checks]
            ax.axhspan(-shown.epsilon, shown.epsilon, color=theme.PALETTE["accent_soft"],
                       alpha=0.25, label="band (epsilon)")
            ax.plot(steps, [c.g for c in shown.checks], marker="o", color=FORGET,
                    label="gap g")
            ax.axvline(shown.stopped_at, color=theme.PALETTE["muted"], linestyle="--",
                       label="ends at")
            ax.set(xlabel="step", ylabel="g")
            ax.legend(fontsize=7)
            theme.style_axes(fig, ax)
            st.pyplot(fig)
            plt.close(fig)
        elif shown:
            st.success(shown)
    else:
        st.info("Needs the cached original model and an iterative method in the config.")

_section("Step 6", "Provenance", anchor="provenance")
with _card("provenance"):
    st.dataframe(history(case.cfg), hide_index=True, use_container_width=True)
    st.markdown(f"Every figure and summary: `{REGENERATE}`")

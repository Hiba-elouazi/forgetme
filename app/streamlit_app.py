"""ForgetMe demo (proposal 12.1, milestone M5). Owner: both (first draft: Hiba).

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py

A thin view over `forgetme.demo`; every number comes from there. Models are read from the
runner's cache (run the config first); nothing is trained here except the optional live
unlearning run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from forgetme.demo import REGENERATE, history, load_case, loss_histograms, panel, run_live
from forgetme.runner import ITERATIVE

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@st.cache_resource(show_spinner="Loading cached models")
def _case(config: str, seed: int):
    return load_case(config, seed)


st.set_page_config(page_title="ForgetMe", layout="wide")
st.title("ForgetMe: oracle-audited unlearning")

configs = sorted(str(p.relative_to(CONFIGS.parent)) for p in CONFIGS.rglob("*.yaml"))
config = st.sidebar.selectbox("Config", configs, index=configs.index("configs/e1_mvp.yaml")
                              if "configs/e1_mvp.yaml" in configs else 0)
seed = st.sidebar.number_input("Seed", min_value=0, value=0, step=1)
case = _case(str(CONFIGS.parent / config), int(seed))

st.caption(f"{case.cfg.experiment}, seed {case.seed}: {len(case.forget_ids)} examples to "
           "forget. The retrained model is the reference an unlearned model should match.")
if case.missing:
    st.warning("Not in the model cache: " + ", ".join(case.missing)
               + f". Run `python -m forgetme.runner {config}` first.")
if not case.models:
    st.stop()

st.header("Side by side")
st.dataframe(panel(case), hide_index=True)
st.caption("Membership AUC: loss attack, forget set vs never-seen H_eval examples; the "
           "retrained model's value is the target, not 0.5. Cost: passes over data "
           "relative to retraining.")

st.header("Loss on the forget set vs never-seen examples")
hists = loss_histograms(case)
cols = st.columns(min(len(hists), 3))
for i, (label, (forget, never_seen)) in enumerate(hists.items()):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    bins = np.linspace(0, np.log1p(max(forget.max(), never_seen.max())), 30)
    ax.hist(np.log1p(never_seen), bins, alpha=0.6, density=True, label="never seen (H_eval)")
    ax.hist(np.log1p(forget), bins, alpha=0.6, density=True, label="forget set")
    ax.set(title=label, xlabel="log(1 + loss)")
    ax.legend(fontsize=7)
    cols[i % len(cols)].pyplot(fig)
    plt.close(fig)

st.header("Unlearn live")
methods = [m.name for m in case.cfg.methods if m.name in ITERATIVE]
if methods and "original" in case.models:
    method = st.selectbox("Method (fixed transferred budget)", methods)
    if st.button("Run"):
        with st.spinner(f"Running {method}"), tempfile.TemporaryDirectory() as tmp:
            _, seconds = run_live(case, method, tmp)
        st.session_state["live"] = f"{method} done in {seconds:.1f} s; added to the table above."
        st.rerun()  # redraw the table and histograms with the live model
    if "live" in st.session_state:
        st.success(st.session_state["live"])
else:
    st.info("Needs the cached original model and an iterative method in the config.")

st.header("Provenance")
st.dataframe(history(case.cfg), hide_index=True)
st.markdown(f"Every figure and summary: `{REGENERATE}`")

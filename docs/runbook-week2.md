# Runbook: reproduce the MVP on the timing laptop (week 2)

All seconds in the report come from ONE laptop (decision 0002: Hiba's). Settings are
frozen (decisions 0004, 0006); nothing below tunes anything. Run on an idle machine,
plugged in, nothing else open, so the timings are clean.

```bash
cd ~/forgetme
source .venv/bin/activate
git pull
pip install -e ".[dev]"          # matplotlib was added
pytest                           # expect: all passed

# Overnight, about 3-4 h on a 41 s/epoch laptop: 9 trainings (original, retrain,
# noise-floor retrain x 3 seeds) + fine-tune, NegGrad+, SCRUB, each timed 3x.
nohup python -m forgetme.runner configs/e1_mvp.yaml > e1.log 2>&1 &

# Afterwards (minutes):
python -m forgetme.runner configs/e3_convex.yaml
python -m forgetme.reporting.gate_g1
python -m forgetme.reporting.mvp
```

`tail -f e1.log` shows progress; a killed run resumes where it stopped (cached models,
recorded rows are skipped). Then commit the tracked summaries:

```bash
git add results/summary
git commit -m "MVP results from the timing laptop"
git push
```

`results/figures/*.png` are not tracked; regenerate them with the last command.

# Runbook: reproduce the MVP on the timing laptop (week 2)

All seconds in the report come from ONE laptop (decision 0002: Nourhane's, the faster;
a run on the other laptop is an independent replication, not a timing source). Settings are
frozen (decisions 0004, 0006); nothing below tunes anything. Run on an idle machine,
plugged in, nothing else open, so the timings are clean.

```bash
cd ~/forgetme
source .venv/bin/activate
git pull
pip install -e ".[dev]"          # matplotlib was added
pytest                           # expect: all passed

# Overnight if the laptop stays awake: about 2-3 h at 28 s/epoch, 3-4 h at 41 s/epoch.
# 9 trainings (original, retrain, noise-floor retrain x 3 seeds) + fine-tune, NegGrad+,
# SCRUB, each timed 3x.
nohup python -m forgetme.runner configs/e1_mvp.yaml > e1.log 2>&1 &

# Afterwards (minutes):
python -m forgetme.runner configs/e3_convex.yaml
python -m forgetme.reporting.gate_g1
python -m forgetme.reporting.build --collect   # store + MVP table and figures
```

On Windows (PowerShell), activate with `.venv\Scripts\Activate.ps1` and start the long
run in a window you leave open (there is no `nohup`):

```powershell
python -m forgetme.runner configs/e1_mvp.yaml *> e1.log
```

and follow it from a second window with `Get-Content e1.log -Wait`.

`tail -f e1.log` shows progress: a timestamped line when each training or unlearning
step starts and ends. A killed run resumes where it stopped (cached models, recorded rows
are skipped). Finished steps are also in the results file, whatever the log shows:

```bash
python -c "import json; [print(r['seed'], r['method']) for r in map(json.loads, open('results/e1_mvp.jsonl'))]"
```

The full run has 18 rows. **Stop the laptop from sleeping** while it runs (Linux:
`systemd-inhibit --what=sleep:idle python -m forgetme.runner ...`; Windows: power
settings, sleep "Never" while plugged in): a sleeping laptop keeps the clock running but
does no work. Then commit the tracked summaries:

```bash
git add results/results.parquet results/summary
git commit -m "MVP results from the timing laptop"
git push
```

`results/figures/*.png` are not tracked; regenerate them with the last command.

Then compare with the cloud E1 (tracked snapshot, SCRUB at 774 steps):

```bash
python -m forgetme.reporting.replication cloud=results/replications/cloud/e1_mvp.jsonl \
    laptop=results/results.parquet:e1_mvp
git add results/summary/replication_e1_mvp.md
```

Each machine is read against its own noise floor; the report says whether the methods rank
in the same order and flags any method run with other parameters.

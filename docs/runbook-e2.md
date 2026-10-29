# Runbook: E2 main grid with E5 arms (timing laptop: Nourhane's, decision 0002)

Five cells (`configs/e2/`): random 5%, 10%; atypical 1%, 5%, 10%. E1 (random 1%) is the
sixth. Each cell has 3 seeds, a retrain per seed and one noise-floor retrain on seed 0
(6.6). One config per cell drives both commands:

- `forgetme.runner`: fixed-budget rows (methods at their dev-tuned `steps`, timed 3x);
- `forgetme.stopping`: E5 arms, each method run once to 2 x `steps` (0008).

Everything is frozen: settings (0006; SCRUB re-tuned to 774 steps after its fix, 0013),
MRS rules (0008 + 0009), primary distance W1 of log(1 + loss) (0010, set in each config),
primary MRS variant class x difficulty with the AUC (0007). The other three variants and
a 2-point utility guard are recorded too, as declared sensitivity analyses (0012). Run E1
first (`docs/runbook-week2.md`): its originals are reused here.

## Time (28.3 s per 50k-example epoch, 4 threads)

| Work | Count | About |
| --- | --- | --- |
| Retrains (20 epochs on 45-49.5k examples) | 15 + 5 noise floor | 3 h |
| Difficulty half-models (atypical cells; shared by all cells) | 6 | 30 min |
| Fixed-budget unlearning, timed 3x | 45 runs | 2 h 05 min |
| E5 trajectories to the cap, scored at every check | 45 runs + 3 dev | 1 h 50 min |
| **Total** | | **about 7.5 h: two nights** |

These times assume 28.3 s per epoch. In E1 the timing laptop sustained 37 to 58 s per
epoch (the 20-epoch original and retrain seconds in `results/summary/mvp.md`; Nourhane,
review of #16), which scales the total to about 10 to 15 h: plan three nights.

The two unlearning lines grew by about 20 min each when SCRUB's budget went from 550 to
774 steps (cap 1,548 in E5; decision 0013).

Keep the laptop plugged in and awake (power settings: sleep "Never" while plugged in).
Everything resumes: a stopped run restarts where it was (cached models, rows,
trajectories).

## Windows (PowerShell)

```powershell
cd ~\forgetme
.venv\Scripts\Activate.ps1
git pull
pip install -e ".[dev]"
pytest

& {
  foreach ($c in "atypical_05", "random_05", "atypical_10", "random_10", "atypical_01") {
    python -m forgetme.runner "configs/e2/$c.yaml"
    python -m forgetme.stopping "configs/e2/$c.yaml"
  }
} *> e2.log
```

Follow it from a second window with `Get-Content e2.log -Wait`. The 5% cells run first:
if only one night is available, they are the most informative (more forget examples give
the indicator power, RQ7).

## Linux / macOS

```bash
for c in atypical_05 random_05 atypical_10 random_10 atypical_01; do
  python -m forgetme.runner configs/e2/$c.yaml
  python -m forgetme.stopping configs/e2/$c.yaml
done > e2.log 2>&1
```

## E3 cells (convex track, decision 0014; about 20 min)

Logistic regression at random 5% and 10%, for Newton removal's wall-clock next to its FLOPs
(the originals of E3 at 1% are reused):

```bash
python -m forgetme.runner configs/e3/random_05.yaml
python -m forgetme.runner configs/e3/random_10.yaml
```

## Afterwards (minutes)

```bash
python -m forgetme.reporting.build --collect
git add results/results.parquet results/summary
git commit -m "E2 results from the timing laptop"
git push
```

`--collect` folds this laptop's `results/*.jsonl` into the tracked store
`results/results.parquet` (keeping the sources only the store has, e.g. E5 from another
machine); the build then writes one summary per cell, `e2_arms.md` (the five cells), and
the pre-registered verdict both over all six conditions (`e5_all_conditions.md`) and over
the four not seen at the freeze (`e5_unseen_conditions.md`), plus `e2_curves.png`.
Hand-written `## Reading` sections at the end of a summary are kept.

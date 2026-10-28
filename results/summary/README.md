Tracked summaries (tables and figures for the report) go here. Raw per-run JSONL logs in
`results/` stay local; their rows are kept, verbatim, in the tracked store
`results/results.parquet` (`python -m forgetme.reporting.build --collect`). From a fresh
clone, `python -m forgetme.reporting.build` rebuilds every summary and figure computed from
result rows. Tables computed from models (`gate_g1.csv`, `dev_tuning*.csv`, `indicator_*`)
and model checkpoints in `artifacts/` are rebuilt from the configs. A summary's
hand-written `## Reading` section is kept when its numbers are rebuilt.

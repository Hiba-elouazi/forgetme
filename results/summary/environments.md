# Where the stored results ran (proposal 12.2)

Every row that records its environment (`evaluation.cost.environment`: OS, processor, Python, torch, threads), grouped by that record, with the sources and row counts that ran there. Rebuilt from `results/results.parquet`.

| OS | Processor | Python | torch | Threads | Sources (rows) |
| --- | --- | --- | --- | --- | --- |
| Windows 11 | Intel64 Family 6 Model 142 Stepping 10, GenuineIntel | 3.12.10 | 2.14.1+cpu | 4 | e0_timing_nourhane_laptop (1), e1_mvp (30), e2_atypical_01 (16), e2_atypical_05 (16), e2_atypical_10 (16), e2_random_05 (16), e2_random_10 (16), e3_convex (9), e3_random_05 (9), e3_random_10 (9) |
| Linux 6.18.44-fc-v153 | x86_64 | 3.13.17 | 2.14.1+cu130 | 2 | e0_timing (2) |
| Linux 6.18.44-fc-v153 | x86_64 | 3.13.17 | 2.14.1+cu130 | 4 | e0_timing (2) |

Sources whose rows come from more than one environment: e0_timing.
No environment record (17 sources, 7295 rows): dev_scrub_authors (12), dev_tuning (464), e2_atypical_01_arms (108), e2_atypical_01_curves (9), e2_atypical_05_arms (108), e2_atypical_05_curves (9), e2_atypical_10_arms (108), e2_atypical_10_curves (9), e2_random_05_arms (108), e2_random_05_curves (9), e2_random_10_arms (108), e2_random_10_curves (9), e4_ensembles_examples (6000), e5_atypical_arms (108), e5_atypical_curves (9), e5_random_arms (108), e5_random_curves (9).

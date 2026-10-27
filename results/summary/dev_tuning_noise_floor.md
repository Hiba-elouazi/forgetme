# Retrain-vs-retrain noise floor (dev_tuning, 500 forget examples)

5 retrained models with independent seeds give 10 retrain-vs-retrain distances (noise); the original model is compared with each retrained model (signal). `separation` = smallest signal / largest noise: above 1, the original is outside the whole retrain-vs-retrain spread.

| Metric | Noise min | Noise median | Noise max | Original min | Original median | Separation | Median ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| w1_raw | 0.0301 | 0.0511 | 0.0765 | 0.2532 | 0.2590 | 3.31 | 5.1x |
| w1_log1p | 0.0064 | 0.0143 | 0.0209 | 0.0960 | 0.0965 | 4.59 | 6.8x |
| w1_clip5 | 0.0104 | 0.0324 | 0.0434 | 0.2019 | 0.2035 | 4.65 | 6.3x |
| ks | 0.0240 | 0.0560 | 0.0960 | 0.0880 | 0.0960 | 0.92 | 1.7x |

Share of raw W1 carried by the 10 largest of 500 quantile gaps: 57% (median, retrain vs retrain), 56% (median, original vs retrain).

# DeiT-B / ImageNet-1k, seed 0 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.7 / 97.9 [87] | 81.4 / 95.7 [81] | 80.1 / 91.9 [75] | 75.9 / 84.6 [68] | 63.0 / 68.0 [62] |
| Act-variance + LSQ (budget) | 81.7 / 97.9 [87] | 81.5 / 95.5 [81] | 80.1 / 91.7 [75] | 76.2 / 85.0 [68] | 64.5 / 69.8 [62] |
| DVBP score + LSQ (budget) | 81.7 / 97.9 [87] | 81.6 / 95.6 [81] | 80.1 / 91.6 [75] | 76.2 / 85.0 [68] | 64.7 / 70.0 [62] |

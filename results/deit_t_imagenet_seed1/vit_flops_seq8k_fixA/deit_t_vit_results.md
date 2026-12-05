# DeiT-T / ImageNet-1k, seed 1 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 62.8 / 74.2 [80] | 49.7 / 56.8 [70] | 34.9 / 39.1 [60] |
| Act-variance + LSQ (global) | 66.2 / 79.5 [80] | 58.7 / 68.4 [70] | 41.4 / 46.5 [60] |
| Act-variance + LSQ (budget) | 62.3 / 73.2 [80] | 50.5 / 57.6 [70] | 38.5 / 43.2 [60] |
| DVBP score + LSQ (budget) | 62.2 / 73.1 [80] | 50.6 / 57.7 [70] | 38.6 / 43.3 [60] |

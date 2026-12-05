# DeiT-T / ImageNet-1k, seed 2 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 62.8 / 74.4 [80] | 49.3 / 56.0 [70] | 35.1 / 39.1 [60] |
| Act-variance + LSQ (global) | 66.1 / 79.6 [80] | 58.8 / 68.4 [70] | 40.9 / 45.9 [60] |
| Act-variance + LSQ (budget) | 62.4 / 73.5 [80] | 50.1 / 57.1 [70] | 38.7 / 43.2 [60] |
| DVBP score + LSQ (budget) | 62.4 / 73.5 [80] | 50.2 / 57.2 [70] | 38.6 / 43.2 [60] |

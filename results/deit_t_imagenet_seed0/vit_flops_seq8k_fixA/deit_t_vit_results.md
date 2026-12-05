# DeiT-T / ImageNet-1k, seed 0 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 62.2 / 73.8 [80] | 49.2 / 56.0 [70] | 34.9 / 38.9 [60] |
| Act-variance + LSQ (global) | 66.2 / 79.7 [80] | 58.7 / 68.2 [70] | 41.1 / 46.1 [60] |
| Act-variance + LSQ (budget) | 62.0 / 72.9 [80] | 50.0 / 56.9 [70] | 38.7 / 43.3 [60] |
| DVBP score + LSQ (budget) | 61.8 / 72.8 [80] | 50.0 / 57.1 [70] | 38.5 / 43.1 [60] |

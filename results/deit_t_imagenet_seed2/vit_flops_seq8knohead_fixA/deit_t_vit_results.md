# DeiT-T / ImageNet-1k, seed 2 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 62.4 / 73.8 [80] | 48.5 / 55.3 [70] | 32.3 / 35.9 [60] |
| Act-variance + LSQ (global) | 65.8 / 79.2 [80] | 57.8 / 67.2 [70] | 39.7 / 44.5 [60] |
| Act-variance + LSQ (budget) | 61.9 / 72.9 [80] | 49.5 / 56.3 [70] | 37.7 / 41.9 [60] |
| DVBP score + LSQ (budget) | 61.9 / 72.9 [80] | 49.5 / 56.4 [70] | 37.6 / 41.9 [60] |

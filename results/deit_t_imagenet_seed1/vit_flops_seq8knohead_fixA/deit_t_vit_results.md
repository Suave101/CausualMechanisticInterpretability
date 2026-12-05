# DeiT-T / ImageNet-1k, seed 1 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 62.1 / 73.6 [80] | 49.4 / 56.3 [70] | 31.6 / 35.2 [60] |
| Act-variance + LSQ (global) | 65.9 / 79.3 [80] | 58.0 / 67.3 [70] | 40.4 / 45.3 [60] |
| Act-variance + LSQ (budget) | 61.6 / 72.4 [80] | 50.2 / 57.2 [70] | 37.8 / 41.9 [60] |
| DVBP score + LSQ (budget) | 61.6 / 72.4 [80] | 50.2 / 57.1 [70] | 37.8 / 41.9 [60] |

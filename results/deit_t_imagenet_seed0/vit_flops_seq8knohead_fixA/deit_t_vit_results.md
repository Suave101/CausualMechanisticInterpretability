# DeiT-T / ImageNet-1k, seed 0 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.8 / 73.2 [80] | 48.7 / 55.2 [70] | 32.0 / 35.7 [60] |
| Act-variance + LSQ (global) | 65.9 / 79.4 [80] | 58.0 / 67.4 [70] | 39.8 / 44.6 [60] |
| Act-variance + LSQ (budget) | 61.5 / 72.2 [80] | 49.5 / 56.4 [70] | 37.6 / 41.9 [60] |
| DVBP score + LSQ (budget) | 61.4 / 72.2 [80] | 49.7 / 56.6 [70] | 37.6 / 41.8 [60] |

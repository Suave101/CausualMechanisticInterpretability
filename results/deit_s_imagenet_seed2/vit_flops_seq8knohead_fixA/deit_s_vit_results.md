# DeiT-S / ImageNet-1k, seed 2 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 73.2 / 81.7 [80] | 60.9 / 66.4 [70] | 54.9 / 59.5 [60] |
| Act-variance + LSQ (global) | 76.5 / 87.3 [80] | 72.7 / 81.5 [70] | 64.7 / 70.9 [60] |
| Act-variance + LSQ (budget) | 74.2 / 82.8 [80] | 64.0 / 69.9 [70] | 59.6 / 64.7 [60] |
| DVBP score + LSQ (budget) | 74.3 / 82.9 [80] | 64.0 / 69.9 [70] | 59.7 / 64.8 [60] |

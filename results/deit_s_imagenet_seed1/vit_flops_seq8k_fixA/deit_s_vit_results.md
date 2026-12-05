# DeiT-S / ImageNet-1k, seed 1 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 73.1 / 81.7 [80] | 63.4 / 69.2 [70] | 54.3 / 58.9 [60] |
| Act-variance + LSQ (global) | 76.2 / 87.1 [80] | 72.3 / 80.9 [70] | 63.3 / 69.1 [60] |
| Act-variance + LSQ (budget) | 73.9 / 82.4 [80] | 66.1 / 72.6 [70] | 58.7 / 63.9 [60] |
| DVBP score + LSQ (budget) | 73.8 / 82.3 [80] | 66.2 / 72.7 [70] | 58.8 / 64.0 [60] |

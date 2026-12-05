# DeiT-S / ImageNet-1k, seed 1 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 73.4 / 81.9 [80] | 65.2 / 71.3 [70] | 56.8 / 61.7 [60] |
| Act-variance + LSQ (global) | 76.4 / 87.3 [80] | 73.0 / 81.7 [70] | 64.8 / 71.0 [60] |
| Act-variance + LSQ (budget) | 74.1 / 82.7 [80] | 67.5 / 74.0 [70] | 61.1 / 66.6 [60] |
| DVBP score + LSQ (budget) | 74.1 / 82.7 [80] | 67.5 / 74.2 [70] | 61.2 / 66.7 [60] |

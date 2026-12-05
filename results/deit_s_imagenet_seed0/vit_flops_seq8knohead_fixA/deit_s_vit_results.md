# DeiT-S / ImageNet-1k, seed 0 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 72.9 / 81.3 [80] | 65.5 / 71.7 [70] | 55.3 / 59.9 [60] |
| Act-variance + LSQ (global) | 76.3 / 87.2 [80] | 72.9 / 81.7 [70] | 64.5 / 70.9 [60] |
| Act-variance + LSQ (budget) | 73.4 / 82.0 [80] | 66.7 / 73.3 [70] | 60.0 / 65.2 [60] |
| DVBP score + LSQ (budget) | 73.4 / 81.9 [80] | 66.8 / 73.5 [70] | 60.0 / 65.3 [60] |

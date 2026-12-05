# DeiT-S / ImageNet-1k, seed 2 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 72.9 / 81.3 [80] | 58.0 / 63.1 [70] | 52.0 / 56.2 [60] |
| Act-variance + LSQ (global) | 76.4 / 87.2 [80] | 72.2 / 80.6 [70] | 62.9 / 68.7 [60] |
| Act-variance + LSQ (budget) | 73.8 / 82.6 [80] | 60.7 / 66.3 [70] | 56.5 / 61.2 [60] |
| DVBP score + LSQ (budget) | 73.9 / 82.5 [80] | 61.0 / 66.6 [70] | 56.6 / 61.3 [60] |

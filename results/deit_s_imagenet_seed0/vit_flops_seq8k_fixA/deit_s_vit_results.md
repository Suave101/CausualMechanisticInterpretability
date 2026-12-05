# DeiT-S / ImageNet-1k, seed 0 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 72.5 / 80.8 [80] | 63.4 / 69.4 [70] | 52.3 / 56.5 [60] |
| Act-variance + LSQ (global) | 76.2 / 87.0 [80] | 72.2 / 80.8 [70] | 63.1 / 69.1 [60] |
| Act-variance + LSQ (budget) | 73.0 / 81.5 [80] | 65.2 / 71.5 [70] | 56.8 / 61.8 [60] |
| DVBP score + LSQ (budget) | 73.0 / 81.5 [80] | 65.4 / 71.8 [70] | 57.1 / 62.1 [60] |

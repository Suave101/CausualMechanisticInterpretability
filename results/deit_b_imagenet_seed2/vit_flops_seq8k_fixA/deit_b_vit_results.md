# DeiT-B / ImageNet-1k, seed 2 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.6 / 95.6 [80] | 78.8 / 88.4 [70] | 71.4 / 78.0 [60] |
| Act-variance + LSQ (global) | 81.6 / 95.2 [80] | 79.6 / 89.6 [70] | 70.7 / 77.1 [60] |
| Act-variance + LSQ (budget) | 81.6 / 95.4 [80] | 79.2 / 89.0 [70] | 72.1 / 78.8 [60] |
| DVBP score + LSQ (budget) | 81.7 / 95.4 [80] | 79.3 / 89.1 [70] | 72.1 / 78.7 [60] |

# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.7 / 95.4 [80] | 79.0 / 88.8 [70] | 71.7 / 78.3 [60] |
| Act-variance + LSQ (global) | 81.6 / 95.2 [80] | 79.4 / 89.5 [70] | 70.6 / 77.1 [60] |
| Act-variance + LSQ (budget) | 81.7 / 95.4 [80] | 79.3 / 89.2 [70] | 71.9 / 78.7 [60] |
| DVBP score + LSQ (budget) | 81.7 / 95.4 [80] | 79.3 / 89.2 [70] | 72.0 / 78.7 [60] |

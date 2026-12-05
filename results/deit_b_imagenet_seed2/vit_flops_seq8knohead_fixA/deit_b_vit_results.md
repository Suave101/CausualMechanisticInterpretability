# DeiT-B / ImageNet-1k, seed 2 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.7 / 95.5 [80] | 78.8 / 88.5 [70] | 71.9 / 78.5 [60] |
| Act-variance + LSQ (global) | 81.7 / 95.2 [80] | 79.6 / 89.6 [70] | 71.3 / 77.7 [60] |
| Act-variance + LSQ (budget) | 81.7 / 95.4 [80] | 79.3 / 89.0 [70] | 72.5 / 79.4 [60] |
| DVBP score + LSQ (budget) | 81.7 / 95.4 [80] | 79.3 / 89.1 [70] | 72.6 / 79.4 [60] |

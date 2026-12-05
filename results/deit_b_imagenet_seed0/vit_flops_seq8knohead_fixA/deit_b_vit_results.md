# DeiT-B / ImageNet-1k, seed 0 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.6 / 95.4 [80] | 78.7 / 88.3 [70] | 71.5 / 78.0 [60] |
| Act-variance + LSQ (global) | 81.6 / 95.2 [80] | 79.5 / 89.4 [70] | 71.2 / 77.4 [60] |
| Act-variance + LSQ (budget) | 81.8 / 95.5 [80] | 79.2 / 88.9 [70] | 72.8 / 79.6 [60] |
| DVBP score + LSQ (budget) | 81.8 / 95.5 [80] | 79.3 / 88.9 [70] | 72.8 / 79.6 [60] |

# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.0 / 93.9 [80] | 75.8 / 85.3 [70] | 62.4 / 68.3 [60] |
| Act-variance + LSQ (global) | 76.3 / 85.3 [80] | 72.0 / 79.2 [70] | 63.8 / 69.1 [60] |
| Act-variance + LSQ (budget) | 79.6 / 92.6 [80] | 75.2 / 84.0 [70] | 64.5 / 70.2 [60] |
| DVBP score + LSQ (budget) | 79.7 / 92.7 [80] | 75.2 / 84.1 [70] | 65.4 / 71.2 [60] |

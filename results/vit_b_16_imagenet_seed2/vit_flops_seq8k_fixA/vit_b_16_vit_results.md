# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.8 / 93.9 [80] | 75.8 / 85.3 [70] | 62.0 / 67.6 [60] |
| Act-variance + LSQ (global) | 76.1 / 85.2 [80] | 71.8 / 79.0 [70] | 63.8 / 69.4 [60] |
| Act-variance + LSQ (budget) | 79.5 / 92.3 [80] | 74.9 / 83.7 [70] | 64.1 / 70.0 [60] |
| DVBP score + LSQ (budget) | 79.6 / 92.4 [80] | 74.9 / 83.8 [70] | 64.8 / 70.9 [60] |

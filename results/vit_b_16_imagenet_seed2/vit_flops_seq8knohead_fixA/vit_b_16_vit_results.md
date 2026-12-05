# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 93.8 [80] | 76.1 / 85.6 [70] | 64.7 / 70.7 [60] |
| Act-variance + LSQ (global) | 77.4 / 87.0 [80] | 74.9 / 82.8 [70] | 69.3 / 75.8 [60] |
| Act-variance + LSQ (budget) | 79.6 / 92.3 [80] | 75.1 / 84.0 [70] | 66.8 / 73.0 [60] |
| DVBP score + LSQ (budget) | 79.6 / 92.4 [80] | 75.1 / 84.1 [70] | 67.1 / 73.4 [60] |

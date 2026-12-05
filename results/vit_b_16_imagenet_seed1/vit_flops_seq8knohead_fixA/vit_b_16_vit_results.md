# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.0 / 93.8 [80] | 76.1 / 85.5 [70] | 64.6 / 70.7 [60] |
| Act-variance + LSQ (global) | 77.3 / 86.9 [80] | 74.7 / 82.8 [70] | 69.1 / 75.6 [60] |
| Act-variance + LSQ (budget) | 79.7 / 92.5 [80] | 75.4 / 84.3 [70] | 67.0 / 73.3 [60] |
| DVBP score + LSQ (budget) | 79.7 / 92.6 [80] | 75.3 / 84.3 [70] | 67.5 / 73.8 [60] |

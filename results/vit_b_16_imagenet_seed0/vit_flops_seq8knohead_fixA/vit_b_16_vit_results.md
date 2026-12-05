# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 93.8 [80] | 76.2 / 85.8 [70] | 66.8 / 73.2 [60] |
| Act-variance + LSQ (global) | 77.3 / 86.9 [80] | 74.7 / 82.7 [70] | 69.3 / 75.8 [60] |
| Act-variance + LSQ (budget) | 79.7 / 92.5 [80] | 75.7 / 84.8 [70] | 68.1 / 74.5 [60] |
| DVBP score + LSQ (budget) | 79.6 / 92.5 [80] | 75.7 / 84.8 [70] | 68.7 / 75.3 [60] |

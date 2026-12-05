# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 93.8 [80] | 75.9 / 85.5 [70] | 65.5 / 71.6 [60] |
| Act-variance + LSQ (global) | 76.2 / 85.2 [80] | 72.1 / 79.2 [70] | 64.1 / 69.5 [60] |
| Act-variance + LSQ (budget) | 79.5 / 92.4 [80] | 75.4 / 84.5 [70] | 66.8 / 72.9 [60] |
| DVBP score + LSQ (budget) | 79.6 / 92.5 [80] | 75.4 / 84.6 [70] | 67.4 / 73.8 [60] |

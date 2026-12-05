# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 94.0 [80] | 76.0 / 85.9 [70] | 62.4 / 68.1 [60] |
| Act-variance + LSQ (budget) | 79.2 / 91.6 [80] | 74.7 / 83.3 [70] | 54.3 / 58.3 [60] |
| DVBP score + LSQ (budget) | 79.2 / 91.5 [80] | 74.7 / 83.3 [70] | 54.1 / 58.1 [60] |

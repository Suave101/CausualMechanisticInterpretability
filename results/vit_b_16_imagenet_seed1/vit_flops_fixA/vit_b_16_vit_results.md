# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.0 / 94.0 [80] | 75.9 / 85.8 [70] | 66.1 / 72.5 [60] |
| Act-variance + LSQ (budget) | 79.4 / 91.6 [80] | 74.6 / 82.9 [70] | 66.6 / 72.4 [60] |
| DVBP score + LSQ (budget) | 79.4 / 91.6 [80] | 74.6 / 83.0 [70] | 67.0 / 72.7 [60] |

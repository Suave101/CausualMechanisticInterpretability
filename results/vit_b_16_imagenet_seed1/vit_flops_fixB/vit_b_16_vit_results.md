# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.0 / 94.0 [80] | 75.9 / 85.6 [70] | 57.8 / 62.4 [60] |
| Act-variance + LSQ (budget) | 79.4 / 91.6 [80] | 74.4 / 82.7 [70] | 50.0 / 53.5 [60] |
| DVBP score + LSQ (budget) | 79.4 / 91.6 [80] | 74.6 / 82.8 [70] | 50.6 / 54.2 [60] |

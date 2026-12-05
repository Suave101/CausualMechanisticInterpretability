# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.8 / 94.0 [80] | 75.9 / 85.8 [70] | 60.8 / 66.0 [60] |
| Act-variance + LSQ (budget) | 79.3 / 91.6 [80] | 74.3 / 82.7 [70] | 52.5 / 56.3 [60] |
| DVBP score + LSQ (budget) | 79.3 / 91.6 [80] | 74.4 / 83.0 [70] | 52.7 / 56.5 [60] |

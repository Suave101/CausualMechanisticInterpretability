# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.8 / 97.4 [87] | 80.0 / 94.4 [81] | 78.3 / 90.2 [75] | 74.4 / 83.5 [68] | 63.9 / 69.8 [62] |
| Act-variance + LSQ (budget) | 80.6 / 95.7 [87] | 79.6 / 92.4 [81] | 77.4 / 87.4 [75] | 73.1 / 81.0 [68] | 55.1 / 59.3 [62] |
| DVBP score + LSQ (budget) | 80.6 / 95.7 [87] | 79.6 / 92.4 [81] | 77.4 / 87.4 [75] | 73.2 / 81.1 [68] | 55.1 / 59.2 [62] |

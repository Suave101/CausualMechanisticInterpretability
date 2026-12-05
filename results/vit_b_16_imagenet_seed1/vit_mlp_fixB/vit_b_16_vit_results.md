# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.8 / 97.4 [87] | 80.1 / 94.5 [81] | 78.3 / 90.3 [75] | 74.3 / 83.1 [68] | 64.2 / 70.0 [62] |
| Act-variance + LSQ (budget) | 80.6 / 95.6 [87] | 79.6 / 92.2 [81] | 77.3 / 87.4 [75] | 72.8 / 80.4 [68] | 55.4 / 59.7 [62] |
| DVBP score + LSQ (budget) | 80.6 / 95.6 [87] | 79.6 / 92.2 [81] | 77.2 / 87.4 [75] | 72.8 / 80.4 [68] | 56.2 / 60.4 [62] |

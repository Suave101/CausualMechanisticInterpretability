# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.9 / 97.5 [87] | 80.0 / 94.6 [81] | 78.3 / 90.4 [75] | 74.4 / 83.4 [68] | 66.1 / 72.3 [62] |
| Act-variance + LSQ (budget) | 80.6 / 95.8 [87] | 79.6 / 92.4 [81] | 77.2 / 87.5 [75] | 72.9 / 80.7 [68] | 57.0 / 61.4 [62] |
| DVBP score + LSQ (budget) | 80.6 / 95.8 [87] | 79.6 / 92.4 [81] | 77.3 / 87.6 [75] | 72.8 / 80.8 [68] | 57.4 / 61.8 [62] |

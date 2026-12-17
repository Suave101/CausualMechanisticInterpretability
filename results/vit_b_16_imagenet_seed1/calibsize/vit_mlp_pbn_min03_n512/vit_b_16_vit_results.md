# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 94.1 [81] | 78.2 / 90.2 [75] | 68.8 / 75.8 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.5 / 87.3 [81] | 75.7 / 84.4 [75] | 70.3 / 76.9 [62] |

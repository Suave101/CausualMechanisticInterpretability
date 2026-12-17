# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 94.3 [81] | 78.1 / 90.1 [75] | 68.4 / 75.5 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.6 / 87.5 [81] | 75.7 / 84.4 [75] | 69.7 / 76.3 [62] |

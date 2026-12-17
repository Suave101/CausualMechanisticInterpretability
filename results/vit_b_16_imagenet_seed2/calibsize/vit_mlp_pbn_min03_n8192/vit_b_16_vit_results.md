# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.1 / 94.3 [81] | 78.3 / 90.2 [75] | 68.6 / 75.7 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.7 / 87.6 [81] | 76.1 / 84.8 [75] | 71.1 / 77.8 [62] |

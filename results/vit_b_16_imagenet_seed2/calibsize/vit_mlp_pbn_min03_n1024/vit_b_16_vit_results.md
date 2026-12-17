# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.1 / 94.5 [81] | 78.2 / 90.1 [75] | 68.1 / 75.2 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.7 / 87.6 [81] | 75.8 / 84.4 [75] | 70.3 / 77.0 [62] |

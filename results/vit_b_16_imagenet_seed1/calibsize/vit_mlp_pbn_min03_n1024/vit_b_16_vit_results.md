# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.1 / 94.6 [81] | 78.4 / 90.4 [75] | 68.4 / 75.2 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.6 / 87.6 [81] | 76.0 / 84.6 [75] | 70.4 / 77.0 [62] |

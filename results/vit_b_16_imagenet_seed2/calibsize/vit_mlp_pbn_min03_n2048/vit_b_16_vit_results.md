# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.1 / 94.3 [81] | 78.3 / 90.3 [75] | 68.4 / 75.5 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.6 / 87.6 [81] | 76.0 / 84.5 [75] | 70.5 / 77.2 [62] |

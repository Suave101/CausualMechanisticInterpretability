# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.0 / 94.4 [81] | 78.3 / 90.6 [75] | 68.1 / 74.9 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.6 / 87.5 [81] | 76.0 / 84.6 [75] | 70.6 / 77.3 [62] |

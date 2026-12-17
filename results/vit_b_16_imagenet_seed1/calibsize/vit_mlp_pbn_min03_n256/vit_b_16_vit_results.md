# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.2 / 92.0 [81] | 77.4 / 88.4 [75] | 67.2 / 73.8 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.4 / 87.2 [81] | 75.5 / 84.0 [75] | 70.2 / 76.7 [62] |

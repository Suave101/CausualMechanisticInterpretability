# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.4 / 93.1 [81] | 77.0 / 88.4 [75] | 66.6 / 73.4 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.3 / 87.1 [81] | 75.6 / 84.0 [75] | 70.0 / 76.5 [62] |

# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.4 / 95.7 [81] | 80.0 / 91.6 [75] | 69.4 / 76.5 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 80.3 / 93.2 [81] | 78.3 / 88.9 [75] | 68.5 / 75.1 [62] |

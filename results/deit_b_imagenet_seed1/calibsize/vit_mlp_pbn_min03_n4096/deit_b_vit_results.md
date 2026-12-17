# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.4 / 95.7 [81] | 80.0 / 91.7 [75] | 71.4 / 78.8 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 81.0 / 94.0 [81] | 79.1 / 90.2 [75] | 70.1 / 77.0 [62] |

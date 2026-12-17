# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.2 / 95.2 [81] | 77.9 / 88.9 [75] | 65.9 / 72.4 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 78.4 / 90.5 [81] | 74.7 / 84.5 [75] | 64.0 / 70.1 [62] |

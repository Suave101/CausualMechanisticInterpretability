# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.5 / 95.6 [81] | 80.0 / 91.7 [75] | 72.1 / 79.4 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 81.1 / 94.3 [81] | 79.4 / 90.5 [75] | 70.4 / 77.3 [62] |

# DeiT-B / ImageNet-1k, seed 0 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 30 | 40 | 60 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.5 / 95.6 [81] | 80.0 / 91.7 [75] | 70.4 / 77.2 [62] |
| DVBP + OB2C (denoised var + LSQ, global) | 80.4 / 93.3 [81] | 78.3 / 89.0 [75] | 68.5 / 75.1 [62] |

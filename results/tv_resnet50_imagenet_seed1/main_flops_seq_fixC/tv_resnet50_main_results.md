# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.1 / 72.8 [56] | 50.8 / 56.2 [46] | 31.9 / 34.9 [37] |
| Causal + LSQ + budget (s=0.3) | 60.4 / 68.2 [56] | 41.9 / 46.0 [46] | 23.9 / 26.0 [37] |
| Causal + budget | 59.7 / 67.0 [56] | 39.6 / 43.2 [46] | 22.9 / 24.8 [37] |

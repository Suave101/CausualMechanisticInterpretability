# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.0 / 72.5 [56] | 50.4 / 55.4 [46] | 33.2 / 35.9 [37] |
| Causal + LSQ + budget (s=0.3) | 58.1 / 64.7 [56] | 39.4 / 43.1 [46] | 21.8 / 23.5 [37] |
| Causal + budget | 56.6 / 62.9 [56] | 36.7 / 39.9 [46] | 19.0 / 20.5 [37] |

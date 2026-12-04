# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.7 / 73.4 [56] | 50.9 / 56.4 [46] | 31.9 / 34.6 [37] |
| Causal + LSQ + budget (s=0.3) | 60.2 / 67.6 [56] | 41.3 / 45.1 [46] | 23.4 / 25.0 [37] |
| Causal + budget | 59.1 / 66.2 [56] | 39.5 / 43.1 [46] | 21.7 / 23.3 [37] |

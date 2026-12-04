# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 65.1 / 74.1 [56] | 51.4 / 57.1 [46] | 31.4 / 34.3 [37] |
| Causal + LSQ + budget (s=0.3) | 59.7 / 66.8 [56] | 38.6 / 42.2 [46] | 21.6 / 23.4 [37] |
| Causal + budget | 55.3 / 61.7 [56] | 36.3 / 39.6 [46] | 17.8 / 19.4 [37] |

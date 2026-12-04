# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.7 / 73.5 [56] | 50.2 / 55.3 [46] | 32.0 / 34.7 [37] |
| Causal + LSQ + budget (s=0.3) | 58.7 / 65.6 [56] | 39.2 / 42.7 [46] | 21.8 / 23.5 [37] |
| Causal + budget | 59.0 / 66.1 [56] | 37.4 / 40.7 [46] | 18.4 / 19.9 [37] |

# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 65.1 / 74.0 [56] | 50.7 / 56.0 [46] | 30.6 / 33.1 [37] |
| Causal + LSQ + budget (s=0.3) | 58.4 / 65.2 [56] | 38.6 / 41.9 [46] | 21.6 / 23.3 [37] |
| Causal + budget | 58.6 / 65.6 [56] | 37.6 / 40.9 [46] | 19.4 / 20.6 [37] |

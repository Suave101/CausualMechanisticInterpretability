# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.8 / 73.8 [56] | 51.8 / 57.5 [46] | 30.7 / 33.5 [37] |
| Causal + LSQ + budget (s=0.3) | 59.8 / 67.0 [56] | 37.9 / 41.3 [46] | 20.9 / 22.7 [37] |
| Causal + budget | 55.0 / 61.3 [56] | 35.8 / 39.1 [46] | 19.3 / 20.9 [37] |

# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.9 / 73.6 [56] | 52.5 / 58.0 [46] | 30.8 / 33.4 [37] |
| Causal + LSQ + budget (s=0.3) | 61.1 / 68.8 [56] | 45.0 / 49.6 [46] | 21.0 / 22.8 [37] |
| Causal + budget | 23.0 / 24.7 [56] | 5.9 / 6.3 [46] | 1.5 / 1.6 [37] |

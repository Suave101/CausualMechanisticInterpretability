# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.8 / 73.5 [56] | 52.6 / 58.3 [46] | 30.6 / 33.2 [37] |
| Causal + LSQ + budget (s=0.3) | 61.6 / 69.0 [56] | 45.3 / 49.9 [46] | 20.9 / 22.5 [37] |
| Causal + budget | 24.4 / 26.1 [56] | 6.5 / 7.0 [46] | 1.3 / 1.4 [37] |

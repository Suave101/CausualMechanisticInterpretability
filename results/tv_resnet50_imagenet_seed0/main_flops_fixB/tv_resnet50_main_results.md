# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.0 / 72.3 [56] | 52.4 / 57.8 [46] | 32.2 / 34.9 [37] |
| Causal + LSQ + budget (s=0.3) | 60.8 / 68.0 [56] | 42.9 / 46.9 [46] | 20.3 / 21.8 [37] |
| Causal + budget | 23.8 / 25.5 [56] | 6.7 / 7.1 [46] | 2.0 / 2.1 [37] |

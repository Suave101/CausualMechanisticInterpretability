# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 63.8 / 71.8 [56] | 49.8 / 54.8 [46] | 31.8 / 34.6 [37] |
| Causal + LSQ + budget (s=0.3) | 60.1 / 67.3 [56] | 42.5 / 46.3 [46] | 16.3 / 17.6 [37] |
| Causal + budget | 21.2 / 22.8 [56] | 5.4 / 5.9 [46] | 2.0 / 2.0 [37] |

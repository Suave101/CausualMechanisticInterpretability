# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 63.5 / 71.6 [56] | 50.7 / 55.7 [46] | 32.0 / 34.8 [37] |
| Causal + LSQ + budget (s=0.3) | 58.1 / 64.7 [56] | 39.8 / 43.2 [46] | 21.0 / 22.6 [37] |
| Causal + budget | 56.7 / 63.0 [56] | 36.8 / 40.2 [46] | 20.6 / 22.2 [37] |

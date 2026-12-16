# ResNet-50 (ImageNet) / ImageNet-1k, seed 4 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 66.3 / 75.9 [56] | 51.1 / 56.6 [46] | 31.5 / 34.2 [37] |
| Causal + LSQ + budget (s=0.3) | 58.4 / 65.2 [56] | 40.4 / 44.0 [46] | 21.5 / 23.1 [37] |
| Causal + budget | 57.0 / 63.4 [56] | 36.2 / 39.2 [46] | 18.6 / 19.9 [37] |

# ResNet-50 (ImageNet) / ImageNet-1k, seed 3 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 65.7 / 74.8 [56] | 51.2 / 56.8 [46] | 30.1 / 32.7 [37] |
| Causal + LSQ + budget (s=0.3) | 59.5 / 66.8 [56] | 40.6 / 44.3 [46] | 22.0 / 23.7 [37] |
| Causal + budget | 57.6 / 64.4 [56] | 36.9 / 40.1 [46] | 21.0 / 22.6 [37] |

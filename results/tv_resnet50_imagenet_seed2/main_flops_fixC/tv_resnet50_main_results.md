# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.6 / 73.4 [56] | 51.2 / 56.8 [46] | 30.0 / 32.7 [37] |
| Causal + LSQ + budget (s=0.3) | 61.6 / 69.1 [56] | 45.1 / 49.5 [46] | 20.0 / 21.6 [37] |
| Causal + budget | 21.7 / 23.4 [56] | 4.8 / 5.1 [46] | 1.4 / 1.5 [37] |

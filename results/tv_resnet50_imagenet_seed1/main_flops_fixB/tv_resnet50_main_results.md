# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.8 / 73.4 [56] | 51.7 / 57.1 [46] | 31.2 / 33.8 [37] |
| Causal + LSQ + budget (s=0.3) | 61.1 / 68.4 [56] | 42.6 / 46.6 [46] | 17.4 / 18.8 [37] |
| Causal + budget | 22.9 / 24.5 [56] | 5.7 / 6.2 [46] | 1.9 / 2.1 [37] |

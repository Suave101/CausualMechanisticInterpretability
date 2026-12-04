# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.5 / 72.8 [56] | 50.7 / 56.0 [46] | 31.6 / 34.5 [37] |
| Causal + LSQ + budget (s=0.3) | 60.4 / 67.5 [56] | 42.4 / 46.2 [46] | 20.6 / 22.1 [37] |
| Causal + budget | 19.9 / 21.2 [56] | 4.9 / 5.2 [46] | 1.8 / 1.9 [37] |

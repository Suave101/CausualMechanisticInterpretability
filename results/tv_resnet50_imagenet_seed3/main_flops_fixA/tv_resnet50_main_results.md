# ResNet-50 (ImageNet) / ImageNet-1k, seed 3 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 65.8 / 74.6 [56] | 53.1 / 58.6 [46] | 32.5 / 35.3 [37] |
| Causal + LSQ + budget (s=0.3) | 60.6 / 68.0 [56] | 44.5 / 48.8 [46] | 20.6 / 22.2 [37] |
| Causal + budget | 18.3 / 19.7 [56] | 4.6 / 5.0 [46] | 1.7 / 1.8 [37] |

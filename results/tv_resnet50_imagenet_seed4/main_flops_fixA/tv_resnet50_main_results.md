# ResNet-50 (ImageNet) / ImageNet-1k, seed 4 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 65.9 / 74.7 [56] | 53.0 / 58.4 [46] | 32.7 / 35.6 [37] |
| Causal + LSQ + budget (s=0.3) | 61.3 / 68.6 [56] | 43.2 / 47.1 [46] | 19.9 / 21.3 [37] |
| Causal + budget | 16.6 / 17.7 [56] | 5.3 / 5.6 [46] | 1.5 / 1.7 [37] |

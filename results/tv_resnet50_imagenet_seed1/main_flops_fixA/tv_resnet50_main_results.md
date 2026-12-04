# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.9 / 73.5 [56] | 53.0 / 58.5 [46] | 33.0 / 35.9 [37] |
| Causal + LSQ + budget (s=0.3) | 61.4 / 68.7 [56] | 43.2 / 47.3 [46] | 18.8 / 20.3 [37] |
| Causal + budget | 21.5 / 23.0 [56] | 5.4 / 5.8 [46] | 1.7 / 1.9 [37] |

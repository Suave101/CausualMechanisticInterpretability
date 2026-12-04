# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.3 / 72.6 [56] | 53.1 / 58.7 [46] | 32.7 / 35.5 [37] |
| Causal + LSQ + budget (s=0.3) | 61.4 / 68.5 [56] | 44.4 / 48.7 [46] | 22.3 / 24.0 [37] |
| Causal + budget | 22.3 / 23.9 [56] | 5.6 / 5.9 [46] | 2.4 / 2.5 [37] |

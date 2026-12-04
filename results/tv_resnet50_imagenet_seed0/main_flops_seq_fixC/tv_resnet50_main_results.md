# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.2 / 73.0 [56] | 51.0 / 56.4 [46] | 32.0 / 34.8 [37] |
| Causal + LSQ + budget (s=0.3) | 58.9 / 65.8 [56] | 40.6 / 44.5 [46] | 23.6 / 25.5 [37] |
| Causal + budget | 58.8 / 65.9 [56] | 38.8 / 42.4 [46] | 22.6 / 24.4 [37] |

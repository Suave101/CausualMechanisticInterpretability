# ResNet-18 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.4 / 79.1 [70] | 48.9 / 56.4 [50] | 12.9 / 14.5 [30] |
| Causal + LSQ + budget (s=0.3) | 62.2 / 75.4 [70] | 42.3 / 48.4 [50] | 7.7 / 8.5 [30] |
| Causal + budget | 62.2 / 75.3 [70] | 40.1 / 45.5 [50] | 7.0 / 7.8 [30] |

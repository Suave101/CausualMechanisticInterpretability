# ResNet-18 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.4 / 72.3 [70] | 37.9 / 42.5 [50] | 6.3 / 7.0 [30] |
| Causal + LSQ + budget (s=0.3) | 55.3 / 64.0 [70] | 24.0 / 26.4 [50] | 1.9 / 2.2 [30] |
| Causal + budget | 27.2 / 30.1 [70] | 2.3 / 2.5 [50] | 0.3 / 0.3 [30] |

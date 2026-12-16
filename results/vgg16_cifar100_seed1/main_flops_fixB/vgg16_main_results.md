# VGG-16-BN / CIFAR-100, seed 1 (teacher acc 72.36%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 66.4 / 78.6 [70] | 62.4 / 72.2 [50] | 49.5 / 55.3 [30] |
| Causal + LSQ + budget (s=0.3) | 65.1 / 76.3 [70] | 59.1 / 67.4 [50] | 44.9 / 49.4 [30] |
| Causal + budget | 56.6 / 63.4 [70] | 37.0 / 39.8 [50] | 12.1 / 12.8 [30] |

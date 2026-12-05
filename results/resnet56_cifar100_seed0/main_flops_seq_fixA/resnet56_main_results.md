# ResNet-56 / CIFAR-100, seed 0 (teacher acc 71.05%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 68.5 / 83.3 [70] | 62.1 / 70.1 [50] | 38.7 / 41.6 [30] |
| Causal + LSQ + budget (s=0.3) | 68.7 / 84.1 [70] | 60.0 / 67.5 [50] | 34.5 / 36.5 [30] |
| Causal + budget | 68.7 / 83.7 [70] | 59.4 / 66.5 [50] | 33.5 / 35.4 [30] |

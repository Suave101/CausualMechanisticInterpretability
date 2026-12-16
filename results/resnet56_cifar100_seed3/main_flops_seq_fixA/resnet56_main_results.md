# ResNet-56 / CIFAR-100, seed 3 (teacher acc 70.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 69.0 / 84.5 [70] | 62.0 / 70.0 [50] | 37.9 / 40.3 [30] |
| Causal + LSQ + budget (s=0.3) | 67.8 / 81.8 [70] | 59.4 / 67.2 [50] | 34.6 / 37.0 [30] |
| Causal + budget | 67.6 / 81.9 [70] | 58.4 / 65.4 [50] | 33.9 / 36.3 [30] |

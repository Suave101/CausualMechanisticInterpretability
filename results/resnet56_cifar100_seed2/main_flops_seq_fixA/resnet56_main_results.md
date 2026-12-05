# ResNet-56 / CIFAR-100, seed 2 (teacher acc 71.01%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 68.4 / 83.5 [70] | 60.8 / 69.0 [50] | 38.2 / 40.9 [30] |
| Causal + LSQ + budget (s=0.3) | 67.4 / 81.9 [70] | 60.5 / 68.4 [50] | 34.8 / 36.9 [30] |
| Causal + budget | 67.8 / 82.2 [70] | 59.3 / 66.4 [50] | 34.6 / 36.5 [30] |

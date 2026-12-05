# ResNet-56 / CIFAR-100, seed 1 (teacher acc 70.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 67.9 / 82.3 [70] | 62.2 / 69.4 [50] | 38.6 / 41.4 [30] |
| Causal + LSQ + budget (s=0.3) | 67.2 / 80.6 [70] | 59.4 / 66.2 [50] | 34.5 / 36.8 [30] |
| Causal + budget | 68.0 / 81.8 [70] | 57.6 / 63.6 [50] | 33.5 / 36.0 [30] |

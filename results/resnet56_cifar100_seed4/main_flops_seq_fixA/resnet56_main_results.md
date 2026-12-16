# ResNet-56 / CIFAR-100, seed 4 (teacher acc 70.40%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 67.7 / 82.0 [70] | 61.6 / 69.4 [50] | 38.0 / 40.6 [30] |
| Causal + LSQ + budget (s=0.3) | 68.1 / 83.3 [70] | 59.3 / 66.5 [50] | 34.1 / 36.2 [30] |
| Causal + budget | 67.9 / 83.0 [70] | 57.4 / 64.0 [50] | 33.1 / 35.1 [30] |

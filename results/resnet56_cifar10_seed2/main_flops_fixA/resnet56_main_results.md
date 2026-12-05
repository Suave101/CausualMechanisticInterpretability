# ResNet-56 / CIFAR-10, seed 2 (teacher acc 93.58%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 90.5 / 93.3 [70] | 82.0 / 83.7 [50] | 64.0 / 64.8 [30] |
| Causal + LSQ + budget (s=0.3) | 86.8 / 89.0 [70] | 75.8 / 77.1 [50] | 46.9 / 47.6 [30] |
| Causal + budget | 84.7 / 86.4 [70] | 62.2 / 63.2 [50] | 24.2 / 24.2 [30] |

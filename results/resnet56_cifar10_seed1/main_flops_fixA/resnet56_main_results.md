# ResNet-56 / CIFAR-10, seed 1 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 89.0 / 91.4 [70] | 84.9 / 86.9 [50] | 59.4 / 60.0 [30] |
| Causal + LSQ + budget (s=0.3) | 84.4 / 86.2 [70] | 75.3 / 76.8 [50] | 45.6 / 46.1 [30] |
| Causal + budget | 81.2 / 82.7 [70] | 62.4 / 63.1 [50] | 31.1 / 31.3 [30] |

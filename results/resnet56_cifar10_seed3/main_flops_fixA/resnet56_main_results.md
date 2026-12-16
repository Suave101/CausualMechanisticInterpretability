# ResNet-56 / CIFAR-10, seed 3 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 88.4 / 90.7 [70] | 83.2 / 85.3 [50] | 57.8 / 58.9 [30] |
| Causal + LSQ + budget (s=0.3) | 84.5 / 86.2 [70] | 72.0 / 73.2 [50] | 44.5 / 45.1 [30] |
| Causal + budget | 79.4 / 80.7 [70] | 58.0 / 59.1 [50] | 28.4 / 29.0 [30] |

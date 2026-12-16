# ResNet-56 / CIFAR-10, seed 3 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 88.2 / 90.3 [70] | 79.9 / 81.6 [50] | 62.9 / 64.2 [30] |
| Causal + LSQ + budget (s=0.3) | 84.9 / 86.5 [70] | 75.1 / 76.6 [50] | 44.9 / 45.3 [30] |
| Causal + budget | 79.9 / 81.3 [70] | 57.8 / 58.5 [50] | 33.0 / 33.3 [30] |

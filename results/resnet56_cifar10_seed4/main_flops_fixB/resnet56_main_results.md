# ResNet-56 / CIFAR-10, seed 4 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 87.0 / 89.0 [70] | 75.2 / 76.7 [50] | 54.0 / 54.9 [30] |
| Causal + LSQ + budget (s=0.3) | 86.5 / 88.5 [70] | 79.1 / 80.8 [50] | 55.8 / 56.8 [30] |
| Causal + budget | 83.5 / 84.6 [70] | 61.8 / 62.4 [50] | 35.0 / 35.1 [30] |

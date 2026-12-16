# ResNet-56 / CIFAR-10, seed 1 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 88.7 / 90.9 [70] | 83.1 / 84.5 [50] | 60.5 / 61.4 [30] |
| Causal + LSQ + budget (s=0.3) | 84.4 / 86.0 [70] | 74.0 / 75.5 [50] | 56.1 / 56.6 [30] |
| Causal + budget | 80.5 / 81.8 [70] | 62.2 / 62.9 [50] | 32.0 / 32.2 [30] |

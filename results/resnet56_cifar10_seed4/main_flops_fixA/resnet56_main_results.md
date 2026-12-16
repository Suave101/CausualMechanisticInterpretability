# ResNet-56 / CIFAR-10, seed 4 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 87.0 / 89.1 [70] | 80.5 / 82.1 [50] | 59.9 / 60.9 [30] |
| Causal + LSQ + budget (s=0.3) | 85.5 / 87.6 [70] | 76.4 / 77.5 [50] | 42.3 / 43.0 [30] |
| Causal + budget | 82.2 / 83.2 [70] | 58.5 / 58.7 [50] | 25.8 / 26.1 [30] |

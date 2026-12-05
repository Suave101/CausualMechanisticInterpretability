# ResNet-18 / CIFAR-10, seed 0 (teacher acc 94.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.1 / 95.7 [70] | 91.5 / 93.8 [50] | 84.9 / 86.2 [30] |
| Causal + LSQ + budget (s=0.3) | 91.9 / 94.3 [70] | 89.5 / 91.1 [50] | 76.2 / 77.5 [30] |
| Causal + budget | 90.1 / 92.3 [70] | 82.5 / 83.9 [50] | 46.1 / 46.5 [30] |

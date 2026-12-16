# ResNet-18 / CIFAR-10, seed 3 (teacher acc 94.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.3 / 96.0 [70] | 92.0 / 93.9 [50] | 86.2 / 87.6 [30] |
| Causal + LSQ + budget (s=0.3) | 91.5 / 93.5 [70] | 89.1 / 90.9 [50] | 81.5 / 82.7 [30] |
| Causal + budget | 88.7 / 90.4 [70] | 81.5 / 82.5 [50] | 65.2 / 66.0 [30] |

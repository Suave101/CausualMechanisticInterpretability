# ResNet-56 / CIFAR-10, seed 0 (teacher acc 93.48%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 89.4 / 91.9 [70] | 84.9 / 86.8 [50] | 57.0 / 57.8 [30] |
| Causal + LSQ + budget (s=0.3) | 85.3 / 87.4 [70] | 75.3 / 76.9 [50] | 45.1 / 45.7 [30] |
| Causal + budget | 86.2 / 88.0 [70] | 66.1 / 67.3 [50] | 33.9 / 34.4 [30] |

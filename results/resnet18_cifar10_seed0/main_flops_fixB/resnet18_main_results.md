# ResNet-18 / CIFAR-10, seed 0 (teacher acc 94.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.0 / 95.8 [70] | 91.5 / 93.7 [50] | 87.4 / 89.1 [30] |
| Causal + LSQ + budget (s=0.3) | 92.0 / 94.5 [70] | 89.8 / 91.5 [50] | 78.7 / 80.1 [30] |
| Causal + budget | 90.1 / 92.3 [70] | 84.1 / 85.5 [50] | 61.0 / 61.4 [30] |

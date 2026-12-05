# ResNet-18 / CIFAR-10, seed 2 (teacher acc 94.87%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.9 / 95.5 [70] | 92.0 / 94.3 [50] | 86.0 / 87.7 [30] |
| Causal + LSQ + budget (s=0.3) | 92.4 / 94.8 [70] | 89.8 / 91.8 [50] | 77.9 / 79.4 [30] |
| Causal + budget | 90.0 / 91.9 [70] | 83.6 / 85.0 [50] | 57.2 / 57.8 [30] |

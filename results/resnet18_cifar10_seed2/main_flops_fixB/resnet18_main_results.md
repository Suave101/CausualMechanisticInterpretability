# ResNet-18 / CIFAR-10, seed 2 (teacher acc 94.87%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.9 / 95.5 [70] | 91.5 / 93.7 [50] | 87.8 / 89.4 [30] |
| Causal + LSQ + budget (s=0.3) | 92.4 / 94.8 [70] | 90.4 / 92.5 [50] | 80.8 / 82.3 [30] |
| Causal + budget | 90.0 / 91.9 [70] | 82.4 / 83.7 [50] | 57.1 / 57.8 [30] |

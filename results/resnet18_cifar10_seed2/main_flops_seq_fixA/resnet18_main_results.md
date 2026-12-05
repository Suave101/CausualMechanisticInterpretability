# ResNet-18 / CIFAR-10, seed 2 (teacher acc 94.87%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 94.3 / 98.1 [70] | 93.5 / 96.6 [50] | 90.1 / 92.3 [30] |
| Causal + LSQ + budget (s=0.3) | 94.5 / 98.3 [70] | 93.8 / 97.0 [50] | 89.4 / 91.2 [30] |
| Causal + budget | 94.3 / 98.0 [70] | 93.5 / 96.7 [50] | 89.2 / 90.9 [30] |

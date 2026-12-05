# ResNet-18 / CIFAR-10, seed 0 (teacher acc 94.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 94.4 / 98.1 [70] | 93.7 / 96.7 [50] | 89.9 / 91.8 [30] |
| Causal + LSQ + budget (s=0.3) | 94.3 / 98.2 [70] | 93.4 / 96.3 [50] | 88.2 / 89.7 [30] |
| Causal + budget | 94.4 / 98.3 [70] | 93.5 / 96.4 [50] | 88.0 / 89.5 [30] |

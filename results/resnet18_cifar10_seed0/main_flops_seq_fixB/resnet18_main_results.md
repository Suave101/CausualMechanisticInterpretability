# ResNet-18 / CIFAR-10, seed 0 (teacher acc 94.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 94.5 / 98.3 [70] | 94.0 / 96.9 [50] | 91.4 / 93.7 [30] |
| Causal + LSQ + budget (s=0.3) | 94.4 / 98.2 [70] | 93.7 / 96.6 [50] | 89.2 / 91.0 [30] |
| Causal + budget | 94.4 / 98.3 [70] | 93.7 / 96.6 [50] | 89.5 / 91.2 [30] |

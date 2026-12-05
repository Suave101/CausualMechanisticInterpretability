# ResNet-18 / CIFAR-10, seed 1 (teacher acc 94.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 94.5 / 98.3 [70] | 93.2 / 96.0 [50] | 90.4 / 92.4 [30] |
| Causal + LSQ + budget (s=0.3) | 94.5 / 98.3 [70] | 93.4 / 96.2 [50] | 89.2 / 91.0 [30] |
| Causal + budget | 94.4 / 98.1 [70] | 93.6 / 96.3 [50] | 89.0 / 90.6 [30] |

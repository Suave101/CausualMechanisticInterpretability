# ResNet-18 / CIFAR-10, seed 3 (teacher acc 94.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 94.2 / 97.8 [70] | 93.6 / 96.5 [50] | 90.3 / 92.3 [30] |
| Causal + LSQ + budget (s=0.3) | 94.4 / 98.1 [70] | 93.2 / 96.1 [50] | 88.7 / 90.5 [30] |
| Causal + budget | 94.2 / 97.6 [70] | 93.0 / 95.9 [50] | 88.5 / 90.2 [30] |

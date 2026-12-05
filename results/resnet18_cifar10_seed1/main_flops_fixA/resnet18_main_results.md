# ResNet-18 / CIFAR-10, seed 1 (teacher acc 94.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.5 / 96.3 [70] | 90.7 / 92.8 [50] | 85.8 / 87.5 [30] |
| Causal + LSQ + budget (s=0.3) | 92.3 / 94.9 [70] | 89.6 / 91.5 [50] | 78.5 / 79.6 [30] |
| Causal + budget | 90.0 / 92.0 [70] | 81.1 / 82.2 [50] | 50.7 / 51.1 [30] |

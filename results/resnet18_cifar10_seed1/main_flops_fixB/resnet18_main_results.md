# ResNet-18 / CIFAR-10, seed 1 (teacher acc 94.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.7 / 96.5 [70] | 89.5 / 91.4 [50] | 86.0 / 87.7 [30] |
| Causal + LSQ + budget (s=0.3) | 92.2 / 94.7 [70] | 90.0 / 92.1 [50] | 81.0 / 82.1 [30] |
| Causal + budget | 90.0 / 92.0 [70] | 80.9 / 81.9 [50] | 61.9 / 62.5 [30] |

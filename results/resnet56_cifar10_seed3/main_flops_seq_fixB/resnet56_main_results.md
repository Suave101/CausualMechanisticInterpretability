# ResNet-56 / CIFAR-10, seed 3 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.5 / 95.7 [70] | 89.5 / 91.8 [50] | 84.0 / 85.7 [30] |
| Causal + LSQ + budget (s=0.3) | 92.4 / 96.0 [70] | 89.5 / 92.2 [50] | 78.0 / 79.5 [30] |
| Causal + budget | 91.6 / 94.8 [70] | 88.5 / 90.8 [50] | 79.8 / 81.1 [30] |

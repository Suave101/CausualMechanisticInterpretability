# ResNet-56 / CIFAR-10, seed 3 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.4 / 95.7 [70] | 89.7 / 92.0 [50] | 79.7 / 81.2 [30] |
| Causal + LSQ + budget (s=0.3) | 92.3 / 95.9 [70] | 88.5 / 91.3 [50] | 77.0 / 78.6 [30] |
| Causal + budget | 91.6 / 94.5 [70] | 88.0 / 90.4 [50] | 76.5 / 78.1 [30] |

# ResNet-18 / CIFAR-10, seed 3 (teacher acc 94.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.1 / 95.7 [70] | 91.8 / 93.7 [50] | 85.2 / 86.5 [30] |
| Causal + LSQ + budget (s=0.3) | 91.5 / 93.5 [70] | 88.9 / 90.7 [50] | 76.7 / 77.6 [30] |
| Causal + budget | 88.7 / 90.4 [70] | 81.3 / 82.3 [50] | 52.9 / 53.4 [30] |

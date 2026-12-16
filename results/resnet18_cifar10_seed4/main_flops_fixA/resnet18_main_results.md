# ResNet-18 / CIFAR-10, seed 4 (teacher acc 95.02%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.1 / 96.1 [70] | 92.0 / 94.2 [50] | 85.1 / 86.5 [30] |
| Causal + LSQ + budget (s=0.3) | 91.3 / 93.9 [70] | 89.0 / 91.3 [50] | 76.0 / 77.2 [30] |
| Causal + budget | 89.5 / 91.6 [70] | 80.2 / 81.7 [50] | 51.5 / 52.4 [30] |

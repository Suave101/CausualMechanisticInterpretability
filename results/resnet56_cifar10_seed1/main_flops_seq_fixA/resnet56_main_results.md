# ResNet-56 / CIFAR-10, seed 1 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.5 / 96.1 [70] | 90.3 / 92.8 [50] | 80.7 / 82.0 [30] |
| Causal + LSQ + budget (s=0.3) | 92.2 / 95.4 [70] | 89.8 / 92.0 [50] | 78.6 / 80.1 [30] |
| Causal + budget | 92.0 / 95.2 [70] | 89.3 / 91.8 [50] | 78.3 / 79.6 [30] |

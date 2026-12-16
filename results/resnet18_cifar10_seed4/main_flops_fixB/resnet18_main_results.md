# ResNet-18 / CIFAR-10, seed 4 (teacher acc 95.02%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.8 / 95.8 [70] | 91.2 / 93.5 [50] | 87.4 / 89.1 [30] |
| Causal + LSQ + budget (s=0.3) | 91.3 / 93.9 [70] | 89.2 / 91.7 [50] | 81.1 / 82.6 [30] |
| Causal + budget | 89.5 / 91.6 [70] | 81.2 / 82.8 [50] | 61.9 / 62.8 [30] |

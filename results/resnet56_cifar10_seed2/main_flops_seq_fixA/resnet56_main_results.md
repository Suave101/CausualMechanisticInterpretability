# ResNet-56 / CIFAR-10, seed 2 (teacher acc 93.58%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.6 / 96.8 [70] | 89.4 / 92.2 [50] | 81.4 / 83.0 [30] |
| Causal + LSQ + budget (s=0.3) | 92.0 / 95.8 [70] | 89.2 / 91.9 [50] | 78.2 / 79.9 [30] |
| Causal + budget | 92.1 / 95.8 [70] | 88.6 / 91.1 [50] | 77.8 / 79.3 [30] |

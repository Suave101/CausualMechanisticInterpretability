# ResNet-56 / CIFAR-10, seed 0 (teacher acc 93.48%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.2 / 96.1 [70] | 90.6 / 93.8 [50] | 84.8 / 86.9 [30] |
| Causal + LSQ + budget (s=0.3) | 91.4 / 95.3 [70] | 89.1 / 92.1 [50] | 83.5 / 85.7 [30] |
| Causal + budget | 92.3 / 96.3 [70] | 89.5 / 92.2 [50] | 81.3 / 83.2 [30] |

# ResNet-56 / CIFAR-10, seed 0 (teacher acc 93.48%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 92.2 / 96.0 [70] | 90.6 / 93.8 [50] | 80.4 / 82.0 [30] |
| Causal + LSQ + budget (s=0.3) | 91.5 / 95.3 [70] | 89.0 / 91.9 [50] | 80.1 / 81.7 [30] |
| Causal + budget | 92.2 / 96.0 [70] | 88.6 / 91.5 [50] | 79.0 / 80.7 [30] |

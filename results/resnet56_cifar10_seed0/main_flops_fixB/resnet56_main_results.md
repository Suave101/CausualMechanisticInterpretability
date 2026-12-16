# ResNet-56 / CIFAR-10, seed 0 (teacher acc 93.48%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 89.0 / 91.7 [70] | 82.9 / 85.0 [50] | 63.9 / 64.8 [30] |
| Causal + LSQ + budget (s=0.3) | 85.5 / 87.9 [70] | 75.1 / 76.8 [50] | 57.6 / 58.2 [30] |
| Causal + budget | 85.8 / 87.3 [70] | 65.2 / 66.3 [50] | 41.8 / 42.7 [30] |

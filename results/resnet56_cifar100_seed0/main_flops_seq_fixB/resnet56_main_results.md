# ResNet-56 / CIFAR-100, seed 0 (teacher acc 71.05%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 68.6 / 83.3 [70] | 63.3 / 71.1 [50] | 44.7 / 48.2 [30] |
| Causal + LSQ + budget (s=0.3) | 68.7 / 84.5 [70] | 63.8 / 73.4 [50] | 43.6 / 46.8 [30] |
| Causal + budget | 69.1 / 83.6 [70] | 62.7 / 71.2 [50] | 44.2 / 46.9 [30] |

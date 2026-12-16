# ResNet-56 / CIFAR-100, seed 3 (teacher acc 70.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 68.8 / 84.3 [70] | 63.6 / 72.6 [50] | 45.5 / 48.7 [30] |
| Causal + LSQ + budget (s=0.3) | 68.5 / 82.7 [70] | 62.4 / 71.2 [50] | 43.2 / 46.5 [30] |
| Causal + budget | 68.1 / 82.6 [70] | 60.8 / 69.5 [50] | 42.7 / 46.2 [30] |

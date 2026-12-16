# ResNet-56 / CIFAR-100, seed 4 (teacher acc 70.40%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 67.6 / 82.1 [70] | 62.0 / 70.7 [50] | 44.3 / 47.4 [30] |
| Causal + LSQ + budget (s=0.3) | 67.9 / 83.4 [70] | 61.7 / 70.1 [50] | 42.3 / 45.6 [30] |
| Causal + budget | 67.5 / 82.0 [70] | 60.7 / 68.4 [50] | 42.5 / 45.6 [30] |
